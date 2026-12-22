"""Main loop: generate -> render/evaluate -> critique -> score; stop on a plateau.

Design runs and conversation runs share one loop skeleton (`_run_shared_loop`)
and differ only in their per-iteration body:

- design:       generator.generate -> renderer.render -> critic.critique(*)
- conversation: conversation_generator.generate -> transcript_renderer.run_conversation
                -> critic.cus_critique(*)

The search is a greedy hill-climb: each iteration evolves from the best-scoring
iteration so far, not the latest one. When an iteration regresses, the next
generation is re-seeded from the best artifact and its critique, so the loop
never spends its remaining patience exploring from a bad ancestor.
"""

from __future__ import annotations

import asyncio
import traceback
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console

from . import (
    artifact_policy,
    browser_evaluator,
    conversation_generator,
    critic,
    generator,
    incumbent_ledger,
    model_usage,
    product_domains,
    promotion,
    renderer,
    run_errors,
    scorer,
    storage,
    transcript_renderer,
)

# Phases reported via storage.update_progress so the viewer can display
# which stage of which iteration is in flight.
PHASE_GENERATING = "generating"
PHASE_RENDERING = "rendering"
PHASE_EVALUATING = "evaluating"
PHASE_CRITIQUING = "critiquing"
PHASE_HOLDOUT = "holdout_audit"
# Conversation runs replace the renderer phase with a multi-turn dialogue.
PHASE_CONVERSING = "conversing"

KIND_DESIGN = "design"
KIND_CONVERSATION = "conversation"


@dataclass
class LoopConfig:
    brief: str  # design runs: the site brief. conversation runs: the user goal.
    runs_dir: Path
    db_path: Path
    model: str = "claude-sonnet-4-6"
    max_iters: int = 15
    patience: int = 3  # stop after N iters without improvement > tolerance
    tolerance: float = 1.0  # point improvement below this counts as no progress
    viewport: tuple[int, int] = (1280, 800)
    # Hard stop when cumulative iteration cost over the last 24h crosses this.
    # Checked before each iteration. None disables the check (local / CLI use).
    daily_budget_usd: float | None = None
    # When set, each iteration runs this list of critics in parallel and
    # aggregates their scores. None = single Usability critic (backward compat).
    critics: list[critic.CriticProfile] | None = None
    # Conversation-run specific: max dialogue turns per iteration (assistant
    # turns). 1-5 feels right; 5 is usually enough to surface resolution
    # without exploding cost.
    max_conversation_turns: int = 5
    # Design-evaluation policy. A product-domain plan is materialized once and
    # persisted on the run; design_tasks remains an escape hatch for existing
    # programmatic callers and tests.
    design_domain: str = "landing-page"
    evaluation_trials: int = product_domains.DEFAULT_EVALUATION_TRIALS
    promotion_alpha: float = product_domains.DEFAULT_PROMOTION_ALPHA
    optimization_key: str | None = None
    design_tasks: tuple[browser_evaluator.BrowserTask, ...] | None = None
    artifact_policy: artifact_policy.ArtifactPolicy = artifact_policy.DEFAULT_ARTIFACT_POLICY
    # Bound Claude Agent SDK calls so an unresponsive subprocess cannot leave a
    # run parked in one phase indefinitely. Browser stages already use short,
    # explicit Playwright timeouts.
    model_timeout_seconds: float = 600.0


@dataclass
class LoopResult:
    run_id: int
    best_iter: int
    best_score: float | None
    iterations: int
    status: str  # "converged" | "exhausted" | "errored" | "budget_exhausted"
    holdout_score: float | None = None
    holdout_passed: bool | None = None
    challenge_outcome: str | None = None


@dataclass
class _IterState:
    """The artifacts fed forward into the next generation call."""

    artifact: str | None = None  # design: site HTML; conversation: system prompt
    feedback: str | None = None
    suggestions: list[str] | None = field(default=None)
    iter: int | None = None
    task_results: list[dict[str, Any]] | None = None


@dataclass
class _IterOutcome:
    """What one completed iteration hands back to the shared loop."""

    artifact: str
    score: scorer.Score
    sus: critic.SUSResponse
    critic_breakdown: list[dict[str, Any]] | None
    cost_usd: float
    feedback: str | None = None
    suggestions: list[str] | None = None
    artifact_validation: dict[str, Any] | None = None
    console_extra: str = ""  # appended to the score line, e.g. turns/satisfied


_IterateFn = Callable[
    [LoopConfig, int, "_IterState", Path, "storage.Storage", int, Console],
    Awaitable[_IterOutcome],
]


def _design_evaluation_plan(cfg: LoopConfig) -> product_domains.EvaluationPlan:
    if cfg.design_tasks is None:
        return product_domains.make_plan(
            cfg.design_domain,
            trials_per_task=cfg.evaluation_trials,
            promotion_alpha=cfg.promotion_alpha,
            minimum_effect=cfg.tolerance,
        )
    tasks = browser_evaluator.frozen_suite(cfg.design_tasks)
    return product_domains.EvaluationPlan(
        domain="custom",
        domain_version=1,
        evaluator_version=browser_evaluator.EVALUATOR_VERSION,
        trials_per_task=cfg.evaluation_trials,
        promotion_alpha=cfg.promotion_alpha,
        minimum_effect=cfg.tolerance,
        tasks=tasks,
    )


async def _bounded_model_call(call: Awaitable[Any], *, timeout_seconds: float, stage: str) -> Any:
    """Run one model-backed stage with a concrete wall-clock ceiling."""
    try:
        return await asyncio.wait_for(call, timeout=timeout_seconds)
    except TimeoutError as exc:
        timeout_text = f"{timeout_seconds:g}"
        raise RuntimeError(f"{stage} timed out after {timeout_text}s") from exc


async def _design_iterate(
    cfg: LoopConfig,
    run_id: int,
    prev: _IterState,
    run_dir: Path,
    store: storage.Storage,
    i: int,
    console: Console,
) -> _IterOutcome:
    # --- generate -----------------------------------------------------------
    store.update_progress(run_id, i, PHASE_GENERATING)
    console.print("[dim]generating...[/dim]")
    html, gen_cost = await _bounded_model_call(
        generator.generate(
            cfg.model,
            generator.GenerationRequest(
                brief=cfg.brief,
                product_domain=cfg.design_domain,
                prior_html=prev.artifact,
                critic_feedback=prev.feedback,
                suggestions=prev.suggestions,
            ),
        ),
        timeout_seconds=cfg.model_timeout_seconds,
        stage="generator",
    )
    cost = gen_cost
    artifact_check = artifact_policy.validate_html(html, cfg.artifact_policy)

    iter_dir = run_dir / f"iter_{i:03d}"
    iter_dir.mkdir(parents=True, exist_ok=True)
    (iter_dir / "site.html").write_text(html, encoding="utf-8")

    # --- render ---------------------------------------------------------------
    store.update_progress(run_id, i, PHASE_RENDERING)
    console.print("[dim]rendering...[/dim]")
    render = await renderer.render(html, viewport=cfg.viewport)
    artifacts = renderer.write_artifacts(render, iter_dir)

    # --- behavioral evaluation ------------------------------------------------
    # Replay the exact same frozen task suite on a fresh page.  This completion
    # rate is the north-star signal for design search; it is not blended with
    # the critic's SUS opinion.
    store.update_progress(run_id, i, PHASE_EVALUATING)
    plan = _design_evaluation_plan(cfg)
    development_tasks = plan.development_tasks or plan.tasks
    console.print(
        f"[dim]evaluating ({len(development_tasks)} frozen development task(s), "
        f"{plan.trials_per_task} trial(s) each)...[/dim]"
    )
    evaluation = await browser_evaluator.evaluate(
        html,
        tasks=development_tasks,
        viewport=cfg.viewport,
        trials_per_task=plan.trials_per_task,
    )
    browser_evaluator.write_artifact(evaluation, iter_dir)

    # --- critique ---------------------------------------------------------------
    store.update_progress(run_id, i, PHASE_CRITIQUING)
    critic_breakdown: list[dict[str, Any]] | None = None
    if cfg.critics:
        console.print(f"[dim]critiquing (ensemble of {len(cfg.critics)})...[/dim]")
        sus, critic_breakdown, crit_cost = await _bounded_model_call(
            critic.critique_ensemble(
                cfg.model,
                cfg.critics,
                screenshot_path=artifacts["screenshot"].resolve(),
                dom_html=render.dom_html,
                axe_violations=render.axe_violations,
                brief=cfg.brief,
            ),
            timeout_seconds=cfg.model_timeout_seconds,
            stage="critic ensemble",
        )
    else:
        console.print("[dim]critiquing...[/dim]")
        sus, crit_cost = await _bounded_model_call(
            critic.critique(
                cfg.model,
                screenshot_path=artifacts["screenshot"].resolve(),
                dom_html=render.dom_html,
                axe_violations=render.axe_violations,
                brief=cfg.brief,
            ),
            timeout_seconds=cfg.model_timeout_seconds,
            stage="critic",
        )
    cost += crit_cost

    result = scorer.design_score(
        list(sus.sus),
        render.axe_violations,
        task_score=evaluation.score,
        task_results=[task.to_dict() for task in evaluation.tasks],
        axe_error=render.axe_error,
        console_errors=render.console_errors,
        evaluator_errors=evaluation.correctness_errors,
        artifact_validation=artifact_check.to_dict(),
    )
    must_fix = scorer.guardrail_feedback(
        render.axe_violations,
        render.axe_error,
        [*render.console_errors, *evaluation.correctness_errors],
        artifact_check.violations,
    )
    optimization_feedback = (
        (f"{must_fix}\n\n" if must_fix else "")
        + f"{evaluation.feedback()}\n{artifact_check.feedback()}\n\n"
        f"Diagnostic SUS feedback (not the primary score): {sus.feedback}"
    )
    optimization_suggestions = list(sus.suggestions)
    if evaluation.passed < evaluation.total:
        if plan.domain == "lead-generation":
            task_suggestion = (
                "Make the primary lead form discoverable and completable with labeled, valid "
                "fields; submission must show an offline success state without runtime errors."
            )
        elif plan.domain == "storefront":
            task_suggestion = (
                "Make the primary product purchase action obvious and keyboard-accessible; "
                "activation must visibly update an offline cart or bag to at least one item."
            )
        else:
            task_suggestion = (
                "Make the page's primary call to action obvious, enabled, and behaviorally "
                "functional: activating it must navigate, scroll, open a dialog/window, or "
                "change visible content without runtime errors."
            )
        optimization_suggestions.insert(0, task_suggestion)
    if must_fix:
        optimization_suggestions.insert(
            0, 'Fix every item under "Must fix" first; any one of them rejects the next version.'
        )
    if not artifact_check.passed:
        optimization_suggestions.insert(
            0,
            "Keep the artifact one complete, standalone, offline HTML document; remove "
            "external resources, network APIs, and embedded documents.",
        )
    return _IterOutcome(
        artifact=html,
        score=result,
        sus=sus,
        critic_breakdown=critic_breakdown,
        cost_usd=cost,
        feedback=optimization_feedback,
        suggestions=optimization_suggestions,
        artifact_validation=artifact_check.to_dict(),
        console_extra=f"  promotable={result.promotion_eligible}",
    )


async def _conversation_iterate(
    cfg: LoopConfig,
    run_id: int,
    prev: _IterState,
    run_dir: Path,
    store: storage.Storage,
    i: int,
    console: Console,
) -> _IterOutcome:
    # --- generate assistant system prompt ------------------------------------
    store.update_progress(run_id, i, PHASE_GENERATING)
    console.print("[dim]generating system prompt...[/dim]")
    prompt, gen_cost = await conversation_generator.generate(
        cfg.model,
        conversation_generator.ConversationGenerationRequest(
            goal=cfg.brief,
            max_turns=cfg.max_conversation_turns,
            prior_system_prompt=prev.artifact,
            critic_feedback=prev.feedback,
            suggestions=prev.suggestions,
        ),
    )
    cost = gen_cost

    iter_dir = run_dir / f"iter_{i:03d}"
    iter_dir.mkdir(parents=True, exist_ok=True)

    # --- run conversation -----------------------------------------------------
    store.update_progress(run_id, i, PHASE_CONVERSING)
    console.print("[dim]conversing...[/dim]")
    trans = await transcript_renderer.run_conversation(
        model=cfg.model,
        assistant_system_prompt=prompt,
        goal=cfg.brief,
        max_turns=cfg.max_conversation_turns,
    )
    cost += trans.total_cost_usd
    transcript_renderer.write_transcript_artifacts(trans, iter_dir)

    # --- critique ---------------------------------------------------------------
    store.update_progress(run_id, i, PHASE_CRITIQUING)
    critic_breakdown: list[dict[str, Any]] | None = None
    if cfg.critics:
        console.print(f"[dim]CUS critique (ensemble of {len(cfg.critics)})...[/dim]")
        sus, critic_breakdown, crit_cost = await critic.cus_critique_ensemble(
            cfg.model,
            cfg.critics,
            goal=cfg.brief,
            transcript=trans.transcript,
            objective_metrics=trans.objective_metrics,
            assistant_system_prompt=prompt,
        )
    else:
        console.print("[dim]CUS critique...[/dim]")
        sus, crit_cost = await critic.cus_critique(
            cfg.model,
            goal=cfg.brief,
            transcript=trans.transcript,
            objective_metrics=trans.objective_metrics,
            assistant_system_prompt=prompt,
        )
    cost += crit_cost

    result = scorer.score_from_penalty(
        list(sus.sus),
        trans.objective_penalty,
        breakdown={
            "kind": "conversation",
            "objective_metrics": trans.objective_metrics,
            "turns_taken": trans.turns_taken,
            "satisfied": trans.satisfied,
        },
    )
    return _IterOutcome(
        artifact=prompt,  # persisted in the html column (the evolving artifact)
        score=result,
        sus=sus,
        critic_breakdown=critic_breakdown,
        cost_usd=cost,
        console_extra=f"  turns={trans.turns_taken}  satisfied={trans.satisfied}",
    )


async def _run_shared_loop(
    cfg: LoopConfig,
    console: Console | None,
    run_id: int | None,
    *,
    kind: str,
    rule_prefix: str,
    score_label: str,
    penalty_label: str,
    feedback_limit: int | None,
    iterate: _IterateFn,
) -> LoopResult:
    console = console or Console()
    store = storage.Storage(cfg.db_path)
    design_plan = _design_evaluation_plan(cfg) if kind == KIND_DESIGN else None
    ledger_key = (
        incumbent_ledger.optimization_key(cfg.brief, cfg.optimization_key)
        if design_plan is not None
        else None
    )
    if run_id is None:
        suite = [task.to_dict() for task in design_plan.tasks] if design_plan else None
        run_id = store.create_run(
            cfg.brief,
            cfg.model,
            kind=kind,
            evaluation_suite=suite,
            evaluation_plan=design_plan.to_dict() if design_plan else None,
            artifact_policy=(cfg.artifact_policy.to_dict() if kind == KIND_DESIGN else None),
            domain=design_plan.domain if design_plan else None,
            optimization_key=ledger_key,
            max_iters=cfg.max_iters,
        )
    elif ledger_key is not None:
        existing_run = store.get_run(run_id)
        if existing_run and existing_run.get("optimization_key"):
            ledger_key = existing_run["optimization_key"]
        else:
            store.set_run_optimization_key(run_id, ledger_key)
    run_dir = cfg.runs_dir / f"run_{run_id:04d}"
    run_dir.mkdir(parents=True, exist_ok=True)

    best_score: float | None = None
    best_iter = 0
    stale = 0
    closest: tuple[float, int] | None = None  # best rejected (score, blockers) so far
    prev = _IterState()
    best = _IterState()  # artifacts + critique of the best-scoring iteration

    status = "exhausted"
    final_error: str | None = None
    holdout_score: float | None = None
    holdout_passed: bool | None = None
    challenge_outcome: str | None = None
    i = 0

    try:
        for i in range(1, cfg.max_iters + 1):
            # Budget gate: consult DB before each iteration so a mid-run cost
            # spike still trips the circuit. A single in-flight iteration can
            # overshoot by at most its own cost.
            if cfg.daily_budget_usd is not None:
                used = store.cost_usd_last_24h()
                if used >= cfg.daily_budget_usd:
                    status = "budget_exhausted"
                    final_error = (
                        f"daily budget exhausted before iter {i}: "
                        f"${used:.2f} used of ${cfg.daily_budget_usd:.2f}"
                    )
                    console.print(f"[red]{final_error}[/red]")
                    break

            console.rule(f"[bold cyan]{rule_prefix} {run_id} iter {i}/{cfg.max_iters}")

            try:
                with model_usage.recording(
                    lambda call, i=i: store.save_model_call(run_id, i, call)
                ):
                    out = await iterate(cfg, run_id, prev, run_dir, store, i, console)
                if design_plan is not None:
                    decision = promotion.decide(
                        candidate_score=out.score.composite,
                        candidate_eligible=out.score.promotion_eligible,
                        candidate_results=out.score.breakdown.get("task_results"),
                        baseline_score=best_score,
                        baseline_results=best.task_results,
                        minimum_effect=design_plan.minimum_effect,
                        alpha=design_plan.promotion_alpha,
                    )
                else:
                    effect = (
                        out.score.composite - best_score
                        if best_score is not None
                        else out.score.composite
                    )
                    promoted = best_score is None or effect > cfg.tolerance
                    decision = promotion.PromotionDecision(
                        promoted=promoted,
                        reason=(
                            "initial_candidate"
                            if best_score is None
                            else ("score_improvement" if promoted else "effect_below_minimum")
                        ),
                        effect=effect,
                        p_value=None,
                        comparable_trials=0,
                        wins=0,
                        losses=0,
                    )
                store.save_iteration(
                    storage.IterationRecord(
                        run_id=run_id,
                        iter=i,
                        html=out.artifact,
                        sus_score=out.score.sus,
                        axe_penalty=out.score.axe_penalty,
                        composite_score=out.score.composite,
                        sus_answers=list(out.sus.sus),
                        feedback=out.feedback or out.sus.feedback,
                        suggestions=out.suggestions or out.sus.suggestions,
                        artifacts_dir=str(run_dir / f"iter_{i:03d}"),
                        cost_usd=out.cost_usd,
                        critic_breakdown=out.critic_breakdown,
                        primary_score=out.score.composite,
                        primary_metric=out.score.primary_metric,
                        promotion_eligible=out.score.promotion_eligible,
                        guardrails=out.score.guardrails,
                        task_results=out.score.breakdown.get("task_results"),
                        artifact_validation=out.artifact_validation,
                        parent_iter=prev.iter,
                        promoted=decision.promoted,
                        promotion_reason=decision.reason,
                        promotion_effect=decision.effect,
                        promotion_p_value=decision.p_value,
                        promotion_comparable_trials=decision.comparable_trials,
                        promotion_wins=decision.wins,
                        promotion_losses=decision.losses,
                    )
                )
            except run_errors.AccountError as e:
                # A rejected key or empty account fails every retry the same way.
                console.print(f"[red]iter {i} failed: {e}[/red]")
                status = "errored"
                final_error = f"iter {i}: {e}"
                break
            except Exception as e:
                # A single bad iteration shouldn't kill the whole run. Log it,
                # count it as "no progress", and let the patience rule decide.
                console.print(f"[red]iter {i} failed: {e}[/red]")
                console.print(traceback.format_exc())
                stale += 1
                if stale >= cfg.patience:
                    status = "errored"
                    final_error = f"iter {i}: {e}"
                    break
                continue

            console.print(
                f"[bold]score[/bold]: {score_label}={out.score.composite:.1f}  "
                f"diagnostic={out.score.sus:.1f}  "
                f"{penalty_label}={out.score.axe_penalty:.1f}  "
                f"[dim]cost=${out.cost_usd:.3f}{out.console_extra}[/dim]"
            )
            p_text = f" p={decision.p_value:.4f}" if decision.p_value is not None else ""
            console.print(
                f"[dim]promotion:[/dim] {decision.reason} effect={decision.effect:.1f}{p_text}"
            )
            next_feedback = out.feedback or out.sus.feedback
            feedback_txt = next_feedback[:feedback_limit] if feedback_limit else next_feedback
            console.print(f"[dim]feedback:[/dim] {feedback_txt}")

            current = _IterState(
                artifact=out.artifact,
                feedback=next_feedback,
                suggestions=out.suggestions or out.sus.suggestions,
                iter=i,
                task_results=out.score.breakdown.get("task_results"),
            )
            if decision.promoted:
                best_score = out.score.composite
                best_iter = i
                stale = 0
                best = current
                prev = current
            else:
                blockers = promotion.blocker_count(out.score.guardrails)
                if best_score is None and promotion.is_closer(
                    out.score.composite, blockers, closest, cfg.tolerance
                ):
                    # Nothing is accepted yet, but the run is still getting there.
                    stale = 0
                else:
                    stale += 1
                if closest is None or (out.score.composite, -blockers) > (closest[0], -closest[1]):
                    closest = (out.score.composite, blockers)
                # Regression or plateau: re-seed the next generation from the
                # best iteration so the search never drifts downhill from a
                # bad ancestor.
                # Before any candidate clears the guardrails, keep evolving
                # from the latest artifact so its concrete failures can be
                # repaired.  Once a promotable best exists, regressions and
                # blocked candidates re-seed from that safe ancestor.
                prev = best if best_score is not None else current

            if stale >= cfg.patience:
                status = "converged"
                console.print(
                    f"[yellow]No improvement over {cfg.patience} iters — stopping.[/yellow]"
                )
                break
    except Exception as e:
        # Truly unexpected failure — still mark the run so it doesn't hang.
        status = "errored"
        final_error = str(e)
        console.print(f"[red]run errored: {e}[/red]")
        console.print(traceback.format_exc())
    finally:
        if (
            kind == KIND_DESIGN
            and design_plan is not None
            and design_plan.holdout_tasks
            and best.artifact is not None
        ):
            store.update_progress(run_id, best.iter, PHASE_HOLDOUT)
            console.print(
                f"[dim]auditing final candidate on {len(design_plan.holdout_tasks)} "
                "untouched holdout scenario(s)...[/dim]"
            )
            holdout: browser_evaluator.EvaluationResult | None = None
            try:
                holdout = await browser_evaluator.evaluate(
                    best.artifact,
                    tasks=design_plan.holdout_tasks,
                    viewport=cfg.viewport,
                    trials_per_task=design_plan.trials_per_task,
                )
                holdout_score = holdout.score
                holdout_passed = holdout.passed == holdout.total and not holdout.correctness_errors
                holdout_payload = holdout.to_dict()
                holdout_payload["audited_iter"] = best.iter
                browser_evaluator.write_artifact(
                    holdout,
                    run_dir,
                    filename="holdout_evaluation.json",
                )
            except Exception as exc:  # noqa: BLE001 - persist a failed audit as evidence
                holdout_passed = False
                holdout_payload = {
                    "primary_metric": "task_completion_rate",
                    "audited_iter": best.iter,
                    "error": f"{type(exc).__name__}: {exc}",
                }

            contract = incumbent_ledger.LedgerContract(
                optimization_key=ledger_key or incumbent_ledger.optimization_key(cfg.brief),
                domain=design_plan.domain,
                domain_version=design_plan.domain_version,
                evaluator_version=design_plan.evaluator_version,
                artifact_policy_version=cfg.artifact_policy.version,
            )
            challenge_evidence: dict[str, Any] = {}
            arbitration_conflicts: list[dict[str, int | None]] = []
            # The incumbent can change while its holdout is being replayed. A
            # bounded CAS retry ensures we never promote against stale evidence
            # and never let contention create an unbounded evaluator loop.
            for arbitration_attempt in range(1, 3):
                incumbent = store.get_active_incumbent(**contract.to_dict())
                incumbent_holdout: browser_evaluator.EvaluationResult | None = None
                incumbent_payload: dict[str, Any] | None = None
                if incumbent is not None:
                    console.print(
                        f"[dim]challenging incumbent {incumbent['id']} on the same holdout...[/dim]"
                    )
                    try:
                        incumbent_holdout = await browser_evaluator.evaluate(
                            incumbent["html"],
                            tasks=design_plan.holdout_tasks,
                            viewport=cfg.viewport,
                            trials_per_task=design_plan.trials_per_task,
                        )
                        incumbent_payload = incumbent_holdout.to_dict()
                        incumbent_payload["incumbent_id"] = incumbent["id"]
                        browser_evaluator.write_artifact(
                            incumbent_holdout,
                            run_dir,
                            filename="incumbent_holdout_evaluation.json",
                        )
                    except Exception as exc:  # noqa: BLE001 - preserve incumbent on failure
                        incumbent_payload = {
                            "incumbent_id": incumbent["id"],
                            "error": f"{type(exc).__name__}: {exc}",
                        }

                if holdout is None:
                    challenge = incumbent_ledger.ChallengeDecision("rejected_holdout", None)
                elif incumbent is not None and incumbent_holdout is None:
                    challenge = incumbent_ledger.ChallengeDecision("inconclusive", None)
                else:
                    challenge = incumbent_ledger.decide_challenge(
                        candidate=holdout,
                        candidate_passed=bool(holdout_passed),
                        incumbent=incumbent_holdout,
                        minimum_effect=design_plan.minimum_effect,
                        alpha=design_plan.promotion_alpha,
                    )
                challenge_outcome = challenge.outcome
                challenge_evidence = {
                    "contract": contract.to_dict(),
                    "candidate": dict(holdout_payload),
                    "prior_incumbent": incumbent_payload,
                    "decision": challenge.to_dict(),
                    "arbitration_attempt": arbitration_attempt,
                    "arbitration_conflicts": list(arbitration_conflicts),
                }
                observed_id = incumbent["id"] if incumbent else None
                try:
                    resulting_incumbent_id = store.resolve_incumbent_challenge(
                        run_id=run_id,
                        contract=contract.to_dict(),
                        prior_incumbent_id=observed_id,
                        outcome=challenge.outcome,
                        evidence=challenge_evidence,
                        candidate_iter=best.iter or 0,
                        candidate_html=best.artifact,
                        candidate_artifact_hash=incumbent_ledger.artifact_hash(best.artifact),
                        candidate_primary_score=best_score or 0.0,
                        candidate_holdout_score=holdout_score or 0.0,
                        candidate_holdout_results=holdout_payload,
                    )
                    challenge_evidence["resulting_incumbent_id"] = resulting_incumbent_id
                    break
                except storage.IncumbentConflict as exc:
                    arbitration_conflicts.append(
                        {
                            "attempt": arbitration_attempt,
                            "observed_incumbent_id": observed_id,
                            "current_incumbent_id": exc.current_incumbent_id,
                        }
                    )
                    if arbitration_attempt == 1:
                        console.print(
                            "[dim]incumbent changed during arbitration; "
                            "replaying the holdout once...[/dim]"
                        )
                        continue
                    challenge_outcome = "inconclusive"
                    challenge_evidence["decision"] = {
                        "outcome": "inconclusive",
                        "reason": "concurrent_incumbent_changes",
                    }
                    challenge_evidence["arbitration_conflicts"] = list(arbitration_conflicts)
                    resulting_incumbent_id = store.record_inconclusive_challenge(
                        run_id=run_id,
                        contract=contract.to_dict(),
                        evidence=challenge_evidence,
                    )
                    challenge_evidence["resulting_incumbent_id"] = resulting_incumbent_id
                    break
                except Exception as exc:  # noqa: BLE001 - holdout remains valid
                    challenge_outcome = "inconclusive"
                    challenge_evidence["ledger_error"] = f"{type(exc).__name__}: {exc}"
                    try:
                        resulting_incumbent_id = store.record_inconclusive_challenge(
                            run_id=run_id,
                            contract=contract.to_dict(),
                            evidence=challenge_evidence,
                        )
                        challenge_evidence["resulting_incumbent_id"] = resulting_incumbent_id
                    except Exception as record_exc:  # noqa: BLE001 - best-effort evidence
                        challenge_evidence["record_error"] = (
                            f"{type(record_exc).__name__}: {record_exc}"
                        )
                    break
            holdout_payload["ledger"] = challenge_evidence
            store.save_holdout_audit(
                run_id,
                score=holdout_score,
                passed=holdout_passed,
                results=holdout_payload,
            )
            console.print(
                f"[dim]holdout:[/dim] {'PASS' if holdout_passed else 'FAIL'}"
                + (f" score={holdout_score:.1f}" if holdout_score is not None else "")
            )
            console.print(f"[dim]incumbent challenge:[/dim] {challenge_outcome}")
        # If no iteration ever completed, persist nulls rather than a sentinel
        # 0/0.0 that the UI would otherwise render as a real score.
        final_best_iter = best_iter if best_iter > 0 else None
        store.finish_run(run_id, final_best_iter, best_score, status, error=final_error)

    return LoopResult(
        run_id=run_id,
        best_iter=best_iter,
        best_score=best_score,
        iterations=i,
        status=status,
        holdout_score=holdout_score,
        holdout_passed=holdout_passed,
        challenge_outcome=challenge_outcome,
    )


async def run_loop(
    cfg: LoopConfig, console: Console | None = None, run_id: int | None = None
) -> LoopResult:
    return await _run_shared_loop(
        cfg,
        console,
        run_id,
        kind=KIND_DESIGN,
        rule_prefix="Run",
        score_label="tasks",
        penalty_label="a11y_penalty",
        feedback_limit=None,
        iterate=_design_iterate,
    )


def run_loop_sync(
    cfg: LoopConfig, console: Console | None = None, run_id: int | None = None
) -> LoopResult:
    return asyncio.run(run_loop(cfg, console, run_id=run_id))


async def run_conversation_loop(
    cfg: LoopConfig, console: Console | None = None, run_id: int | None = None
) -> LoopResult:
    """Autoresearch loop over conversations instead of pixels.

    Same skeleton as run_loop with the conversation iteration body:
    - conversation_generator.generate evolves a system prompt
    - transcript_renderer.run_conversation "renders" it as a dialogue
    - critic.cus_critique(*) scores the transcript on the CUS
    """
    return await _run_shared_loop(
        cfg,
        console,
        run_id,
        kind=KIND_CONVERSATION,
        rule_prefix="Conversation run",
        score_label="CUS composite",
        penalty_label="objective_penalty",
        feedback_limit=200,
        iterate=_conversation_iterate,
    )


def run_conversation_loop_sync(
    cfg: LoopConfig, console: Console | None = None, run_id: int | None = None
) -> LoopResult:
    return asyncio.run(run_conversation_loop(cfg, console, run_id=run_id))
