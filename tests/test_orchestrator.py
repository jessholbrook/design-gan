"""Integration tests for the orchestrator loop — with generator/critic/renderer faked."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from design_gan import browser_evaluator, orchestrator, run_errors, scorer, storage
from design_gan.critic import SUSResponse
from design_gan.renderer import RenderResult


def _fake_render_artifacts(out_dir: Path) -> None:
    """Write the minimum artifacts the orchestrator expects on disk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "screenshot.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    (out_dir / "dom.html").write_text("<html></html>")
    (out_dir / "axe.json").write_text("{}")


class FakeRun:
    """Script the per-iteration behavior of generator/critic/renderer."""

    def __init__(
        self,
        *,
        scores: list[list[int]],
        feedbacks: list[str] | None = None,
        suggestions: list[list[str]] | None = None,
        task_scores: list[float] | None = None,
        htmls: list[str] | None = None,
        fail_on: set[int] | None = None,
        fail_phase: str = "generate",
    ):
        self.scores = scores
        self.feedbacks = feedbacks or ["feedback"] * len(scores)
        self.suggestions = suggestions or [["s1"]] * len(scores)
        self.task_scores = task_scores
        self.htmls = htmls
        self.fail_on = fail_on or set()
        self.fail_phase = fail_phase
        self.iter = 0
        self.generated_requests: list[Any] = []
        self.critiqued_briefs: list[str] = []

    def install(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        gen_cost: float = 0.0,
        critic_cost: float = 0.0,
    ) -> None:
        async def fake_generate(model, req):
            self.iter += 1
            self.generated_requests.append(req)
            if self.iter in self.fail_on and self.fail_phase == "generate":
                raise RuntimeError(f"boom generate iter {self.iter}")
            html = (
                self.htmls[self.iter - 1]
                if self.htmls is not None
                else f"<!doctype html><html><body>iter {self.iter}</body></html>"
            )
            return html, gen_cost

        async def fake_render(html, viewport=(1280, 800)):
            if self.iter in self.fail_on and self.fail_phase == "render":
                raise RuntimeError(f"boom render iter {self.iter}")
            return RenderResult(
                screenshot_png=b"\x89PNG\r\n\x1a\nfake",
                dom_html="<html></html>",
                axe_violations=[],
                console_errors=[],
            )

        async def fake_evaluate(html, *, tasks, viewport=(1280, 800), trials_per_task=1):
            value = (
                self.task_scores[self.iter - 1]
                if self.task_scores is not None
                else scorer.sus_score(self.scores[self.iter - 1])
            )
            passed_trials = round(value * trials_per_task / 100)
            return browser_evaluator.EvaluationResult(
                score=value,
                tasks=[
                    browser_evaluator.TaskResult(
                        task_id="primary-action",
                        name="Primary action works",
                        instruction="activate it",
                        passed=trial <= passed_trials,
                        target="Start",
                        trial=trial,
                        observed=["visible content changed"] if trial <= passed_trials else [],
                    )
                    for trial in range(1, trials_per_task + 1)
                ],
            )

        def fake_write_artifacts(render, out_dir):
            _fake_render_artifacts(out_dir)
            return {
                "screenshot": out_dir / "screenshot.png",
                "dom": out_dir / "dom.html",
                "axe": out_dir / "axe.json",
            }

        async def fake_critique(model, *, screenshot_path, dom_html, axe_violations, brief):
            self.critiqued_briefs.append(brief)
            if self.iter in self.fail_on and self.fail_phase == "critique":
                raise RuntimeError(f"boom critique iter {self.iter}")
            idx = self.iter - 1
            return (
                SUSResponse(
                    sus=self.scores[idx],
                    feedback=self.feedbacks[idx],
                    suggestions=self.suggestions[idx],
                ),
                critic_cost,
            )

        monkeypatch.setattr(orchestrator.generator, "generate", fake_generate)
        monkeypatch.setattr(orchestrator.renderer, "render", fake_render)
        monkeypatch.setattr(orchestrator.renderer, "write_artifacts", fake_write_artifacts)
        monkeypatch.setattr(orchestrator.browser_evaluator, "evaluate", fake_evaluate)
        monkeypatch.setattr(orchestrator.critic, "critique", fake_critique)


@pytest.fixture
def cfg(tmp_path: Path) -> orchestrator.LoopConfig:
    return orchestrator.LoopConfig(
        brief="A cycling tour site.",
        runs_dir=tmp_path,
        db_path=tmp_path / "design-gan.sqlite",
        model="fake-model",
        max_iters=8,
        patience=3,
        tolerance=1.0,
        promotion_alpha=1.0,
    )


class TestConvergence:
    def test_generator_timeout_marks_run_errored(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        async def hung_generator(*args, **kwargs):
            await asyncio.Event().wait()

        monkeypatch.setattr(orchestrator.generator, "generate", hung_generator)
        cfg.max_iters = 1
        cfg.patience = 1
        cfg.model_timeout_seconds = 0.01

        result = orchestrator.run_loop_sync(cfg)

        assert result.status == "errored"
        run = storage.Storage(cfg.db_path).get_run(result.run_id)
        assert "generator timed out after 0.01s" in run["error"]

    def test_design_selection_uses_tasks_not_sus(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        run = FakeRun(
            scores=[[5, 1] * 5, [1, 5] * 5],  # SUS falls 100 -> 0
            task_scores=[0.0, 100.0],  # task completion improves
        )
        cfg.max_iters = 2
        run.install(monkeypatch)
        result = orchestrator.run_loop_sync(cfg)
        assert result.best_iter == 2
        assert result.best_score == 100.0

    def test_guardrail_blocks_promotion_even_with_higher_task_score(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        run = FakeRun(scores=[[3] * 10, [3] * 10], task_scores=[100.0, 50.0])
        cfg.max_iters = 2
        run.install(monkeypatch)

        async def evaluated(html, *, tasks, viewport=(1280, 800), trials_per_task=1):
            score = run.task_scores[run.iter - 1]
            errors = ["page crashed"] if run.iter == 1 else []
            return browser_evaluator.EvaluationResult(
                score=score,
                tasks=[
                    browser_evaluator.TaskResult(
                        task_id="primary-action",
                        name="Primary action works",
                        instruction="activate it",
                        passed=score > 0,
                        target="Start",
                        observed=["visible content changed"],
                        errors=errors,
                        trial=trial,
                    )
                    for trial in range(1, trials_per_task + 1)
                ],
                correctness_errors=errors,
            )

        monkeypatch.setattr(orchestrator.browser_evaluator, "evaluate", evaluated)
        result = orchestrator.run_loop_sync(cfg)
        assert result.best_iter == 2
        assert result.best_score == 50.0

    def test_default_significance_rejects_too_few_paired_wins(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        cfg.max_iters = 2
        cfg.promotion_alpha = 0.05
        cfg.evaluation_trials = 6  # the first version passes one, so it can win
        FakeRun(
            scores=[[3] * 10, [3] * 10],
            task_scores=[100 / 6, 100 * 5 / 6],
        ).install(monkeypatch)

        result = orchestrator.run_loop_sync(cfg)
        saved = storage.Storage(cfg.db_path).iterations_for_run(result.run_id)

        assert result.best_iter == 1
        assert saved[1]["promoted"] is False
        assert saved[1]["promotion_reason"] == "not_significant"
        assert saved[1]["promotion_wins"] == 4
        assert saved[1]["promotion_p_value"] == pytest.approx(0.0625)

    def test_default_significance_promotes_five_paired_wins(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        cfg.max_iters = 2
        cfg.promotion_alpha = 0.05
        cfg.evaluation_trials = 6  # the first version passes one, so it can win
        FakeRun(
            scores=[[3] * 10, [3] * 10],
            task_scores=[100 / 6, 100.0],
        ).install(monkeypatch)

        result = orchestrator.run_loop_sync(cfg)
        saved = storage.Storage(cfg.db_path).iterations_for_run(result.run_id)

        assert result.best_iter == 2
        assert saved[1]["promoted"] is True
        assert saved[1]["promotion_reason"] == "significant_improvement"
        assert saved[1]["promotion_wins"] == 5
        assert saved[1]["promotion_p_value"] == pytest.approx(0.03125)

    def test_final_promoted_candidate_receives_one_untouched_holdout_audit(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        cfg.max_iters = 1
        cfg.patience = 1
        fake = FakeRun(scores=[[3] * 10], task_scores=[100.0])
        fake.install(monkeypatch)

        result = orchestrator.run_loop_sync(cfg)
        run = storage.Storage(cfg.db_path).get_run(result.run_id)

        assert result.best_iter == 1
        assert result.holdout_passed is True
        assert result.holdout_score == 100.0
        assert run["holdout_passed"] is True
        assert run["holdout_results"]["audited_iter"] == 1
        assert result.challenge_outcome == "established"
        assert run["challenge_outcome"] == "established"
        assert run["incumbent_id"] is not None
        assert (cfg.runs_dir / "run_0001" / "holdout_evaluation.json").is_file()

    def test_holdout_failure_does_not_reenter_the_search_loop(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        cfg.max_iters = 1
        cfg.patience = 1
        fake = FakeRun(scores=[[3] * 10], task_scores=[100.0])
        fake.install(monkeypatch)

        async def split_evaluation(html, *, tasks, viewport=(1280, 800), trials_per_task=1):
            task = tuple(tasks)[0]
            passed = task.split == "development"
            return browser_evaluator.EvaluationResult(
                score=100.0 if passed else 0.0,
                tasks=[
                    browser_evaluator.TaskResult(
                        task_id=task.id,
                        name=task.name,
                        instruction=task.instruction,
                        passed=passed,
                        target="target",
                        trial=trial,
                        split=task.split,
                    )
                    for trial in range(1, trials_per_task + 1)
                ],
            )

        monkeypatch.setattr(orchestrator.browser_evaluator, "evaluate", split_evaluation)
        result = orchestrator.run_loop_sync(cfg)

        assert result.best_iter == 1
        assert result.best_score == 100.0
        assert result.holdout_passed is False
        assert len(fake.generated_requests) == 1

    def test_new_run_challenges_incumbent_only_after_independent_search(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        cfg.max_iters = 1
        cfg.patience = 1
        cfg.optimization_key = "product:test"

        async def evaluation(html, *, tasks, viewport=(1280, 800), trials_per_task=1):
            attempts = []
            for task in tasks:
                for trial in range(1, trials_per_task + 1):
                    passed = not (task.split == "holdout" and "incumbent" in html and phase[0] == 2)
                    attempts.append(
                        browser_evaluator.TaskResult(
                            task_id=task.id,
                            name=task.name,
                            instruction=task.instruction,
                            passed=passed,
                            target="target",
                            trial=trial,
                            split=task.split,
                        )
                    )
            return browser_evaluator.EvaluationResult(
                score=100 * sum(item.passed for item in attempts) / len(attempts),
                tasks=attempts,
            )

        phase = [1]
        first = FakeRun(
            scores=[[3] * 10],
            task_scores=[100.0],
            htmls=["<!doctype html><html><body>incumbent</body></html>"],
        )
        first.install(monkeypatch)
        monkeypatch.setattr(orchestrator.browser_evaluator, "evaluate", evaluation)
        first_result = orchestrator.run_loop_sync(cfg)
        assert first_result.challenge_outcome == "established"

        phase[0] = 2
        second = FakeRun(
            scores=[[3] * 10],
            task_scores=[100.0],
            htmls=["<!doctype html><html><body>challenger</body></html>"],
        )
        second.install(monkeypatch)
        monkeypatch.setattr(orchestrator.browser_evaluator, "evaluate", evaluation)
        second_result = orchestrator.run_loop_sync(cfg)

        assert second.generated_requests[0].prior_html is None
        assert second_result.challenge_outcome == "replaced"
        active = storage.Storage(cfg.db_path).list_incumbents(active_only=True)
        assert len(active) == 1
        assert active[0]["run_id"] == second_result.run_id

    def test_incumbent_arbitration_replays_once_after_concurrent_change(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        cfg.max_iters = 1
        cfg.patience = 1
        cfg.optimization_key = "product:retry"
        FakeRun(scores=[[3] * 10], task_scores=[100.0]).install(monkeypatch)
        first = orchestrator.run_loop_sync(cfg)
        first_id = storage.Storage(cfg.db_path).get_run(first.run_id)["incumbent_id"]

        original = storage.Storage.resolve_incumbent_challenge
        calls = 0

        def conflict_once(self, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise storage.IncumbentConflict(first_id)
            return original(self, **kwargs)

        monkeypatch.setattr(storage.Storage, "resolve_incumbent_challenge", conflict_once)
        FakeRun(scores=[[3] * 10], task_scores=[100.0]).install(monkeypatch)
        second = orchestrator.run_loop_sync(cfg)
        saved = storage.Storage(cfg.db_path).get_run(second.run_id)

        assert calls == 2
        assert second.challenge_outcome == "retained"
        assert saved["challenge_results"]["arbitration_attempt"] == 2
        assert saved["challenge_results"]["arbitration_conflicts"] == [
            {
                "attempt": 1,
                "observed_incumbent_id": first_id,
                "current_incumbent_id": first_id,
            }
        ]

    def test_repeated_incumbent_conflicts_end_inconclusive_without_replacement(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        cfg.max_iters = 1
        cfg.patience = 1
        cfg.optimization_key = "product:busy"
        FakeRun(scores=[[3] * 10], task_scores=[100.0]).install(monkeypatch)
        first = orchestrator.run_loop_sync(cfg)
        first_id = storage.Storage(cfg.db_path).get_run(first.run_id)["incumbent_id"]
        calls = 0

        def always_conflict(self, **kwargs):
            nonlocal calls
            calls += 1
            raise storage.IncumbentConflict(first_id)

        monkeypatch.setattr(storage.Storage, "resolve_incumbent_challenge", always_conflict)
        FakeRun(scores=[[3] * 10], task_scores=[100.0]).install(monkeypatch)
        second = orchestrator.run_loop_sync(cfg)
        saved_store = storage.Storage(cfg.db_path)
        saved = saved_store.get_run(second.run_id)

        assert calls == 2
        assert second.challenge_outcome == "inconclusive"
        assert saved["challenge_outcome"] == "inconclusive"
        assert len(saved["challenge_results"]["arbitration_conflicts"]) == 2
        assert (
            saved_store.get_active_incumbent(
                optimization_key="product:busy",
                domain=saved["domain"],
                domain_version=saved["evaluation_plan"]["domain_version"],
                evaluator_version=saved["evaluation_plan"]["evaluator_version"],
                artifact_policy_version=saved["artifact_policy"]["version"],
            )["id"]
            == first_id
        )

    def test_converges_when_scores_plateau(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        # Iter 1: SUS=100. Subsequent iters: SUS=100 (no gain) -> stale accumulates.
        high = [5, 1, 5, 1, 5, 1, 5, 1, 5, 1]
        FakeRun(scores=[high] * 5).install(monkeypatch)
        result = orchestrator.run_loop_sync(cfg)
        # First iter sets best=100. Next 3 hit patience -> converged on iter 4.
        assert result.status == "converged"
        assert result.best_score == 100.0
        assert result.best_iter == 1
        assert result.iterations == 4

    def test_exhausted_when_scores_keep_improving(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        # Monotonically rising scores so patience never triggers.
        scores = [
            [2, 4, 2, 4, 2, 4, 2, 4, 2, 4],  # SUS 20
            [3, 3, 3, 3, 3, 3, 3, 3, 3, 3],  # SUS 50
            [4, 2, 4, 2, 4, 2, 4, 2, 4, 2],  # SUS 75
            [5, 1, 5, 1, 5, 1, 5, 1, 5, 1],  # SUS 100
            [5, 1, 5, 1, 5, 1, 5, 1, 5, 1],  # SUS 100 (no gain)
        ]
        cfg.max_iters = 4  # stop before patience triggers
        FakeRun(scores=scores).install(monkeypatch)
        result = orchestrator.run_loop_sync(cfg)
        assert result.status == "exhausted"
        assert result.best_score == 100.0
        assert result.iterations == 4


class TestErrorHandling:
    def test_single_iter_failure_continues(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        # Iter 1 fails. Iters 2-3 succeed at SUS 50. Iter 4 no-op -> converged on 5.
        scores = [
            [5, 1] * 5,  # (placeholder, iter 1 fails)
            [3, 3] * 5,  # SUS 50
            [3, 3] * 5,  # SUS 50 (stale)
            [3, 3] * 5,  # SUS 50 (stale)
            [3, 3] * 5,  # SUS 50 (stale, converges)
        ]
        FakeRun(scores=scores, fail_on={1}).install(monkeypatch)
        result = orchestrator.run_loop_sync(cfg)
        # Best-score iter is the first successful one (iter 2, SUS 50).
        assert result.best_score == 50.0
        assert result.status == "converged"

    def test_consecutive_failures_trigger_errored_status(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        # Every iter fails -> stale hits patience -> status=errored.
        dummy = [[3] * 10] * 5
        FakeRun(scores=dummy, fail_on={1, 2, 3, 4, 5}).install(monkeypatch)
        result = orchestrator.run_loop_sync(cfg)
        assert result.status == "errored"

    def test_account_error_stops_without_retrying(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        calls = []

        async def rejected(*args, **kwargs):
            calls.append(1)
            raise run_errors.AccountError("Generator run failed: 'Invalid API key'")

        monkeypatch.setattr(orchestrator.generator, "generate", rejected)
        result = orchestrator.run_loop_sync(cfg)
        assert result.status == "errored"
        assert len(calls) == 1
        run = storage.Storage(cfg.db_path).get_run(result.run_id)
        assert "Invalid API key" in run["error"]

    def test_errored_run_does_not_leave_phase_lingering(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        FakeRun(scores=[[3] * 10] * 3, fail_on={1, 2, 3}).install(monkeypatch)
        orchestrator.run_loop_sync(cfg)
        store = storage.Storage(cfg.db_path)
        runs = store.list_runs()
        assert runs[0]["current_iter"] is None
        assert runs[0]["current_phase"] is None

    def test_all_iters_failing_records_no_sentinel_score(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        """When zero iterations complete, best_score should be None, not -1."""
        FakeRun(scores=[[3] * 10] * 5, fail_on={1, 2, 3, 4, 5}).install(monkeypatch)
        result = orchestrator.run_loop_sync(cfg)
        assert result.status == "errored"
        # The persisted run should not show -1 as a score.
        store = storage.Storage(cfg.db_path)
        run = store.list_runs()[0]
        assert run["best_score"] is None or run["best_score"] >= 0
        # LoopResult.best_score should likewise be None or sentinel that callers can detect.
        assert result.best_score is None or result.best_score >= 0


class TestArtifacts:
    def test_writes_site_html_per_iter(
        self, cfg: orchestrator.LoopConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        FakeRun(scores=[[5, 1] * 5] * 4).install(monkeypatch)
        result = orchestrator.run_loop_sync(cfg)
        run_dir = tmp_path / f"run_{result.run_id:04d}"
        assert (run_dir / "iter_001" / "site.html").is_file()

    def test_persists_iterations_with_feedback_and_suggestions(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        FakeRun(
            scores=[[5, 1] * 5],
            feedbacks=["great job"],
            suggestions=[["ship it"]],
        ).install(monkeypatch)
        cfg.max_iters = 1
        cfg.patience = 1
        orchestrator.run_loop_sync(cfg)
        store = storage.Storage(cfg.db_path)
        iters = store.iterations_for_run(1)
        assert "Behavioral task completion: 5/5" in iters[0]["feedback"]
        assert "great job" in iters[0]["feedback"]
        assert iters[0]["suggestions"] == ["ship it"]

    def test_invalid_artifact_is_retained_but_cannot_be_promoted(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        cfg.max_iters = 1
        cfg.patience = 1
        FakeRun(
            scores=[[5, 1] * 5],
            task_scores=[100.0],
            htmls=[
                (
                    '<!doctype html><html><body><script src="https://example.com/app.js">'
                    "</script></body></html>"
                )
            ],
        ).install(monkeypatch)

        result = orchestrator.run_loop_sync(cfg)
        saved = storage.Storage(cfg.db_path).iterations_for_run(result.run_id)[0]

        assert result.best_iter == 0
        assert saved["promotion_eligible"] is False
        assert saved["promoted"] is False
        assert saved["promotion_reason"] == "blocked_by_guardrail"
        assert saved["artifact_validation"]["passed"] is False


class TestProgressBeforeFirstWinner:
    """A run that is still repairing itself is not stalled."""

    @staticmethod
    def _run(cfg, monkeypatch, task_scores, hidden_nodes):
        run = FakeRun(scores=[[5, 1] * 5] * len(task_scores), task_scores=task_scores)
        run.install(monkeypatch)

        async def render(html, viewport=(1280, 800)):
            node = {"target": ["#cartClose"], "any": [{"id": "x", "message": "hidden"}]}
            count = hidden_nodes[run.iter - 1]
            violations = [{"id": "x", "impact": "serious", "nodes": [node] * count}]
            return RenderResult(b"png", "<html></html>", violations if count else [])

        monkeypatch.setattr(orchestrator.renderer, "render", render)
        cfg.max_iters = len(task_scores)
        return orchestrator.run_loop_sync(cfg)

    def test_live_run_15_would_have_kept_going(self, cfg, monkeypatch):
        # Blocked three times while improving; version 4 clears the last problem.
        result = self._run(cfg, monkeypatch, [0.0, 0.0, 100.0, 100.0], [53, 2, 2, 0])
        assert result.best_iter == 4
        first = storage.Storage(cfg.db_path).iterations_for_run(result.run_id)[0]
        assert "Must fix" in first["feedback"] and "#cartClose" in first["feedback"]
        assert first["suggestions"][0].startswith("Fix every item")

    def test_a_clean_version_that_completes_nothing_does_not_win(self, cfg, monkeypatch):
        result = self._run(cfg, monkeypatch, [0.0, 0.0, 100.0], [2, 0, 0])
        saved = storage.Storage(cfg.db_path).iterations_for_run(result.run_id)
        assert [it["promoted"] for it in saved] == [False, False, True]
        assert saved[1]["promotion_reason"] == "no_task_completed"
        assert saved[2]["parent_iter"] == 2  # still evolving the latest version
        assert result.best_iter == 3

    def test_a_blocked_run_that_stops_improving_still_stops(self, cfg, monkeypatch):
        result = self._run(cfg, monkeypatch, [0.0] * 8, [2] * 8)
        assert (result.status, result.iterations) == ("converged", 3)

    def test_trading_tasks_for_fewer_problems_is_not_progress(self, cfg, monkeypatch):
        result = self._run(cfg, monkeypatch, [100.0, 0.0, 0.0, 0.0], [5, 4, 3, 2])
        assert (result.status, result.iterations) == ("converged", 3)


class TestBudget:
    """Daily-budget guard aborts the loop before spending more."""

    def test_breaks_loop_when_budget_reached(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        cfg.daily_budget_usd = 1.00  # very tight
        cfg.max_iters = 5
        cfg.patience = 5
        # Each iteration costs $0.40 (gen) + $0.20 (critic) = $0.60.
        # Iter 1 spends $0.60 (used $0.60). Iter 2 starts at $0.60 < $1.00
        # so proceeds, spends another $0.60, total $1.20. Iter 3 sees
        # $1.20 >= $1.00 and short-circuits.
        scores = [[5, 1] * 5] * 5
        FakeRun(scores=scores).install(monkeypatch, gen_cost=0.40, critic_cost=0.20)
        result = orchestrator.run_loop_sync(cfg)
        assert result.status == "budget_exhausted"
        # Exactly 2 iters committed to DB.
        store = storage.Storage(cfg.db_path)
        assert len(store.iterations_for_run(result.run_id)) == 2

    def test_no_budget_means_no_check(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        cfg.daily_budget_usd = None
        cfg.max_iters = 2
        cfg.patience = 2
        FakeRun(scores=[[5, 1] * 5] * 2).install(monkeypatch, gen_cost=5.00, critic_cost=5.00)
        result = orchestrator.run_loop_sync(cfg)
        # Both iters ran despite spending $20 — no cap.
        assert result.iterations == 2
        assert result.status in ("converged", "exhausted")

    def test_iter_cost_persisted(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        cfg.max_iters = 1
        cfg.patience = 1
        FakeRun(scores=[[5, 1] * 5]).install(monkeypatch, gen_cost=0.30, critic_cost=0.15)
        orchestrator.run_loop_sync(cfg)
        store = storage.Storage(cfg.db_path)
        iters = store.iterations_for_run(1)
        assert iters[0]["cost_usd"] == pytest.approx(0.45)
        run = store.get_run(1)
        assert run["total_cost_usd"] == pytest.approx(0.45)


class TestFeedbackFlow:
    def test_critic_output_feeds_next_generator_call(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        run = FakeRun(
            scores=[[3] * 10, [3] * 10, [3] * 10, [3] * 10],
            feedbacks=["f1", "f2", "f3", "f4"],
            suggestions=[["s1"], ["s2"], ["s3"], ["s4"]],
        )
        run.install(monkeypatch)
        orchestrator.run_loop_sync(cfg)

        # 1st request has no prior feedback; 2nd should have f1+s1 etc.
        reqs = run.generated_requests
        assert reqs[0].prior_html is None
        assert reqs[0].critic_feedback is None
        assert "f1" in reqs[1].critic_feedback
        assert "s1" in reqs[1].suggestions
        assert reqs[1].prior_html is not None

    def test_regression_reseeds_from_best_iteration(
        self, cfg: orchestrator.LoopConfig, monkeypatch: pytest.MonkeyPatch
    ):
        """Greedy hill-climb: after a score regression, the next generation
        evolves from the best iteration's artifacts, not the regressed ones."""
        run = FakeRun(
            scores=[
                [4, 2] * 5,  # iter 1: SUS 75 -> becomes best
                [3, 3] * 5,  # iter 2: SUS 50 -> regression
                [3, 3] * 5,  # iter 3
                [3, 3] * 5,  # iter 4 (patience=3 -> converged)
            ],
            feedbacks=["f1", "f2", "f3", "f4"],
            suggestions=[["s1"], ["s2"], ["s3"], ["s4"]],
        )
        run.install(monkeypatch)
        result = orchestrator.run_loop_sync(cfg)
        assert result.best_iter == 1

        reqs = run.generated_requests
        # Iter 2 evolves from iter 1 (the best so far) — unchanged behavior.
        assert "iter 1" in reqs[1].prior_html
        assert "f1" in reqs[1].critic_feedback
        # Iter 3 must NOT evolve from the regressed iter 2: it re-seeds from
        # the best iteration's HTML and critique.
        assert "iter 1" in reqs[2].prior_html
        assert "f1" in reqs[2].critic_feedback
        assert "s1" in reqs[2].suggestions

        saved = storage.Storage(cfg.db_path).iterations_for_run(result.run_id)
        assert saved[0]["parent_iter"] is None
        assert saved[1]["parent_iter"] == 1
        assert saved[2]["parent_iter"] == 1
