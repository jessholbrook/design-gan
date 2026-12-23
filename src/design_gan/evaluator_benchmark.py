"""Labeled validity benchmark for browser-task actors.

The benchmark is deliberately product-shaped rather than a generic web-agent
suite. It records whether an actor correctly accepts or rejects concrete
landing-page, lead-form, and storefront behaviors. Alternate actors can be passed to
``run_benchmark`` without connecting them to the optimization loop.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Any

from . import artifact_policy, browser_evaluator, incumbent_ledger, storage

Evaluator = Callable[..., Awaitable[browser_evaluator.EvaluationResult]]
CORPUS_VERSION = 10
REPORT_VERSION = 2
DEFAULT_CONFIDENCE_LEVEL = 0.95
INTERVAL_SCOPE = (
    "Descriptive uncertainty for this curated corpus only; cases are not a random "
    "sample of production artifacts, and repeated attempts are not independent "
    "production samples."
)

# This is an initial evidence-collection gate, not a claim of production
# representativeness. It is deliberately concrete for the three v2 domains and
# can only change with an explicit policy-version bump.
ADMISSION_POLICY_VERSION = 1
ADMISSION_DOMAINS = ("landing-page", "lead-generation", "storefront")
ADMISSION_MIN_CASES = 24
ADMISSION_MIN_CASES_PER_DOMAIN = 8
ADMISSION_MIN_LABELS_PER_DOMAIN = 3
ADMISSION_MIN_RUNS_PER_DOMAIN = 3
ADMISSION_MAX_CASES_PER_RUN = 4

# Human-label collection should not simply mirror the evaluator's failure queue:
# doing so would over-sample observed failures and show the reviewer the answer
# being audited. This policy only controls candidate selection. The human label
# remains independent and the admission audit below remains the final gate.
REVIEW_SAMPLING_POLICY_VERSION = 1
REVIEW_MAX_CANDIDATES_PER_RUN = ADMISSION_MAX_CASES_PER_RUN


def proportion_interval(
    events: int,
    total: int,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> dict[str, Any]:
    """Two-sided Wilson interval for an observed binary proportion."""
    if total < 0 or events < 0 or events > total:
        raise ValueError("events and total must satisfy 0 <= events <= total")
    if not 0.5 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0.5 and 1")
    if total == 0:
        return {
            "events": 0,
            "total": 0,
            "estimate": None,
            "lower": 0.0,
            "upper": 1.0,
        }
    estimate = events / total
    z = NormalDist().inv_cdf(0.5 + confidence_level / 2)
    denominator = 1 + z**2 / total
    center = (estimate + z**2 / (2 * total)) / denominator
    radius = z * ((estimate * (1 - estimate) / total + z**2 / (4 * total**2)) ** 0.5) / denominator
    return {
        "events": events,
        "total": total,
        "estimate": estimate,
        "lower": max(0.0, center - radius),
        "upper": min(1.0, center + radius),
    }


def _counts(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def corpus_composition(cases: Iterable[BenchmarkCase]) -> dict[str, Any]:
    """Summarize the concrete axes represented by a labeled corpus."""
    items = tuple(cases)
    return {
        "cases": len(items),
        "by_domain": _counts(case.domain for case in items),
        "by_expected_outcome": _counts("pass" if case.expected_pass else "fail" for case in items),
        "by_behavior": _counts(case.task.behavior for case in items),
        "by_interaction": _counts(case.task.interaction for case in items),
        "by_viewport": _counts(
            f"{case.task.viewport[0]}x{case.task.viewport[1]}" for case in items
        ),
        "by_provenance": _counts(str(case.provenance.get("source") or "unknown") for case in items),
    }


@dataclass(frozen=True)
class CaseReview:
    reviewer: str
    rationale: str
    reviewed_at: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkCase:
    id: str
    domain: str
    task: browser_evaluator.BrowserTask
    html: str
    expected_pass: bool
    provenance: dict[str, Any] = field(default_factory=lambda: {"source": "built-in"})
    review: CaseReview | None = None

    def to_fixture(self) -> dict[str, Any]:
        fixture = {
            "fixture_version": 1,
            "id": self.id,
            "domain": self.domain,
            "task": self.task.to_dict(),
            "html": self.html,
            "expected_pass": self.expected_pass,
            "provenance": self.provenance,
        }
        if self.review is not None:
            fixture["review"] = self.review.to_dict()
        return fixture


@dataclass(frozen=True)
class ReviewCandidate:
    """One task outcome from immutable run history awaiting an operator label."""

    run_id: int
    iteration: int
    task_id: str
    task_name: str
    task_instruction: str
    domain: str
    observed_pass: bool
    passed_trials: int
    total_trials: int
    errors: tuple[str, ...]
    artifact_sha256: str
    suggested_case_id: str
    captured_case_ids: tuple[str, ...] = ()
    audited_case_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CorpusReadinessReport:
    policy_version: int
    ready: bool
    requirements: dict[str, Any]
    qualifying_cases: int
    excluded_cases: tuple[dict[str, Any], ...]
    by_domain: dict[str, int]
    by_label: dict[str, int]
    by_domain_label: dict[str, dict[str, int]]
    distinct_runs_by_domain: dict[str, int]
    cases_by_run: dict[str, int]
    blockers: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


@dataclass(frozen=True)
class BenchmarkCaseResult:
    id: str
    domain: str
    expected_pass: bool
    actual_pass: bool
    correct: bool
    score: float
    errors: tuple[str, ...]


@dataclass(frozen=True)
class BenchmarkReport:
    corpus_version: int
    actor: str
    results: tuple[BenchmarkCaseResult, ...]
    composition: dict[str, Any]
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL

    @property
    def correct(self) -> int:
        return sum(result.correct for result in self.results)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_version": REPORT_VERSION,
            "corpus_version": self.corpus_version,
            "actor": self.actor,
            "correct": self.correct,
            "total": self.total,
            "accuracy": self.accuracy,
            "composition": self.composition,
            "uncertainty": {
                "method": "wilson-score",
                "confidence_level": self.confidence_level,
                "accuracy": proportion_interval(self.correct, self.total, self.confidence_level),
                "scope": INTERVAL_SCOPE,
            },
            "results": [asdict(result) for result in self.results],
        }

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def _task(
    case_id: str,
    behavior: str,
    *,
    interaction: str = "pointer",
    viewport: tuple[int, int] = (1280, 800),
) -> browser_evaluator.BrowserTask:
    return browser_evaluator.BrowserTask(
        id=case_id,
        name=case_id.replace("-", " "),
        instruction=f"Exercise {behavior} and verify a meaningful response.",
        behavior=behavior,
        viewport=viewport,
        interaction=interaction,
    )


BENCHMARK_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase(
        "landing-marked-action",
        "landing-page",
        _task("landing-marked-action", "primary-action"),
        """<html><body><button data-primary-action
        onclick="document.querySelector('output').textContent='Started'">Start</button>
        <output></output></body></html>""",
        True,
    ),
    BenchmarkCase(
        "landing-keyboard-action",
        "landing-page",
        _task("landing-keyboard-action", "primary-action", interaction="keyboard"),
        """<html><body><button data-primary-action
        onclick="document.querySelector('output').textContent='Started'">Start</button>
        <output></output></body></html>""",
        True,
    ),
    BenchmarkCase(
        "landing-mobile-keyboard-action",
        "landing-page",
        _task(
            "landing-mobile-keyboard-action",
            "primary-action",
            interaction="keyboard",
            viewport=(390, 844),
        ),
        """<html><body><button data-primary-action
        onclick="document.querySelector('output').textContent='Started'">Start</button>
        <output></output></body></html>""",
        True,
    ),
    BenchmarkCase(
        "landing-no-response",
        "landing-page",
        _task("landing-no-response", "primary-action"),
        "<html><body><button data-primary-action>Start</button></body></html>",
        False,
    ),
    BenchmarkCase(
        "landing-disabled-action",
        "landing-page",
        _task("landing-disabled-action", "primary-action"),
        "<html><body><button data-primary-action disabled>Start</button></body></html>",
        False,
    ),
    BenchmarkCase(
        "landing-mobile-hidden-action",
        "landing-page",
        _task(
            "landing-mobile-hidden-action",
            "primary-action",
            viewport=(390, 844),
        ),
        """<html><head><style>@media(max-width:500px){button{display:none}}</style></head>
        <body><button data-primary-action onclick="document.body.textContent='Done'">
        Start</button></body></html>""",
        False,
    ),
    BenchmarkCase(
        "landing-cookie-control-only",
        "landing-page",
        _task("landing-cookie-control-only", "primary-action"),
        """<html><body><div id="cookie"><p>Cookies</p>
        <button onclick="document.querySelector('#cookie').remove()">Accept</button>
        </div><main><h1>Product</h1></main></body></html>""",
        False,
    ),
    BenchmarkCase(
        "landing-primary-among-cookie-controls",
        "landing-page",
        _task("landing-primary-among-cookie-controls", "primary-action"),
        """<html><body><div id="cookie"><button
        onclick="document.querySelector('#cookie').remove()">Accept</button></div>
        <main><button class="hero-cta"
        onclick="document.querySelector('output').textContent='Booking started'">Book tour</button>
        <output></output></main></body></html>""",
        True,
    ),
    BenchmarkCase(
        "landing-action-runtime-error",
        "landing-page",
        _task("landing-action-runtime-error", "primary-action"),
        """<html><body><button data-primary-action
        onclick="document.querySelector('output').textContent='Started';throw new Error('broken')">
        Start</button><output></output></body></html>""",
        False,
    ),
    BenchmarkCase(
        "lead-marked-form",
        "lead-generation",
        _task("lead-marked-form", "form-completion"),
        """<html><body><form data-primary-action
        onsubmit="event.preventDefault();this.outerHTML='<p>Thanks</p>'">
        <label>Name<input required></label><label>Email<input type="email" required></label>
        <button type="submit">Request demo</button></form></body></html>""",
        True,
    ),
    BenchmarkCase(
        "lead-primary-among-distractors",
        "lead-generation",
        _task("lead-primary-among-distractors", "form-completion"),
        """<html><body><form role="search"><input type="search"><button>Search</button></form>
        <form data-primary-action onsubmit="event.preventDefault();this.outerHTML='<p>Thanks</p>'">
        <label>Work email<input type="email" required></label>
        <button type="submit">Contact sales</button></form></body></html>""",
        True,
    ),
    BenchmarkCase(
        "lead-keyboard-form",
        "lead-generation",
        _task("lead-keyboard-form", "form-completion", interaction="keyboard"),
        """<html><body><form data-primary-action
        onsubmit="event.preventDefault();this.outerHTML='<p>Thanks</p>'">
        <label>Email<input type="email" required></label>
        <button type="submit">Request demo</button></form></body></html>""",
        True,
    ),
    BenchmarkCase(
        "lead-mobile-keyboard-form",
        "lead-generation",
        _task(
            "lead-mobile-keyboard-form",
            "form-completion",
            interaction="keyboard",
            viewport=(390, 844),
        ),
        """<html><body><form data-primary-action
        onsubmit="event.preventDefault();this.outerHTML='<p>Request received</p>'">
        <label>Email<input type="email" required></label>
        <button type="submit">Request demo</button></form></body></html>""",
        True,
    ),
    BenchmarkCase(
        "lead-no-success-state",
        "lead-generation",
        _task("lead-no-success-state", "form-completion"),
        """<html><body><form onsubmit="event.preventDefault()">
        <label>Email<input type="email" required></label>
        <button type="submit">Request demo</button></form></body></html>""",
        False,
    ),
    BenchmarkCase(
        "lead-missing-form",
        "lead-generation",
        _task("lead-missing-form", "form-completion"),
        '<html><body><a href="#contact">Contact us</a><section id="contact"></section></body></html>',
        False,
    ),
    BenchmarkCase(
        "lead-spinner-without-success",
        "lead-generation",
        _task("lead-spinner-without-success", "form-completion"),
        """<html><body><form data-primary-action onsubmit="event.preventDefault();
        this.querySelector('button').textContent='Sending…'">
        <label>Email<input type="email" required></label>
        <button type="submit">Request demo</button></form></body></html>""",
        False,
    ),
    BenchmarkCase(
        "lead-explicit-received-state",
        "lead-generation",
        _task("lead-explicit-received-state", "form-completion"),
        """<html><body><form data-primary-action onsubmit="event.preventDefault();
        document.querySelector('[role=status]').textContent='Request received'">
        <label>Email<input type="email" required></label>
        <button type="submit">Request demo</button></form><p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-cart-state",
        "storefront",
        _task("storefront-cart-state", "cart-addition"),
        """<html><body><button data-primary-action
        onclick="this.textContent='Added to cart';document.querySelector('output').textContent='Cart (1)'">
        Add to cart</button><output>Cart (0)</output></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-keyboard-cart",
        "storefront",
        _task("storefront-keyboard-cart", "cart-addition", interaction="keyboard"),
        """<html><body><button data-primary-action
        onclick="this.textContent='Added to bag';document.querySelector('output').textContent='Bag (1)'">
        Add to bag</button><output>Bag (0)</output></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-mobile-keyboard-cart",
        "storefront",
        _task(
            "storefront-mobile-keyboard-cart",
            "cart-addition",
            interaction="keyboard",
            viewport=(390, 844),
        ),
        """<html><body><button data-primary-action
        onclick="document.querySelector('output').textContent='Cart (1)'">Add to cart</button>
        <output>Cart (0)</output></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-generic-change",
        "storefront",
        _task("storefront-generic-change", "cart-addition"),
        """<html><body><button data-primary-action
        onclick="document.querySelector('output').textContent='Please wait'">Add to cart</button>
        <output></output></body></html>""",
        False,
    ),
    BenchmarkCase(
        "storefront-preexisting-cart-count",
        "storefront",
        _task("storefront-preexisting-cart-count", "cart-addition"),
        """<html><body><p>Cart (1)</p><button data-primary-action
        onclick="document.querySelector('output').textContent='Please wait'">Add to cart</button>
        <output></output></body></html>""",
        False,
    ),
    # Corpus v5: responses that are pre-rendered but not perceivable until activated.
    # The first case reduces live Run 7, iteration 1, which semantic-v4 scored 0/10.
    BenchmarkCase(
        "landing-fade-in-dialog",
        "landing-page",
        _task("landing-fade-in-dialog", "primary-action"),
        """<html><head><style>
        #overlay{position:fixed;inset:0;display:flex;opacity:0;pointer-events:none;
          transition:opacity .2s}
        #overlay.open{opacity:1;pointer-events:all}</style></head><body>
        <button data-primary-action
          onclick="document.querySelector('#overlay').classList.add('open')">Book a walk</button>
        <div id="overlay"><div role="dialog" aria-label="Book"><h2>Your details</h2></div></div>
        </body></html>""",
        True,
    ),
    BenchmarkCase(
        "landing-keyboard-fade-in-dialog",
        "landing-page",
        _task("landing-keyboard-fade-in-dialog", "primary-action", interaction="keyboard"),
        """<html><head><style>
        #overlay{position:fixed;inset:0;display:flex;opacity:0;pointer-events:none;
          transition:opacity .2s}
        #overlay.open{opacity:1;pointer-events:all}</style></head><body>
        <button data-primary-action
          onclick="document.querySelector('#overlay').classList.add('open')">Book a walk</button>
        <div id="overlay"><div role="dialog" aria-label="Book"><h2>Your details</h2></div></div>
        </body></html>""",
        True,
    ),
    BenchmarkCase(
        "landing-dead-action-hidden-dialog",
        "landing-page",
        _task("landing-dead-action-hidden-dialog", "primary-action"),
        """<html><head><style>
        #overlay{position:fixed;inset:0;display:flex;opacity:0;pointer-events:none;
          transition:opacity .2s}
        #overlay.open{opacity:1;pointer-events:all}</style></head><body>
        <button data-primary-action>Book a walk</button>
        <div id="overlay"><div role="dialog" aria-label="Book"><h2>Your details</h2></div></div>
        </body></html>""",
        False,
    ),
    BenchmarkCase(
        "landing-off-screen-drawer",
        "landing-page",
        _task("landing-off-screen-drawer", "primary-action"),
        """<html><head><style>aside{position:fixed;top:0;right:0;width:300px;
        transform:translateX(100%)}aside.open{transform:none}</style></head><body>
        <button data-primary-action onclick="document.querySelector('aside').className='open'">
        Get started</button><aside>Choose a plan</aside></body></html>""",
        True,
    ),
    BenchmarkCase(
        "landing-collapsed-panel",
        "landing-page",
        _task("landing-collapsed-panel", "primary-action"),
        """<html><head><style>#panel{max-height:0;overflow:hidden}
        #panel.open{max-height:200px}</style></head><body>
        <button data-primary-action onclick="document.querySelector('#panel').className='open'">
        Get started</button><div id="panel"><p>Choose a plan</p></div></body></html>""",
        True,
    ),
    BenchmarkCase(
        "landing-punctuation-only-response",
        "landing-page",
        _task("landing-punctuation-only-response", "primary-action"),
        """<html><body><button data-primary-action
        onclick="document.querySelector('output').textContent='.'">Start</button>
        <output></output></body></html>""",
        False,
    ),
    BenchmarkCase(
        "lead-fade-in-success",
        "lead-generation",
        _task("lead-fade-in-success", "form-completion"),
        """<html><body><form data-primary-action onsubmit="event.preventDefault();
        document.querySelector('[role=status]').style.opacity=1">
        <label>Email<input type="email" required></label>
        <button type="submit">Request demo</button></form>
        <p role="status" style="opacity:0">Request received</p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-fade-in-cart",
        "storefront",
        _task("storefront-fade-in-cart", "cart-addition"),
        """<html><body><button data-primary-action
        onclick="document.querySelector('aside').style.opacity=1">Add to cart</button>
        <aside style="opacity:0">Added to cart</aside></body></html>""",
        True,
    ),
    # Corpus v6: shops that keep "Add to cart" inside a product's own view. The first
    # case reduces live Run 11, iteration 1, which semantic-v5 scored 0/10.
    BenchmarkCase(
        "storefront-product-dialog",
        "storefront",
        _task("storefront-product-dialog", "cart-addition"),
        """<html><head><style>
        #modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer}</style></head><body>
        <button aria-label="Open shopping cart">Cart <b hidden>0</b></button>
        <button>Under $50</button>
        <article class="card" tabindex="0"
          onclick="document.querySelector('#modal').className='open'"
          onkeydown="if(event.key==='Enter')this.click()">
          <h3>Morning Mug</h3><p>A mug to save for slow mornings.</p><p>$38</p></article>
        <div id="modal"><div role="dialog"><h2>Morning Mug</h2><button aria-label="Close">x</button>
        <button data-primary-action
          onclick="document.querySelector('[role=status]').textContent='Mug added to cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-keyboard-product-dialog",
        "storefront",
        _task(
            "storefront-keyboard-product-dialog",
            "cart-addition",
            interaction="keyboard",
            viewport=(390, 844),
        ),
        """<html><head><style>
        #modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer}</style></head><body>
        <button aria-label="Open shopping cart">Cart <b hidden>0</b></button>
        <button>Under $50</button>
        <article class="card" tabindex="0"
          onclick="document.querySelector('#modal').className='open'"
          onkeydown="if(event.key==='Enter')this.click()">
          <h3>Morning Mug</h3><p>A mug to save for slow mornings.</p><p>$38</p></article>
        <div id="modal"><div role="dialog"><h2>Morning Mug</h2><button aria-label="Close">x</button>
        <button data-primary-action
          onclick="document.querySelector('[role=status]').textContent='Mug added to cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-product-dialog-dead-add",
        "storefront",
        _task("storefront-product-dialog-dead-add", "cart-addition"),
        """<html><head><style>
        #modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer}</style></head><body>
        <button aria-label="Open shopping cart">Cart <b hidden>0</b></button>
        <button>Under $50</button>
        <article class="card" tabindex="0"
          onclick="document.querySelector('#modal').className='open'"
          onkeydown="if(event.key==='Enter')this.click()">
          <h3>Morning Mug</h3><p>A mug to save for slow mornings.</p><p>$38</p></article>
        <div id="modal"><div role="dialog"><h2>Morning Mug</h2><button aria-label="Close">x</button>
        <button data-primary-action>Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        False,
    ),
    BenchmarkCase(
        "storefront-keyboard-mouse-only-card",
        "storefront",
        _task("storefront-keyboard-mouse-only-card", "cart-addition", interaction="keyboard"),
        """<html><head><style>
        #modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer}</style></head><body>
        <button aria-label="Open shopping cart">Cart <b hidden>0</b></button>
        <button>Under $50</button>
        <article class="card"
          onclick="document.querySelector('#modal').className='open'">
          <h3>Morning Mug</h3><p>A mug to save for slow mornings.</p><p>$38</p></article>
        <div id="modal"><div role="dialog"><h2>Morning Mug</h2><button aria-label="Close">x</button>
        <button data-primary-action
          onclick="document.querySelector('[role=status]').textContent='Mug added to cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        False,
    ),
    BenchmarkCase(
        "storefront-linked-product",
        "storefront",
        _task("storefront-linked-product", "cart-addition"),
        """<html><head><style>section{display:none}
        section:target{display:block}</style></head><body>
        <a href="#all">Shop now</a><a href="#cart">Bag</a>
        <ul><li><button aria-label="Save to wishlist">+</button>
        <h3><a href="#mug">Morning Mug</a></h3><p>$38</p></li></ul>
        <section id="mug"><h2>Morning Mug</h2><button
          onclick="document.querySelector('output').textContent='Bag (1)'">Add to bag</button>
        </section><output></output></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-open-filled-cart",
        "storefront",
        _task("storefront-open-filled-cart", "cart-addition"),
        """<html><body><button
        onclick="document.querySelector('aside').hidden=false">Open cart</button>
        <aside hidden>In your cart: Morning Mug</aside></body></html>""",
        False,
    ),
    # Corpus v7: shops that use plain styled text for products, or that need an option
    # picked first. These reduce live Runs 13 and 14, which semantic-v6 misjudged.
    BenchmarkCase(
        "storefront-plain-text-product",
        "storefront",
        _task("storefront-plain-text-product", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer;width:240px}
        .picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <button aria-pressed="true">All</button><button aria-pressed="false">Mugs</button>
        <div role="list"><div class="product-card card" role="listitem" tabindex="0"
          aria-label="Morning Mug, $38. Click to view details." onclick="modal.className='open'">
          <div class="picture"><span aria-hidden="true">&#9749;</span></div>
          <div class="product-info"><div>Morning Mug</div><span>$38</span>
          <span class="product-cta" style="pointer-events:none">View</span></div></div></div>
        <div id="modal"><div role="dialog"><p>Morning Mug</p><button aria-label="Close">x</button>
        
        <button onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-required-option",
        "storefront",
        _task("storefront-required-option", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer;width:240px}
        .picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <button aria-pressed="true">All</button><button aria-pressed="false">Mugs</button>
        <article class="card" tabindex="0" onclick="modal.className='open'">
          <h3>Morning Mug</h3><p>$38</p></article>
        <div id="modal"><div role="dialog"><p>Morning Mug</p><button aria-label="Close">x</button>
        <div role="radiogroup" aria-label="Choose a glaze">
        <button role="radio" aria-checked="false" aria-label="Sage" onclick="this.ariaChecked='true';add.disabled=false">o</button>
        <button role="radio" aria-checked="false" aria-label="Ocean" onclick="this.ariaChecked='true';add.disabled=false">o</button></div>
        <button id="add" disabled onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-keyboard-required-option",
        "storefront",
        _task("storefront-keyboard-required-option", "cart-addition", interaction="keyboard"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer;width:240px}
        .picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <button aria-pressed="true">All</button><button aria-pressed="false">Mugs</button>
        <button class="card" onclick="modal.className='open'"><img alt="Mug" width="90" height="90">
          Morning Mug $38</button>
        <div id="modal"><div role="dialog"><p>Morning Mug</p><button aria-label="Close">x</button>
        <div role="radiogroup" aria-label="Choose a glaze">
        <button role="radio" aria-checked="false" aria-label="Sage" onclick="this.ariaChecked='true';add.disabled=false">o</button>
        <button role="radio" aria-checked="false" aria-label="Ocean" onclick="this.ariaChecked='true';add.disabled=false">o</button></div>
        <button id="add" disabled onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-option-requested-on-add",
        "storefront",
        _task("storefront-option-requested-on-add", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer;width:240px}
        .picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <button aria-pressed="true">All</button><button aria-pressed="false">Mugs</button>
        <article class="card" tabindex="0" onclick="modal.className='open'">
          <h3>Morning Mug</h3><p>$38</p></article>
        <div id="modal"><div role="dialog"><p>Morning Mug</p><button aria-label="Close">x</button>
        <fieldset><legend>Size</legend>
        <label><input type="radio" name="size" value="s" style="opacity:0">Small</label>
        <label><input type="radio" name="size" value="l" style="opacity:0">Large</label></fieldset>
        <button onclick="document.querySelector('[role=status]').textContent=
          document.querySelector(':checked')?'Cart (1)':'Please pick a size'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-required-select",
        "storefront",
        _task("storefront-required-select", "cart-addition"),
        """<html><body><h1>Morning Mug</h1><p>$38</p>
        <label>Size <select onchange="buy.disabled=!this.value"><option value="">Choose</option>
        <option value="s">Small</option></select></label>
        <button id="buy" disabled onclick="document.querySelector('output').textContent='Bag (1)'">
        Add to bag</button><output></output></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-card-label-mentions-cart",
        "storefront",
        _task("storefront-card-label-mentions-cart", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer;width:240px}
        .picture{height:120px}</style></head><body>
        <button data-primary-action>Browse the collection</button>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <button aria-pressed="true">All</button><button aria-pressed="false">Mugs</button>
        <article class="card" role="button" tabindex="0" onclick="modal.className='open'"
          aria-label="Morning Mug, $38. Click to view and add to cart.">
          <h3>Morning Mug</h3><p>$38</p><button aria-label="View Morning Mug details">View</button>
          </article>
        <div id="modal"><div role="dialog"><p>Morning Mug</p><button aria-label="Close">x</button>
        
        <button onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-sold-out-first",
        "storefront",
        _task("storefront-sold-out-first", "cart-addition"),
        """<html><body><article><h3>Vase</h3><p>$60</p>
        <button disabled>Add to cart</button></article><article><h3>Mug</h3><p>$38</p><button
        onclick="document.querySelector('output').textContent='Cart (1)'">Add to cart</button>
        </article><output></output></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-option-never-enables-add",
        "storefront",
        _task("storefront-option-never-enables-add", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer;width:240px}
        .picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <button aria-pressed="true">All</button><button aria-pressed="false">Mugs</button>
        <article class="card" tabindex="0" onclick="modal.className='open'">
          <h3>Morning Mug</h3><p>$38</p></article>
        <div id="modal"><div role="dialog"><p>Morning Mug</p><button aria-label="Close">x</button>
        <div role="radiogroup" aria-label="Choose a glaze">
        <button role="radio" aria-checked="false" aria-label="Sage" onclick="this.ariaChecked='true'">o</button>
        <button role="radio" aria-checked="false" aria-label="Ocean" onclick="this.ariaChecked='true'">o</button></div>
        <button id="add" disabled onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        False,
    ),
    BenchmarkCase(
        "storefront-option-dead-add",
        "storefront",
        _task("storefront-option-dead-add", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer;width:240px}
        .picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <button aria-pressed="true">All</button><button aria-pressed="false">Mugs</button>
        <article class="card" tabindex="0" onclick="modal.className='open'">
          <h3>Morning Mug</h3><p>$38</p></article>
        <div id="modal"><div role="dialog"><p>Morning Mug</p><button aria-label="Close">x</button>
        <div role="radiogroup" aria-label="Choose a glaze">
        <button role="radio" aria-checked="false" aria-label="Sage" onclick="this.ariaChecked='true';add.disabled=false">o</button>
        <button role="radio" aria-checked="false" aria-label="Ocean" onclick="this.ariaChecked='true';add.disabled=false">o</button></div>
        <button id="add" disabled>Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        False,
    ),
    BenchmarkCase(
        "storefront-add-throws",
        "storefront",
        _task("storefront-add-throws", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer;width:240px}
        .picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <button aria-pressed="true">All</button><button aria-pressed="false">Mugs</button>
        <article class="card" tabindex="0" onclick="modal.className='open'">
          <h3>Morning Mug</h3><p>$38</p></article>
        <div id="modal"><div role="dialog"><p>Morning Mug</p><button aria-label="Close">x</button>
        
        <button onclick="document.querySelector('[role=status]').textContent='Added to your cart!';null.name">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        False,
    ),
    # Corpus v8: products opened by unfamiliar controls. The tester must find them by
    # trying, and must still fail shops where nothing works. The first and
    # "add-clears-product" reduce live Run 15, which semantic-v7 misread.
    BenchmarkCase(
        "storefront-view-arrow-in-card",
        "storefront",
        _task("storefront-view-arrow-in-card", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer;width:240px}
        .picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <button aria-pressed="true">All</button><button aria-pressed="false">Mugs</button>
        <article class="card" role="button" tabindex="0" aria-label="Morning Mug, $38"
          onclick="modal.className='open'"><div class="picture">&#9749;</div><div>Morning Mug</div><span>$38</span>
          <button aria-label="View Morning Mug" onclick="event.stopPropagation();modal.className='open'">View &rarr;</button>
          </article>
        <div id="modal"><div role="dialog"><p>Morning Mug</p><button aria-label="Close">x</button>
        <button onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-unfamiliar-label",
        "storefront",
        _task("storefront-unfamiliar-label", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer;width:240px}
        .picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <button aria-pressed="true">All</button><button aria-pressed="false">Mugs</button>
        <article class="picture"><div>Morning Mug</div><span>$38</span>
          <button onclick="modal.className='open'">Peek inside</button></article>
        <div id="modal"><div role="dialog"><p>Morning Mug</p><button aria-label="Close">x</button>
        <button onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-first-control-dead",
        "storefront",
        _task("storefront-first-control-dead", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer;width:240px}
        .picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <button aria-pressed="true">All</button><button aria-pressed="false">Mugs</button>
        <article class="card"><div class="picture">&#9749;</div>
          <h3><a href="#" onclick="return false">Morning Mug</a></h3><span>$38</span>
          <button id="peek">&plus;</button></article>
        <div id="modal"><div role="dialog"><p>Morning Mug</p><button aria-label="Close">x</button>
        <button onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p><script>const shelf = document.getElementById('modal');
          document.getElementById('peek').onclick = () => { shelf.className = 'open'; };
          </script></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-price-only-inside",
        "storefront",
        _task("storefront-price-only-inside", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer;width:240px}
        .picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <button aria-pressed="true">All</button><button aria-pressed="false">Mugs</button>
        <section><div class="card" onclick="modal.className='open'"><div class="picture">&#9749;</div>
          <div>Morning Mug</div></div></section>
        <div id="modal"><div role="dialog"><p>Morning Mug</p><button aria-label="Close">x</button>
        <button onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-keyboard-inner-control",
        "storefront",
        _task("storefront-keyboard-inner-control", "cart-addition", interaction="keyboard"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer;width:240px}
        .picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <button aria-pressed="true">All</button><button aria-pressed="false">Mugs</button>
        <article class="card" onclick="modal.className='open'"><div class="picture">&#9749;</div>
          <div>Morning Mug</div><span>$38</span><button>More</button></article>
        <div id="modal"><div role="dialog"><p>Morning Mug</p><button aria-label="Close">x</button>
        <button onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-nothing-opens",
        "storefront",
        _task("storefront-nothing-opens", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer;width:240px}
        .picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <button aria-pressed="true">All</button><button aria-pressed="false">Mugs</button>
        <article class="card" role="button" tabindex="0" aria-label="Morning Mug, $38">
          <div class="picture">&#9749;</div><h3><a href="#">Morning Mug</a></h3><span>$38</span>
          <button>View details</button><button>Save</button></article>
        <div id="modal"><div role="dialog"><p>Morning Mug</p><button aria-label="Close">x</button>
        <button onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        False,
    ),
    BenchmarkCase(
        "storefront-opening-throws",
        "storefront",
        _task("storefront-opening-throws", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer;width:240px}
        .picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <button aria-pressed="true">All</button><button aria-pressed="false">Mugs</button>
        <article class="card" onclick="modal.className='open';null.name"><h3>Morning Mug</h3><p>$38</p></article>
        <div id="modal"><div role="dialog"><p>Morning Mug</p><button aria-label="Close">x</button>
        <button onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        False,
    ),
    BenchmarkCase(
        "storefront-add-clears-product",
        "storefront",
        _task("storefront-add-clears-product", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer;width:240px}
        .picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <button aria-pressed="true">All</button><button aria-pressed="false">Mugs</button>
        <article class="card" role="button" tabindex="0" aria-label="Morning Mug, $38"
          onclick="modal.className='open'"><div class="picture">&#9749;</div><div>Morning Mug</div><span>$38</span>
          <button aria-label="View Morning Mug">View &rarr;</button></article>
        <div id="modal"><div role="dialog"><p>Morning Mug</p><button aria-label="Close">x</button>
        <button onclick="window.product=null;product.name;document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        False,
    ),
    BenchmarkCase(
        "storefront-only-wishlist",
        "storefront",
        _task("storefront-only-wishlist", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{cursor:pointer;width:240px}
        .picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <button aria-pressed="true">All</button><button aria-pressed="false">Mugs</button>
        <article class="picture"><div>Morning Mug</div><span>$38</span>
          <button onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Save to wishlist</button></article>
        <p role="status"></p></body></html>""",
        False,
    ),
    # Corpus v9: "Add to Cart" on a product card that opens the product instead, so an
    # option can be picked first. The first and "view-and-add-label" reduce live Run 17,
    # which semantic-v8 misread. The tester must follow through, not just forgive.
    BenchmarkCase(
        "storefront-add-button-opens-product",
        "storefront",
        _task("storefront-add-button-opens-product", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{width:240px}.picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <article class="card"><div class="picture">&#9749;</div><div>Morning Mug</div><span>$38</span>
          <button onclick="modal.className='open'">+ Choose Glaze &amp; Add to Cart</button></article>
        <article class="card"><div class="picture">&#9749;</div><div>Ramen Bowl</div><span>$38</span>
          <button onclick="modal.className='open'">+ Choose Glaze &amp; Add to Cart</button></article>
        <div id="modal"><div role="dialog" aria-label="Morning Mug"><p>Morning Mug</p><button aria-label="Close">x</button>
          <div class="glazes"><button class="glaze" aria-pressed="false" onclick="this.setAttribute('aria-pressed','true');add.disabled=false">Ash</button>
          <button class="glaze" aria-pressed="false">Iron</button></div><button id="add" disabled onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-add-button-opens-keyboard",
        "storefront",
        _task("storefront-add-button-opens-keyboard", "cart-addition", interaction="keyboard"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{width:240px}.picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <article class="card"><div class="picture">&#9749;</div><div>Morning Mug</div><span>$38</span>
          <button onclick="modal.className='open'">+ Choose Glaze &amp; Add to Cart</button></article>
        <article class="card"><div class="picture">&#9749;</div><div>Ramen Bowl</div><span>$38</span>
          <button onclick="modal.className='open'">+ Choose Glaze &amp; Add to Cart</button></article>
        <div id="modal"><div role="dialog" aria-label="Morning Mug"><p>Morning Mug</p><button aria-label="Close">x</button>
          <div class="glazes"><button class="glaze" aria-pressed="false" onclick="this.setAttribute('aria-pressed','true');add.disabled=false">Ash</button>
          <button class="glaze" aria-pressed="false">Iron</button></div><button id="add" disabled onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-view-and-add-label",
        "storefront",
        _task("storefront-view-and-add-label", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{width:240px}.picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <article class="card"><div class="picture">&#9749;</div><div>Morning Mug</div><span>$38</span>
          <button aria-label="View Morning Mug and add to cart" onclick="modal.className='open'">+ Add to Cart</button></article>
        <div id="modal"><div role="dialog" aria-label="Morning Mug"><p>Morning Mug</p><button aria-label="Close">x</button>
          <div class="glazes"><button class="glaze" aria-pressed="false" onclick="this.setAttribute('aria-pressed','true');add.disabled=false">Ash</button>
          <button class="glaze" aria-pressed="false">Iron</button></div><button id="add" disabled onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-add-button-changes-page",
        "storefront",
        _task("storefront-add-button-changes-page", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{width:240px}.picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <main id="shop"><article class="card"><p>Morning Mug</p><span>$38</span><button onclick="show()">Add to Cart</button></article>
        <article class="card"><p>Ramen Bowl</p><span>$52</span><button onclick="show()">Add to Cart</button></article></main>
        <script>function show() { document.getElementById('shop').innerHTML =
          '<h1>Morning Mug</h1><button onclick="add()">Add to Cart</button>'; }
          function add() { document.querySelector('[role=status]').textContent = 'Added to your cart!'; }</script>
        <p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-opened-add-does-nothing",
        "storefront",
        _task("storefront-opened-add-does-nothing", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{width:240px}.picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <article class="card"><div class="picture">&#9749;</div><div>Morning Mug</div><span>$38</span>
          <button onclick="modal.className='open'">+ Choose Glaze &amp; Add to Cart</button></article>
        <article class="card"><div class="picture">&#9749;</div><div>Ramen Bowl</div><span>$38</span>
          <button onclick="modal.className='open'">+ Choose Glaze &amp; Add to Cart</button></article>
        <div id="modal"><div role="dialog" aria-label="Morning Mug"><p>Morning Mug</p><button aria-label="Close">x</button>
          <div class="glazes"><button class="glaze" aria-pressed="false" onclick="this.setAttribute('aria-pressed','true');add.disabled=false">Ash</button>
          <button class="glaze" aria-pressed="false">Iron</button></div><button id="add" disabled>Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        False,
    ),
    BenchmarkCase(
        "storefront-opened-add-stays-disabled",
        "storefront",
        _task("storefront-opened-add-stays-disabled", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{width:240px}.picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <article class="card"><div class="picture">&#9749;</div><div>Morning Mug</div><span>$38</span>
          <button onclick="modal.className='open'">+ Choose Glaze &amp; Add to Cart</button></article>
        <article class="card"><div class="picture">&#9749;</div><div>Ramen Bowl</div><span>$38</span>
          <button onclick="modal.className='open'">+ Choose Glaze &amp; Add to Cart</button></article>
        <div id="modal"><div role="dialog" aria-label="Morning Mug"><p>Morning Mug</p><button aria-label="Close">x</button>
          <button disabled>Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        False,
    ),
    BenchmarkCase(
        "storefront-opened-add-throws",
        "storefront",
        _task("storefront-opened-add-throws", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{width:240px}.picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <article class="card"><div class="picture">&#9749;</div><div>Morning Mug</div><span>$38</span>
          <button onclick="modal.className='open'">+ Choose Glaze &amp; Add to Cart</button></article>
        <article class="card"><div class="picture">&#9749;</div><div>Ramen Bowl</div><span>$38</span>
          <button onclick="modal.className='open'">+ Choose Glaze &amp; Add to Cart</button></article>
        <div id="modal"><div role="dialog" aria-label="Morning Mug"><p>Morning Mug</p><button aria-label="Close">x</button>
          <div class="glazes"><button class="glaze" aria-pressed="false" onclick="this.setAttribute('aria-pressed','true');add.disabled=false">Ash</button>
          <button class="glaze" aria-pressed="false">Iron</button></div><button id="add" disabled onclick="document.querySelector('[role=status]').textContent='Added to your cart!';null.name">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        False,
    ),
    BenchmarkCase(
        "storefront-add-only-redraws-list",
        "storefront",
        _task("storefront-add-only-redraws-list", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;opacity:0;pointer-events:none;background:#fff}
        #modal.open{opacity:1;pointer-events:all}.card{width:240px}.picture{height:120px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <main id="shop"></main>
        <script>let clicks = 0; function draw() { document.getElementById('shop').innerHTML =
          ['Morning Mug', 'Ramen Bowl'].map((name) => '<article class="card"><p>' + name +
          '</p><span>$38</span><button onclick="add()">Add to Cart</button></article>').join(''); }
          function add() { draw(); if (++clicks > 1) document.querySelector('[role=status]').textContent =
          'Added to your cart!'; } draw();</script>
        <p role="status"></p></body></html>""",
        False,
    ),
    BenchmarkCase(
        "storefront-scroll-inside-product",
        "storefront",
        _task("storefront-scroll-inside-product", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;display:none}#modal.open{display:flex;align-items:center;justify-content:center}
        #panel{width:500px;max-height:80vh;overflow-y:auto;background:#fff}.hero{height:900px}.card{width:240px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <article class="card" role="button" tabindex="0" onclick="modal.className='open'" onkeydown="if(event.key==='Enter')modal.className='open'"><h3>Morning Mug</h3><span>$38</span></article>
        <div id="modal"><div id="panel" role="dialog" aria-label="Morning Mug"><div class="hero">&#9749;</div>
          <button onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-scroll-inside-keyboard",
        "storefront",
        _task("storefront-scroll-inside-keyboard", "cart-addition", interaction="keyboard"),
        """<html><head><style>#modal{position:fixed;inset:0;display:none}#modal.open{display:flex;align-items:center;justify-content:center}
        #panel{width:500px;max-height:80vh;overflow-y:auto;background:#fff}.hero{height:900px}.card{width:240px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <article class="card" role="button" tabindex="0" onclick="modal.className='open'" onkeydown="if(event.key==='Enter')modal.className='open'"><h3>Morning Mug</h3><span>$38</span></article>
        <div id="modal"><div id="panel" role="dialog" aria-label="Morning Mug"><div class="hero">&#9749;</div>
          <button onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        True,
    ),
    BenchmarkCase(
        "storefront-scrolled-add-does-nothing",
        "storefront",
        _task("storefront-scrolled-add-does-nothing", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;display:none}#modal.open{display:flex;align-items:center;justify-content:center}
        #panel{width:500px;max-height:80vh;overflow-y:auto;background:#fff}.hero{height:900px}.card{width:240px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <article class="card" role="button" tabindex="0" onclick="modal.className='open'" onkeydown="if(event.key==='Enter')modal.className='open'"><h3>Morning Mug</h3><span>$38</span></article>
        <div id="modal"><div id="panel" role="dialog" aria-label="Morning Mug"><div class="hero">&#9749;</div>
          <button onclick="">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        False,
    ),
    BenchmarkCase(
        "storefront-add-cut-off-in-product",
        "storefront",
        _task("storefront-add-cut-off-in-product", "cart-addition"),
        """<html><head><style>#modal{position:fixed;inset:0;display:none}#modal.open{display:flex;align-items:center;justify-content:center}
        #panel{width:500px;max-height:80vh;overflow-y:hidden;background:#fff}.hero{height:900px}.card{width:240px}</style></head><body>
        <button aria-label="Open cart">Cart <b hidden>0</b></button>
        <article class="card" role="button" tabindex="0" onclick="modal.className='open'" onkeydown="if(event.key==='Enter')modal.className='open'"><h3>Morning Mug</h3><span>$38</span></article>
        <div id="modal"><div id="panel" role="dialog" aria-label="Morning Mug"><div class="hero">&#9749;</div>
          <button onclick="document.querySelector('[role=status]').textContent='Added to your cart!'">Add to Cart</button></div></div>
        <p role="status"></p></body></html>""",
        False,
    ),
)

_CASE_ID = re.compile(r"^[a-z0-9][a-z0-9-]{2,79}$")


def write_case_fixture(case: BenchmarkCase, path: Path, *, overwrite: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8") as fixture:
        fixture.write(json.dumps(case.to_fixture(), indent=2))
    return path


def case_review(reviewer: str, rationale: str, *, reviewed_at: float | None = None) -> CaseReview:
    """Validate the auditable metadata required for provenance-corpus admission."""
    normalized_reviewer = reviewer.strip()
    normalized_rationale = rationale.strip()
    if not 2 <= len(normalized_reviewer) <= 80:
        raise ValueError("reviewer must be 2-80 characters")
    if not 10 <= len(normalized_rationale) <= 2000:
        raise ValueError("review rationale must be 10-2000 characters")
    timestamp = time.time() if reviewed_at is None else reviewed_at
    if not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool) or timestamp <= 0:
        raise ValueError("reviewed_at must be a positive timestamp")
    return CaseReview(
        reviewer=normalized_reviewer,
        rationale=normalized_rationale,
        reviewed_at=float(timestamp),
    )


def load_case_fixture(path: Path) -> BenchmarkCase:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("fixture_version") != 1:
        raise ValueError(f"unsupported evaluator fixture version in {path}")
    case_id = payload.get("id")
    if not isinstance(case_id, str) or not _CASE_ID.fullmatch(case_id):
        raise ValueError(f"invalid evaluator case id in {path}")
    expected_pass = payload.get("expected_pass")
    if not isinstance(expected_pass, bool):
        raise ValueError(f"expected_pass must be boolean in {path}")
    html = payload.get("html")
    if not isinstance(html, str):
        raise ValueError(f"html must be a string in {path}")
    validation = artifact_policy.validate_html(html)
    if not validation.passed:
        raise ValueError(f"captured evaluator artifact violates policy in {path}")
    task_payload = payload.get("task")
    if not isinstance(task_payload, dict):
        raise ValueError(f"task must be an object in {path}")
    if isinstance(task_payload.get("viewport"), list):
        task_payload = {**task_payload, "viewport": tuple(task_payload["viewport"])}
    try:
        task = browser_evaluator.BrowserTask(**task_payload)
        browser_evaluator.frozen_suite((task,))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid evaluator task in {path}: {exc}") from exc
    provenance = payload.get("provenance") or {}
    if not isinstance(provenance, dict):
        raise ValueError(f"provenance must be an object in {path}")
    domain = payload.get("domain")
    if not isinstance(domain, str) or not domain.strip():
        raise ValueError(f"domain must be a non-empty string in {path}")
    review_payload = payload.get("review")
    review = None
    if review_payload is not None:
        if not isinstance(review_payload, dict):
            raise ValueError(f"review must be an object in {path}")
        if "reviewed_at" not in review_payload:
            raise ValueError(f"reviewed_at is required in {path}")
        try:
            review = case_review(
                review_payload.get("reviewer", ""),
                review_payload.get("rationale", ""),
                reviewed_at=review_payload.get("reviewed_at"),
            )
        except (AttributeError, ValueError) as exc:
            raise ValueError(f"invalid review metadata in {path}: {exc}") from exc
    return BenchmarkCase(
        id=case_id,
        domain=domain,
        task=task,
        html=html,
        expected_pass=expected_pass,
        provenance=provenance,
        review=review,
    )


def load_case_directory(path: Path) -> tuple[BenchmarkCase, ...]:
    cases = tuple(load_case_fixture(item) for item in sorted(path.glob("*.json")))
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("captured evaluator case ids must be unique")
    return cases


def audit_provenance_corpus(cases: Iterable[BenchmarkCase]) -> CorpusReadinessReport:
    """Fail-closed readiness gate for trying a new evaluator actor.

    Only operator-reviewed, immutable Design-GAN run artifacts qualify. The
    initial policy requires label balance and source-run diversity in every v2
    domain. Passing this gate permits an actor comparison; it does not establish
    production prevalence or authorize changing the optimization evaluator.
    """
    qualifying: list[BenchmarkCase] = []
    excluded: list[dict[str, Any]] = []
    seen_provenance: set[tuple[int, int, str]] = set()
    seen_artifact_tasks: set[tuple[str, str]] = set()
    artifact_hash = re.compile(r"^[0-9a-f]{64}$")

    for case in cases:
        reasons: list[str] = []
        provenance = case.provenance
        if provenance.get("source") != "design-gan-run":
            reasons.append("source is not design-gan-run")
        if case.review is None:
            reasons.append("auditable operator review is missing")
        if case.domain not in ADMISSION_DOMAINS:
            reasons.append("domain is outside admission policy v1")
        run_id = provenance.get("run_id")
        iteration = provenance.get("iteration")
        task_id = provenance.get("task_id")
        sha256 = provenance.get("artifact_sha256")
        if not isinstance(run_id, int) or isinstance(run_id, bool) or run_id < 1:
            reasons.append("valid source run_id is missing")
        if not isinstance(iteration, int) or isinstance(iteration, bool) or iteration < 1:
            reasons.append("valid source iteration is missing")
        if not isinstance(task_id, str) or task_id != case.task.id:
            reasons.append("source task_id does not match the frozen task")
        if not isinstance(sha256, str) or not artifact_hash.fullmatch(sha256):
            reasons.append("valid artifact_sha256 is missing")
        elif sha256 != incumbent_ledger.artifact_hash(case.html):
            reasons.append("artifact_sha256 does not match fixture HTML")

        if not reasons:
            provenance_key = (run_id, iteration, task_id)
            artifact_task_key = (sha256, task_id)
            if provenance_key in seen_provenance:
                reasons.append("duplicate run/iteration/task provenance")
            if artifact_task_key in seen_artifact_tasks:
                reasons.append("duplicate artifact/task evidence")
        if reasons:
            excluded.append({"id": case.id, "reasons": reasons})
            continue
        seen_provenance.add(provenance_key)
        seen_artifact_tasks.add(artifact_task_key)
        qualifying.append(case)

    by_domain_counter = Counter(case.domain for case in qualifying)
    by_label_counter = Counter("pass" if case.expected_pass else "fail" for case in qualifying)
    domain_label_counter = {
        domain: Counter(
            "pass" if case.expected_pass else "fail" for case in qualifying if case.domain == domain
        )
        for domain in ADMISSION_DOMAINS
    }
    runs_by_domain = {
        domain: {int(case.provenance["run_id"]) for case in qualifying if case.domain == domain}
        for domain in ADMISSION_DOMAINS
    }
    cases_by_run_counter = Counter(str(case.provenance["run_id"]) for case in qualifying)

    blockers: list[str] = []
    if len(qualifying) < ADMISSION_MIN_CASES:
        blockers.append(
            f"need at least {ADMISSION_MIN_CASES} qualifying cases; found {len(qualifying)}"
        )
    for domain in ADMISSION_DOMAINS:
        domain_count = by_domain_counter[domain]
        if domain_count < ADMISSION_MIN_CASES_PER_DOMAIN:
            blockers.append(
                f"{domain}: need {ADMISSION_MIN_CASES_PER_DOMAIN} cases; found {domain_count}"
            )
        for label in ("pass", "fail"):
            label_count = domain_label_counter[domain][label]
            if label_count < ADMISSION_MIN_LABELS_PER_DOMAIN:
                blockers.append(
                    f"{domain}: need {ADMISSION_MIN_LABELS_PER_DOMAIN} expected-{label} "
                    f"cases; found {label_count}"
                )
        run_count = len(runs_by_domain[domain])
        if run_count < ADMISSION_MIN_RUNS_PER_DOMAIN:
            blockers.append(
                f"{domain}: need {ADMISSION_MIN_RUNS_PER_DOMAIN} distinct source runs; "
                f"found {run_count}"
            )
    for run_id, count in sorted(cases_by_run_counter.items(), key=lambda item: int(item[0])):
        if count > ADMISSION_MAX_CASES_PER_RUN:
            blockers.append(
                f"run {run_id}: at most {ADMISSION_MAX_CASES_PER_RUN} cases may qualify; "
                f"found {count}"
            )

    requirements = {
        "domains": list(ADMISSION_DOMAINS),
        "minimum_cases": ADMISSION_MIN_CASES,
        "minimum_cases_per_domain": ADMISSION_MIN_CASES_PER_DOMAIN,
        "minimum_labels_per_domain": ADMISSION_MIN_LABELS_PER_DOMAIN,
        "minimum_distinct_runs_per_domain": ADMISSION_MIN_RUNS_PER_DOMAIN,
        "maximum_cases_per_run": ADMISSION_MAX_CASES_PER_RUN,
        "review_required": True,
        "provenance_source": "design-gan-run",
    }
    return CorpusReadinessReport(
        policy_version=ADMISSION_POLICY_VERSION,
        ready=not blockers,
        requirements=requirements,
        qualifying_cases=len(qualifying),
        excluded_cases=tuple(excluded),
        by_domain=dict(sorted(by_domain_counter.items())),
        by_label=dict(sorted(by_label_counter.items())),
        by_domain_label={
            domain: dict(sorted(domain_label_counter[domain].items()))
            for domain in ADMISSION_DOMAINS
        },
        distinct_runs_by_domain={
            domain: len(runs_by_domain[domain]) for domain in ADMISSION_DOMAINS
        },
        cases_by_run=dict(sorted(cases_by_run_counter.items(), key=lambda item: int(item[0]))),
        blockers=tuple(blockers),
    )


def _suggested_case_id(run_id: int, iteration: int, task_id: str) -> str:
    task_slug = re.sub(r"[^a-z0-9]+", "-", task_id.lower()).strip("-") or "task"
    prefix = f"run-{run_id}-iter-{iteration}-"
    return (prefix + task_slug)[:80].rstrip("-")


def review_candidates(
    store: storage.Storage,
    *,
    captured_cases: Iterable[BenchmarkCase] = (),
    failed_only: bool = True,
    limit: int | None = 100,
) -> tuple[ReviewCandidate, ...]:
    """Find concrete task outcomes suitable for operator validity review.

    Results are newest-first and grouped by iteration/task. Repeated trials are
    intentionally kept together: the operator labels whether the frozen task
    *should* pass on the artifact, while ``observed_pass`` reports whether every
    recorded evaluator attempt passed without a runtime error.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    captured: dict[tuple[int, int, str], list[BenchmarkCase]] = {}
    for case in captured_cases:
        provenance = case.provenance
        if provenance.get("source") != "design-gan-run":
            continue
        key = (
            provenance.get("run_id"),
            provenance.get("iteration"),
            provenance.get("task_id"),
        )
        if isinstance(key[0], int) and isinstance(key[1], int) and isinstance(key[2], str):
            captured.setdefault(key, []).append(case)

    candidates: list[ReviewCandidate] = []
    for run in store.list_runs():
        if (run.get("kind") or "design") != "design":
            continue
        plan = run.get("evaluation_plan") or {}
        frozen_tasks = plan.get("tasks") or run.get("evaluation_suite") or []
        frozen_task_ids = {task.get("id") for task in frozen_tasks if isinstance(task, dict)}
        if not frozen_task_ids:
            continue
        domain = run.get("domain") or plan.get("domain") or "custom"
        for record in reversed(store.iterations_for_run(run["id"])):
            if not artifact_policy.validate_html(record["html"]).passed:
                continue
            grouped: dict[str, list[dict[str, Any]]] = {}
            for result in record.get("task_results") or []:
                task_id = result.get("task_id")
                if isinstance(task_id, str) and task_id in frozen_task_ids:
                    grouped.setdefault(task_id, []).append(result)
            for task_id, attempts in grouped.items():
                errors = tuple(
                    dict.fromkeys(
                        str(error)
                        for attempt in attempts
                        for error in (attempt.get("errors") or [])
                        if error
                    )
                )
                passed_trials = sum(bool(attempt.get("passed")) for attempt in attempts)
                observed_pass = passed_trials == len(attempts) and not errors
                if failed_only and observed_pass:
                    continue
                key = (run["id"], record["iter"], task_id)
                captured_for_key = captured.get(key, ())
                candidates.append(
                    ReviewCandidate(
                        run_id=run["id"],
                        iteration=record["iter"],
                        task_id=task_id,
                        task_name=str(attempts[0].get("name") or task_id),
                        task_instruction=str(attempts[0].get("instruction") or ""),
                        domain=str(domain),
                        observed_pass=observed_pass,
                        passed_trials=passed_trials,
                        total_trials=len(attempts),
                        errors=errors,
                        artifact_sha256=incumbent_ledger.artifact_hash(record["html"]),
                        suggested_case_id=_suggested_case_id(run["id"], record["iter"], task_id),
                        captured_case_ids=tuple(sorted(case.id for case in captured_for_key)),
                        audited_case_ids=tuple(
                            sorted(case.id for case in captured_for_key if case.review is not None)
                        ),
                    )
                )
                if limit is not None and len(candidates) >= limit:
                    return tuple(candidates)
    return tuple(candidates)


def balanced_review_candidates(
    store: storage.Storage,
    *,
    captured_cases: Iterable[BenchmarkCase] = (),
    limit: int = 100,
    max_candidates_per_run: int = REVIEW_MAX_CANDIDATES_PER_RUN,
) -> tuple[ReviewCandidate, ...]:
    """Select an outcome-stratified, bounded queue for independent review.

    The selector scans all eligible design-run outcomes, removes evidence that
    already has an audited label, deduplicates identical artifact/task pairs,
    and round-robins across domain and evaluator-observed outcome. Observations
    are used only for server-side sampling; the blinded viewer/API decide which
    fields a reviewer can see.
    """
    if limit < 1:
        raise ValueError("limit must be positive")
    if max_candidates_per_run < 1:
        raise ValueError("max_candidates_per_run must be positive")

    available = tuple(
        candidate
        for candidate in review_candidates(
            store,
            captured_cases=captured_cases,
            failed_only=False,
            limit=None,
        )
        if not candidate.audited_case_ids
    )
    domains = [domain for domain in ADMISSION_DOMAINS if any(c.domain == domain for c in available)]
    domains.extend(sorted({candidate.domain for candidate in available} - set(domains)))
    bucket_order = [(domain, observed) for observed in (False, True) for domain in domains]
    buckets = {
        key: deque(
            candidate
            for candidate in available
            if (candidate.domain, candidate.observed_pass) == key
        )
        for key in bucket_order
    }

    selected: list[ReviewCandidate] = []
    cases_per_run: Counter[int] = Counter()
    seen_artifact_tasks: set[tuple[str, str]] = set()
    while len(selected) < limit:
        progressed = False
        for key in bucket_order:
            bucket = buckets[key]
            while bucket:
                candidate = bucket.popleft()
                evidence_key = (candidate.artifact_sha256, candidate.task_id)
                if evidence_key in seen_artifact_tasks:
                    continue
                if cases_per_run[candidate.run_id] >= max_candidates_per_run:
                    continue
                selected.append(candidate)
                seen_artifact_tasks.add(evidence_key)
                cases_per_run[candidate.run_id] += 1
                progressed = True
                break
            if len(selected) >= limit:
                break
        if not progressed:
            break
    return tuple(selected)


def capture_run_case(
    store: storage.Storage,
    *,
    run_id: int,
    iteration: int,
    task_id: str,
    case_id: str,
    expected_pass: bool,
    reviewer: str,
    rationale: str,
) -> BenchmarkCase:
    """Capture an operator-labeled evaluator case from immutable run history."""
    if not _CASE_ID.fullmatch(case_id):
        raise ValueError("case_id must be 3-80 lowercase letters, numbers, or hyphens")
    run = store.get_run(run_id)
    if run is None or (run.get("kind") or "design") != "design":
        raise ValueError(f"design run {run_id} not found")
    record = next(
        (item for item in store.iterations_for_run(run_id) if item["iter"] == iteration),
        None,
    )
    if record is None:
        raise ValueError(f"iteration {iteration} not found in run {run_id}")
    plan = run.get("evaluation_plan") or {}
    tasks = plan.get("tasks") or run.get("evaluation_suite") or []
    task_payload = next((task for task in tasks if task.get("id") == task_id), None)
    if task_payload is None:
        raise ValueError(f"task {task_id!r} not found in run {run_id}'s frozen suite")
    if isinstance(task_payload.get("viewport"), list):
        task_payload = {**task_payload, "viewport": tuple(task_payload["viewport"])}
    task = browser_evaluator.BrowserTask(**task_payload)
    html = record["html"]
    validation = artifact_policy.validate_html(html)
    if not validation.passed:
        raise ValueError("stored iteration violates the evaluator artifact policy")
    return BenchmarkCase(
        id=case_id,
        domain=run.get("domain") or plan.get("domain") or "custom",
        task=task,
        html=html,
        expected_pass=expected_pass,
        provenance={
            "source": "design-gan-run",
            "run_id": run_id,
            "iteration": iteration,
            "task_id": task_id,
            "artifact_sha256": incumbent_ledger.artifact_hash(html),
            "captured_at": time.time(),
        },
        review=case_review(reviewer, rationale),
    )


async def run_benchmark(
    cases: Iterable[BenchmarkCase] = BENCHMARK_CASES,
    *,
    actor: str = browser_evaluator.ACTOR,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    evaluator: Evaluator = browser_evaluator.evaluate,
) -> BenchmarkReport:
    case_items = tuple(cases)
    # Validate the configured interval even when the corpus is empty.
    proportion_interval(0, 0, confidence_level)
    results: list[BenchmarkCaseResult] = []
    for case in case_items:
        evaluation = await evaluator(case.html, tasks=(case.task,), trials_per_task=1)
        actual_pass = (
            evaluation.total == 1 and evaluation.passed == 1 and not evaluation.correctness_errors
        )
        results.append(
            BenchmarkCaseResult(
                id=case.id,
                domain=case.domain,
                expected_pass=case.expected_pass,
                actual_pass=actual_pass,
                correct=actual_pass == case.expected_pass,
                score=evaluation.score,
                errors=tuple(evaluation.correctness_errors),
            )
        )
    return BenchmarkReport(
        corpus_version=CORPUS_VERSION,
        actor=actor,
        results=tuple(results),
        composition=corpus_composition(case_items),
        confidence_level=confidence_level,
    )
