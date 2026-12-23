"""Concrete browser-task evaluation for design runs.

The supported domains remain deliberately small: primary-action activation for
landing pages, successful form completion for lead-generation pages, and
add-to-cart confirmation for storefronts, opening a product and choosing its
options first when the page needs that. The same immutable suite is replayed from a clean
browser page for every candidate in a run.

Task completion is the design loop's primary metric. Runtime errors observed
while performing the task are reported separately so the scorer can use them
as a correctness promotion guardrail rather than blending them into the task
score.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import shopper

# Bump whenever the actor's pass/fail behavior changes. Runs freeze this value,
# and the incumbent ledger never compares evidence across versions.
EVALUATOR_VERSION = 10
ACTOR = f"semantic-v{EVALUATOR_VERSION}"


@dataclass(frozen=True)
class BrowserTask:
    """A frozen behavioral scenario supported by the current evaluator."""

    id: str
    name: str
    instruction: str
    behavior: str | None = None
    split: str = "development"
    viewport: tuple[int, int] | None = None
    interaction: str = "pointer"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Keep the default deliberately concrete. Product-domain profiles select among
# this evaluator's small set of supported semantic behaviors.
DEFAULT_DESIGN_TASKS: tuple[BrowserTask, ...] = (
    BrowserTask(
        id="primary-action",
        name="Primary action works",
        instruction=(
            "Find the page's primary call to action, activate it, and observe a "
            "meaningful response such as navigation, scrolling, a dialog, a new "
            "window, or changed visible content."
        ),
    ),
)


@dataclass
class TaskResult:
    task_id: str
    name: str
    instruction: str
    passed: bool
    target: str | None
    trial: int = 1
    split: str = "development"
    interaction: str = "pointer"
    viewport: tuple[int, int] | None = None
    observed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvaluationResult:
    score: float
    tasks: list[TaskResult]
    correctness_errors: list[str] = field(default_factory=list)

    @property
    def passed(self) -> int:
        return sum(1 for task in self.tasks if task.passed)

    @property
    def total(self) -> int:
        return len(self.tasks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_metric": "task_completion_rate",
            "score": self.score,
            "passed": self.passed,
            "total": self.total,
            "tasks": [task.to_dict() for task in self.tasks],
            "correctness_errors": list(self.correctness_errors),
        }

    def feedback(self) -> str:
        lines = [f"Behavioral task completion: {self.passed}/{self.total} ({self.score:.0f}/100)."]
        task_ids = list(dict.fromkeys(task.task_id for task in self.tasks))
        for task_id in task_ids:
            attempts = [task for task in self.tasks if task.task_id == task_id]
            passed = sum(task.passed for task in attempts)
            status = "PASS" if passed == len(attempts) else "FAIL"
            detail = ""
            if passed < len(attempts):
                failed = next(task for task in attempts if not task.passed)
                detail = f"; first failure: {_failure_detail(failed)}"
            lines.append(
                f"- {status} {attempts[0].name}: {passed}/{len(attempts)} trials passed{detail}"
            )
        return "\n".join(lines)


def _failure_detail(task: TaskResult) -> str:
    """Why a trial failed, leading with script errors.

    A page can look right and still throw, so a visible response must never
    stand in for the error that failed the trial.
    """
    observed = "; ".join(task.observed)
    errors = "; ".join(dict.fromkeys(error[:300] for error in task.errors))
    if not errors:
        return observed or "no response observed"
    where = f" after activating {task.target!r}" if task.target else ""
    seen = f" (the page did respond: {observed})" if observed else ""
    return f"error{where}: {errors}{seen}"


_CTA_WORDS = re.compile(
    r"\b(book|reserve|get started|start|sign up|signup|join|buy|shop|contact|"
    r"request|try|subscribe|register|apply|schedule|learn more|explore)\b",
    re.IGNORECASE,
)
_CART_ACTION_WORDS = re.compile(
    r"\b(add (?:[^.!?]{1,80} )?to (?:(?:my|your|the) )?(?:cart|bag)|buy (?:it )?now)\b",
    re.IGNORECASE,
)
# "Click to view and add to cart" opens a product; it does not add one.
_OPENS_BEFORE_ADDING = re.compile(r"\b(view|open|see)\b.*\badd\b", re.IGNORECASE | re.DOTALL)
_CART_WORDS = re.compile(r"\b(cart|bag|checkout)\b", re.IGNORECASE)
_OPEN_PRODUCT_WORDS = re.compile(
    r"\b(quick view|view (?:details|product|item|options)|see (?:details|options)|"
    r"(?:choose|select) (?:options|a \w+)|details)\b",
    re.IGNORECASE,
)
_BROWSE_WORDS = re.compile(r"\b(shop|browse|explore|view|see|discover)\b", re.IGNORECASE)
# Controls that sit on a product card without opening the product.
_NOT_OPEN_PRODUCT_WORDS = re.compile(
    r"\b(wish ?list|favou?rites?|save|like|compare|share|close|remove|filter|sort|"
    r"cart|bag|checkout)\b",
    re.IGNORECASE,
)
_CART_EVIDENCE = re.compile(
    r"\b(added to (?:(?:my|your|the) )?(?:cart|bag)|in your (?:cart|bag)|(?:cart|bag)\s*[:(]?\s*[1-9])",
    re.IGNORECASE,
)
_FORM_SUCCESS_EVIDENCE = re.compile(
    r"\b(thank(?:s| you)|success(?:ful|fully)?|submitted|received|sent|"
    r"confirmation|we(?:'|’)ll be in touch)\b",
    re.IGNORECASE,
)
_PRIMARY_ACTION_MIN_SCORE = 40
# A shopper gives up eventually, and each try reloads the page.
_MAX_PRODUCT_TRIES = 6
# Scores at or above this come from a control tied to a priced product.
_ON_PRODUCT_SCORE = 30

# What a sighted user could perceive. `innerText` is not enough: it includes text
# hidden with `opacity: 0`, a collapsed container, or an off-screen transform, so
# a pre-rendered dialog that fades in looks like "nothing changed".
_PERCEIVABLE_JS = """
  const MIN_OPACITY = 0.05;
  const intersect = (a, b) => ({
    left: Math.max(a.left, b.left), top: Math.max(a.top, b.top),
    right: Math.min(a.right, b.right), bottom: Math.min(a.bottom, b.bottom),
  });
  const hasArea = (r) => r.right > r.left && r.bottom > r.top;
  // A person can scroll a panel, so whatever its scroll range covers counts as
  // being in the panel. Returns the box along one axis after that scrolling.
  const scrolledInto = (start, end, clipStart, clipEnd, offset, range) => {
    if (end > clipStart && start < clipEnd) {
      return [Math.max(start, clipStart), Math.min(end, clipEnd)];
    }
    const origin = clipStart - offset;
    const within = end > origin && start < origin + range;
    return within ? [clipStart, Math.min(clipEnd, clipStart + end - start)] : [0, 0];
  };
  const perceivable = (el, rect) => {
    if (!el || getComputedStyle(el).visibility !== 'visible') return false;
    let box = {left: rect.left, top: rect.top, right: rect.right, bottom: rect.bottom};
    if (!hasArea(box)) return false;
    let opacity = 1;
    let fixed = false;       // a fixed box escapes ancestor clipping
    let absolute = false;    // an absolute box escapes unpositioned clipping
    for (let node = el; node; node = node.parentElement) {
      const style = getComputedStyle(node);
      if (style.display === 'none') return false;
      opacity *= Number(style.opacity);
      if (opacity <= MIN_OPACITY) return false;
      // Root overflow applies to the viewport (scroll locks), not to content.
      const root = node === document.body || node === document.documentElement;
      const escapes = fixed || (absolute && style.position === 'static');
      if (!root && !escapes) {
        const clip = node.getBoundingClientRect();
        const clips = (value) => value === 'hidden' || value === 'clip';
        const scrolls = (value) => value === 'auto' || value === 'scroll';
        if (node !== el && scrolls(style.overflowX)) {
          const [left, right] = scrolledInto(
            box.left, box.right, clip.left, clip.right, node.scrollLeft, node.scrollWidth);
          box = {...box, left, right};
        }
        if (node !== el && scrolls(style.overflowY)) {
          const [top, bottom] = scrolledInto(
            box.top, box.bottom, clip.top, clip.bottom, node.scrollTop, node.scrollHeight);
          box = {...box, top, bottom};
        }
        if (clips(style.overflowX)) {
          box = intersect(box, {...clip.toJSON(), top: box.top, bottom: box.bottom});
        }
        if (clips(style.overflowY)) {
          box = intersect(box, {...clip.toJSON(), left: box.left, right: box.right});
        }
        if (!hasArea(box)) return false;
        absolute = style.position === 'absolute' ||
                   (absolute && style.position === 'static');
      }
      if (style.position === 'fixed') fixed = true;
    }
    if (fixed) {
      return hasArea(intersect(box, {left: 0, top: 0, right: innerWidth, bottom: innerHeight}));
    }
    // Content below the fold is reachable by scrolling; content parked beyond
    // the document's scrollable edges is not.
    return box.right + scrollX > 0 && box.bottom + scrollY > 0 &&
           box.left + scrollX < Math.max(innerWidth, document.documentElement.scrollWidth);
  };
"""

_VISIBLE_STATE_JS = (
    "() => {"
    + _PERCEIVABLE_JS
    + """
  const block = (el) => {
    while (el.parentElement && getComputedStyle(el).display === 'inline') el = el.parentElement;
    return el;
  };
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const range = document.createRange();
  let text = '';
  let previous = null;
  while (walker.nextNode()) {
    const node = walker.currentNode;
    if (!node.data.trim()) { text += ' '; continue; }
    range.selectNodeContents(node);
    const parent = node.parentElement;
    if (![...range.getClientRects()].some((rect) => perceivable(parent, rect))) continue;
    const owner = block(parent);
    text += (owner === previous ? '' : ' ') + node.data;
    previous = owner;
  }
  const dialogs = [...document.querySelectorAll(
    'dialog, [role=dialog], [role=alertdialog], [aria-modal=true]'
  )].filter((el) => perceivable(el, el.getBoundingClientRect())).length;
  return {text: text.split(/\\s+/).join(' ').trim(), dialogs, scrollY: window.scrollY};
}"""
)
_WORD = re.compile(r"[^\W_]+")
_ACTIONS = "button, a[href], input[type=submit], input[type=button], [role=button]"


def frozen_suite(tasks: Iterable[BrowserTask] | None = None) -> tuple[BrowserTask, ...]:
    """Return an immutable, validated suite for the lifetime of a run."""
    suite = tuple(DEFAULT_DESIGN_TASKS if tasks is None else tasks)
    if not suite:
        raise ValueError("design evaluation requires at least one browser task")
    ids = [task.id for task in suite]
    if len(ids) != len(set(ids)):
        raise ValueError("browser task ids must be unique")
    supported = {"primary-action", "form-completion", "cart-addition"}
    unsupported = [task.id for task in suite if (task.behavior or task.id) not in supported]
    if unsupported:
        raise ValueError(f"unsupported browser task(s): {', '.join(unsupported)}")
    invalid_splits = [task.id for task in suite if task.split not in {"development", "holdout"}]
    if invalid_splits:
        raise ValueError(f"invalid browser task split(s): {', '.join(invalid_splits)}")
    invalid_interactions = [
        task.id for task in suite if task.interaction not in {"pointer", "keyboard"}
    ]
    if invalid_interactions:
        raise ValueError(f"invalid browser task interaction(s): {', '.join(invalid_interactions)}")
    return suite


def _candidate_score(candidate: dict[str, Any]) -> int:
    """Rank visible actions without coupling the task to generated copy."""
    attrs = " ".join(
        str(candidate.get(key) or "") for key in ("className", "id", "ariaLabel", "dataPrimary")
    ).lower()
    text = str(candidate.get("text") or "").strip()
    tag = str(candidate.get("tag") or "").lower()

    score = 0
    if candidate.get("dataPrimary") is not None:
        score += 100
    if any(word in attrs for word in ("primary", "cta", "hero-action", "main-action")):
        score += 50
    if _CTA_WORDS.search(text):
        score += 40
    if tag == "button" or candidate.get("role") == "button":
        score += 15
    if candidate.get("href") not in (None, "", "#"):
        score += 5
    # Prefer prominent controls when semantic signals tie.
    score += min(20, int((candidate.get("width", 0) * candidate.get("height", 0)) / 1000))
    return score


def _cart_candidate_score(candidate: dict[str, Any]) -> int:
    score = _candidate_score(candidate)
    text = str(candidate.get("text") or "")
    attrs = " ".join(
        str(candidate.get(key) or "") for key in ("className", "id", "ariaLabel")
    ).lower()
    if _CART_ACTION_WORDS.search(text):
        score += 100
    if "cart" in attrs or "bag" in attrs:
        score += 60
    return score


def _opens_before_adding(label: str) -> bool:
    return bool(_CART_ACTION_WORDS.search(label) and _OPENS_BEFORE_ADDING.search(label))


def _is_cart_action(candidate: dict[str, Any]) -> bool:
    """Whether a control adds something, rather than, say, opening the cart."""
    label = f"{candidate.get('text') or ''} . {candidate.get('ariaLabel') or ''}"
    if _CART_ACTION_WORDS.search(label):
        return not _OPENS_BEFORE_ADDING.search(label)
    return candidate.get("dataPrimary") is not None and not _BROWSE_WORDS.search(label)


def _only_mentions_cart(candidate: dict[str, Any]) -> bool:
    label = f"{candidate.get('text') or ''} {candidate.get('ariaLabel') or ''}"
    return bool(_CART_WORDS.search(label)) and not _is_cart_action(candidate)


def _product_score(candidate: dict[str, Any]) -> int:
    """Order the controls that might open a product; zero means never try it.

    This only decides what is tried first. Whether a control opens a product is
    settled by trying it, so an unfamiliar label or layout costs a try, not a pass.
    """
    label = f"{candidate.get('text') or ''} {candidate.get('ariaLabel') or ''}"
    # A whole card may mention anything in its description, so only judge the
    # wording of small controls.
    whole = candidate["isCard"] or candidate.get("wrapsControls") or candidate.get("isBlock")
    if not whole and _NOT_OPEN_PRODUCT_WORDS.search(label) and not _opens_before_adding(label):
        return 0
    if candidate["isCard"]:
        return 60 if candidate["hasTitle"] else 50
    if candidate["inCard"] and not whole and _OPEN_PRODUCT_WORDS.search(label):
        return 100
    if candidate.get("wrapsControls"):
        return 45
    if candidate["inCard"]:
        return 40 if candidate["hasTitle"] or candidate["isLink"] else _ON_PRODUCT_SCORE
    # A large clickable block with no price may still be a product.
    return 10 if candidate.get("isBlock") else 0


def _form_score(candidate: dict[str, Any]) -> int:
    """Prefer an explicitly marked or clearly primary lead form."""
    attrs = " ".join(
        str(candidate.get(key) or "") for key in ("className", "id", "ariaLabel", "dataPrimary")
    ).lower()
    submit_text = str(candidate.get("submitText") or "")
    score = min(30, int(candidate.get("fieldCount") or 0) * 5)
    if candidate.get("dataPrimary") is not None:
        score += 100
    if any(word in attrs for word in ("primary", "lead", "contact", "signup", "register")):
        score += 50
    if _CTA_WORDS.search(submit_text):
        score += 30
    if candidate.get("hasSearch"):
        score -= 100
    return score


def _evidence_counts(pattern: re.Pattern[str], value: str) -> Counter[str]:
    """Count normalized semantic evidence so pre-existing copy is not a response."""
    return Counter(match.group(0).lower() for match in pattern.finditer(value))


def _new_evidence(pattern: re.Pattern[str], before: str, after: str) -> bool:
    return bool(_evidence_counts(pattern, after) - _evidence_counts(pattern, before))


def _new_words(before: str, after: str) -> bool:
    """Whether readable words appeared; punctuation and pure removals do not count."""
    return bool(Counter(_WORD.findall(after)) - Counter(_WORD.findall(before)))


async def _visible_state(page: Any) -> dict[str, Any]:
    return await page.evaluate(_VISIBLE_STATE_JS)


async def _visible_actions(page: Any) -> tuple[Any, list[dict[str, Any]]]:
    """Every perceivable control on the page, with what is needed to rank it."""
    actions = page.locator(_ACTIONS)
    candidates: list[dict[str, Any]] = await actions.evaluate_all(
        "els => {"
        + _PERCEIVABLE_JS
        + """return els.map((el, index) => {
          const r = el.getBoundingClientRect();
          return {
            index,
            tag: el.tagName.toLowerCase(),
            text: (el.innerText || el.value || el.getAttribute('aria-label') || '').trim(),
            href: el.getAttribute('href'),
            role: el.getAttribute('role'),
            className: typeof el.className === 'string' ? el.className : '',
            id: el.id || '',
            ariaLabel: el.getAttribute('aria-label'),
            dataPrimary: el.getAttribute('data-primary-action'),
            disabled: Boolean(el.disabled) || el.getAttribute('aria-disabled') === 'true',
            visible: perceivable(el, r),
            width: r.width,
            height: r.height,
          };
        })}"""
    )
    return actions, [candidate for candidate in candidates if candidate["visible"]]


async def _product_controls(page: Any, task: BrowserTask) -> list[dict[str, Any]]:
    """Controls that might open a product, likeliest first, one of each kind.

    A shop repeats the same card many times, so trying one of each kind covers
    more ground than trying the same broken control on every product.
    Keyboard tasks only consider controls that take focus.
    """
    controls = page.locator("body *")
    candidates: list[dict[str, Any]] = await controls.evaluate_all(
        "(els, keyboard) => {"
        + _PERCEIVABLE_JS
        + """
        const PRICE = /[$\u20ac\u00a3\u00a5]\\s?\\d|\\d\\s?(?:\u20ac|USD|EUR|GBP)/;
        const TITLE = 'h1, h2, h3, h4, h5, h6, img, svg, [role=img], [role=heading]';
        const NATIVE = 'a[href], button, [role=button], [role=link], summary';
        const text = (el) => (el.innerText || '').trim();
        // One product may show a sale price; a whole list of products shows many.
        const isCard = (el) => {
          const prices = text(el).split(PRICE).length - 1;
          if (prices < 1 || prices > 3) return false;
          if (el.querySelector(TITLE)) return true;
          // Smaller priced controls are filters ("Under $50") or a cart total.
          const box = el.getBoundingClientRect();
          return box.width >= 100 && box.height >= 100 && /[a-z]{3}/i.test(text(el));
        };
        const isBlock = (el) => {
          const box = el.getBoundingClientRect();
          return box.width >= 100 && box.height >= 100 && /[a-z]{3}/i.test(text(el)) &&
                 !el.closest('nav, header, footer, dialog, [role=dialog], form');
        };
        const pointer = (el) => getComputedStyle(el).cursor === 'pointer';
        const found = [];
        els.forEach((el, index) => {
          const native = el.matches(NATIVE);
          const focusable = el.tabIndex >= 0;
          // Script-only click targets give themselves away by cursor or focus.
          const clickable = native || focusable ||
                            (pointer(el) && !(el.parentElement && pointer(el.parentElement)));
          if (!clickable || (keyboard && !focusable)) return;
          if (el.disabled || el.getAttribute('aria-disabled') === 'true') return;
          if (!perceivable(el, el.getBoundingClientRect())) return;
          const CARD = 'article, li, [role=listitem], [class*=card], [class*=product]';
          // A control or wrapper may itself be named "product-…"; keep climbing.
          let card = el.closest(CARD);
          while (card && !isCard(card)) card = card.parentElement?.closest(CARD);
          found.push({
            index,
            text: text(el),
            ariaLabel: el.getAttribute('aria-label'),
            isCard: isCard(el) && !el.querySelector(NATIVE + ', article, li, [role=listitem]'),
            wrapsControls: isCard(el) && !el.querySelector('article, li, [role=listitem]'),
            isBlock: isBlock(el),
            inCard: Boolean(card),
            kind: [el.tagName, el.getAttribute('role'),
                   String(el.getAttribute('class') || '').replace(/\\d+/g, '')].join(' '),
            hasTitle: Boolean(el.closest('h1, h2, h3, h4, h5, h6') || el.querySelector(TITLE)),
            isLink: el.matches('a[href], [role=link]'),
          });
        });
        return found;
        }""",
        task.interaction == "keyboard",
    )
    ranked = sorted(candidates, key=_product_score, reverse=True)
    kinds: dict[tuple[str, int], dict[str, Any]] = {}
    for candidate in ranked:
        score = _product_score(candidate)
        if score:
            kinds.setdefault((candidate["kind"], score), {**candidate, "score": score})
    return list(kinds.values())[:_MAX_PRODUCT_TRIES]


# A real address, so that pages can use browser storage and history as they would
# when served. Nothing leaves the browser: every request is answered here.
_PAGE_URL = "https://artifact.test/"


async def _serve(context: Any, html: str) -> None:
    async def answer(route: Any) -> None:
        request = route.request
        if request.url.split("#")[0].split("?")[0] == _PAGE_URL and request.method == "GET":
            await route.fulfill(content_type="text/html; charset=utf-8", body=html)
        elif request.is_navigation_request() and request.url.startswith(_PAGE_URL):
            await route.fulfill(status=204)  # no such page: stay where we are
        else:
            await route.abort()

    await context.route("**/*", answer)


async def _load(page: Any) -> None:
    await page.goto(_PAGE_URL, wait_until="domcontentloaded")
    await page.wait_for_timeout(300)


async def _reload(page: Any) -> None:
    """Start over as a new visitor would."""
    await page.evaluate("() => { try { localStorage.clear(); sessionStorage.clear(); } catch {} }")
    await page.goto("about:blank")
    await _load(page)


async def _open_product(
    page: Any, task: BrowserTask, console_errors: list[str]
) -> tuple[str | None, list[str]]:
    """Find a product to buy, as a shopper would: try things until one works.

    Shops often keep "Add to cart" in a product's own view. Generated shops name
    and build products in endless ways, so a control is judged by whether it
    reveals an add-to-cart control, not by how it looks. The page is reloaded
    between tries. Returns the control that worked, and every control tried.
    """
    tried: list[str] = []
    on_product = False
    for product in await _product_controls(page, task):
        if product["score"] < _ON_PRODUCT_SCORE and on_product:
            break
        on_product = on_product or product["score"] >= _ON_PRODUCT_SCORE
        if tried:
            await _reload(page)
        label = str(product.get("ariaLabel") or product.get("text") or "product")
        label = " ".join(label.split())[:60]
        seen = len(console_errors)
        try:
            await _activate(page, page.locator("body *").nth(product["index"]), task)
            _, visible = await _visible_actions(page)
        except Exception:  # noqa: BLE001 - a covered or vanished control is a failed try
            visible = []
        if any(map(_is_cart_action, visible)):
            return label, [*tried, label]
        # Leaving the page logs blocked requests. Script errors still count: a
        # product that throws when clicked is broken even if another control works.
        del console_errors[seen:]
        if product["score"] >= _ON_PRODUCT_SCORE:
            tried.append(label)
        else:
            tried.append("")
    if tried:
        await _reload(page)
    return None, [label for label in tried if label]


async def _choose_options(page: Any, add_button: Any, task: BrowserTask) -> list[str]:
    """Pick the first choice in every unanswered option group beside a cart control.

    A shopper picks a size or color before adding. Only the product around the
    control is considered: the search stops before an area that holds another
    product's cart control, so it never reaches page filters.
    """
    controls = page.locator("body *")
    handle = await add_button.element_handle()
    choices: list[dict[str, Any]] = await controls.evaluate_all(
        "(els, add) => {"
        + _PERCEIVABLE_JS
        + """
        const CHOICE = 'select, input[type=radio], [role=radio], [role=option], button';
        const NAMED = /size|colou?r|variant|option|swatch|glaze|finish|material|flavou?r|scent/i;
        const ADD = /\\badd\\b[^.!?]{0,80}\\b(cart|bag)\\b|\\bbuy (it )?now\\b/i;
        const name = (el) => (el.getAttribute('aria-label') || el.innerText || '').trim();
        const seen = (el) => perceivable(el, el.getBoundingClientRect());
        const off = (el) => el.disabled || el.getAttribute('aria-disabled') === 'true';
        const marks = (el) => [el.className, el.id, el.getAttribute('aria-label'),
                               el.getAttribute('data-option')].join(' ');
        const picked = (el) =>
          el.checked || ['aria-checked', 'aria-pressed', 'aria-selected'].some(
            (key) => el.getAttribute(key) === 'true') || /\\b(selected|active)\\b/.test(el.className);
        const groupsIn = (scope) => {
          const groups = new Map();
          for (const el of scope.querySelectorAll(CHOICE)) {
            if (el === add || ADD.test(name(el))) continue;
            if (el.matches('select')) {
              if (seen(el)) groups.set(el, [{el, target: el}]);
              continue;
            }
            const radio = el.matches('input[type=radio]');
            // Styled radios are often invisible; their label is what gets clicked.
            const target = radio && !seen(el) ? (el.labels && el.labels[0]) : el;
            if (!target || !seen(target)) continue;
            const group = el.closest('[role=radiogroup], [role=listbox], fieldset') ||
                          el.parentElement;
            if (el.matches('button:not([role=radio]):not([role=option])') &&
                !NAMED.test(marks(el) + ' ' + marks(group))) continue;
            const key = radio && el.name ? 'radio:' + el.name : group;
            groups.set(key, [...(groups.get(key) || []), {el, target}]);
          }
          return [...groups].filter(([key, items]) => key instanceof HTMLSelectElement ||
                                                      items.length > 1);
        };
        let groups = [];
        for (let scope = add.parentElement; scope; scope = scope.parentElement) {
          const others = [...scope.querySelectorAll('button, [role=button], input[type=submit]')]
            .some((el) => el !== add && seen(el) && ADD.test(name(el) || el.value || ''));
          if (others) break;
          groups = groupsIn(scope);
          if (groups.length || scope === document.body) break;
          if (scope.matches('dialog, [role=dialog], [aria-modal=true], form, article')) break;
        }
        const index = new Map(els.map((el, position) => [el, position]));
        const result = [];
        for (const [key, items] of groups) {
          if (key instanceof HTMLSelectElement) {
            if (key.value && !key.selectedOptions[0]?.disabled) continue;
            const option = [...key.options].find((item) => item.value && !item.disabled);
            if (option && !off(key)) {
              result.push({index: index.get(key), value: option.value, label: option.text.trim()});
            }
            continue;
          }
          if (items.some(({el}) => picked(el))) continue;
          const first = items.find(({el}) => !off(el));
          if (first) {
            result.push({index: index.get(first.target), focus: index.get(first.el), value: null,
                         label: name(first.el) || name(first.target) || 'an option'});
          }
        }
        return result;
        }""",
        handle,
    )
    chosen: list[str] = []
    # Resolve every control first: choosing one option may redraw the others.
    handles = []
    for choice in choices:
        keyboard = task.interaction == "keyboard" and choice["value"] is None
        index = choice["focus"] if keyboard else choice["index"]
        handles.append(await controls.nth(index).element_handle())
    for choice, control in zip(choices, handles, strict=True):
        if choice["value"] is not None:
            await control.select_option(choice["value"], timeout=3000)
        elif task.interaction == "keyboard":
            await control.focus()
            if not await control.evaluate("el => el === document.activeElement"):
                continue
            await page.keyboard.press("Space")
        else:
            await control.click(timeout=3000, no_wait_after=True)
        chosen.append(" ".join(choice["label"].split())[:40])
    if chosen:
        await page.wait_for_timeout(350)
    return chosen


def _best_cart_action(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """The likeliest cart control, skipping a sold-out product when another is for sale."""
    return max(candidates, key=lambda c: (not c.get("disabled"), _cart_candidate_score(c)))


async def _ready_to_add(
    page: Any, actions: Any, visible: list[dict[str, Any]], task: BrowserTask
) -> tuple[Any, dict[str, Any], list[str]]:
    """The likeliest cart control, after choosing options if it is disabled."""
    candidate = _best_cart_action(visible)
    chosen: list[str] = []
    if candidate.get("disabled"):
        # Shops often disable the control until a size or color is picked.
        control = await actions.nth(candidate["index"]).element_handle()
        chosen = await _choose_options(page, actions.nth(candidate["index"]), task)
        if chosen:
            actions, visible = await _visible_actions(page)
            # Stay with the same control: other products may still show theirs
            # behind this one. A redrawn control has to be found again.
            same = await control.evaluate(
                "(el, selector) => [...document.querySelectorAll(selector)].indexOf(el)", _ACTIONS
            )
            candidate = _best_cart_action(
                [item for item in visible if item["index"] == same]
                or [item for item in visible if _is_cart_action(item)]
                or [candidate]
            )
    return actions, candidate, chosen


async def _remember_cart_actions(page: Any) -> Any:
    """A handle to the cart controls on show now, to spot new ones later."""
    _, visible = await _visible_actions(page)
    return await page.evaluate_handle(
        """([selector, indexes]) => {
          const els = document.querySelectorAll(selector);
          return new Set(indexes.map((index) => els[index]));
        }""",
        [_ACTIONS, [item["index"] for item in visible if _is_cart_action(item)]],
    )


async def _revealed_cart_actions(
    page: Any, known: Any, opened_view: bool
) -> tuple[Any, list[dict[str, Any]]]:
    """Cart controls that appeared because of the last click.

    "Add to Cart" on a product card often opens the product so an option can be
    picked, and the real control is inside. A shop that merely redraws its list
    also shows new controls, so without a dialog or a new address there must be
    fewer of them than before.
    """
    actions, visible = await _visible_actions(page)
    before, old = await known.evaluate(
        """(known, selector) => [known.size, [...document.querySelectorAll(selector)]
          .flatMap((el, index) => known.has(el) ? [index] : [])]""",
        _ACTIONS,
    )
    new = [item for item in visible if _is_cart_action(item) and item["index"] not in old]
    return actions, new if opened_view or len(new) < before else []


async def _activate(page: Any, target: Any, task: BrowserTask) -> None:
    if task.interaction == "keyboard":
        await target.focus()
        await page.keyboard.press("Enter")
    else:
        await target.click(timeout=3000, no_wait_after=True)
    await page.wait_for_timeout(350)


async def _primary_action(page: Any, task: BrowserTask) -> TaskResult:
    page_errors: list[str] = []
    console_errors: list[str] = []
    dialogs: list[str] = []
    popups: list[str] = []

    page.on("pageerror", lambda exc: page_errors.append(str(exc)))
    page.on(
        "console",
        lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
    )

    def on_dialog(dialog: Any) -> None:
        dialogs.append(dialog.type)
        asyncio.create_task(dialog.dismiss())

    page.on("dialog", on_dialog)
    page.context.on("page", lambda popup: popups.append(popup.url))

    behavior = task.behavior or task.id
    actions, visible = await _visible_actions(page)
    opened: str | None = None
    tried: list[str] = []
    if behavior == "cart-addition" and any(map(_is_cart_action, visible)):
        visible = [candidate for candidate in visible if _is_cart_action(candidate)]
    elif behavior == "cart-addition":
        opened, tried = await _open_product(page, task, console_errors)
        actions, visible = await _visible_actions(page)
        if opened is not None:
            visible = [candidate for candidate in visible if _is_cart_action(candidate)]
        elif tried:
            visible = []
        else:
            # Last resort: a prominent control. Never an unrelated one, such as a
            # filter, and opening the cart is not a way to add to it.
            visible = [
                candidate
                for candidate in visible
                if not _only_mentions_cart(candidate)
                and _candidate_score(candidate) >= _PRIMARY_ACTION_MIN_SCORE
            ]
    if not visible:
        return TaskResult(
            task_id=task.id,
            name=task.name,
            instruction=task.instruction,
            passed=False,
            target=" / ".join(tried)[:160] or None,
            observed=[
                "no visible interactive control was available"
                if behavior != "cart-addition"
                else (
                    "no visible add-to-cart control was available, and no product could be "
                    f"opened by {task.interaction}"
                )
                if not tried
                else (
                    f"tried {len(tried)} product control{'s' if len(tried) > 1 else ''} by "
                    f"{task.interaction}, and none led to an add-to-cart control"
                )
            ],
            errors=[*page_errors, *console_errors],
        )

    chosen: list[str] = []
    if behavior == "cart-addition":
        candidate = _best_cart_action(visible)
        try:
            actions, candidate, chosen = await _ready_to_add(page, actions, visible, task)
        except Exception as exc:  # noqa: BLE001 - action failures are recorded as evidence
            page_errors.append(f"option selection failed: {type(exc).__name__}: {exc}")
    else:
        candidate = max(visible, key=_candidate_score)
    label = candidate.get("text") or candidate.get("ariaLabel") or candidate.get("tag")
    if opened is not None:
        label = " → ".join([opened, *chosen, str(label)])
    elif chosen:
        label = " → ".join([*chosen, str(label)])
    if behavior == "primary-action" and _candidate_score(candidate) < _PRIMARY_ACTION_MIN_SCORE:
        return TaskResult(
            task_id=task.id,
            name=task.name,
            instruction=task.instruction,
            passed=False,
            target=str(label),
            observed=["no control had enough primary-action evidence"],
        )
    if candidate.get("disabled"):
        return TaskResult(
            task_id=task.id,
            name=task.name,
            instruction=task.instruction,
            passed=False,
            target=str(label),
            observed=[
                "add to cart stayed disabled after choosing options"
                if chosen
                else "the most likely primary action was disabled"
            ],
            errors=[*page_errors, *console_errors],
        )

    target = actions.nth(candidate["index"])
    before_url = page.url
    before = await _visible_state(page)
    errors: list[str] = []
    known = await _remember_cart_actions(page) if behavior == "cart-addition" else None
    try:
        await _activate(page, target, task)
    except Exception as exc:  # noqa: BLE001 - action failures are recorded as evidence
        errors.append(f"activation failed: {type(exc).__name__}: {exc}")

    def added(now: dict[str, Any]) -> bool:
        return _new_evidence(_CART_EVIDENCE, before["text"], now["text"]) or _new_evidence(
            _CART_EVIDENCE, before_url, page.url
        )

    stuck = False
    if known is not None and not errors and not page.is_closed():
        # The control may have opened the product instead of adding it.
        try:
            now = await _visible_state(page)
            if not added(now):
                opened_view = now["dialogs"] > before["dialogs"] or page.url != before_url
                inside, revealed = await _revealed_cart_actions(page, known, opened_view)
                if revealed:
                    inside, candidate, chosen = await _ready_to_add(page, inside, revealed, task)
                    inner = candidate.get("text") or candidate.get("ariaLabel")
                    label = " → ".join([str(label), *chosen, str(inner)])
                    target = inside.nth(candidate["index"])
                    before_url, before = page.url, await _visible_state(page)
                    stuck = bool(candidate.get("disabled"))
                    if not stuck:
                        await _activate(page, target, task)
        except Exception as exc:  # noqa: BLE001 - action failures are recorded as evidence
            errors.append(f"adding from the opened product failed: {type(exc).__name__}: {exc}")

    if known is not None and not (chosen or stuck or errors or page.is_closed()):
        # The control may be enabled but refuse until an option is picked.
        try:
            if not added(await _visible_state(page)) and page.url == before_url:
                chosen = await _choose_options(page, target, task)
                if chosen:
                    before = await _visible_state(page)
                    await _activate(page, target, task)
                    label = " → ".join([*chosen, str(label)])
        except Exception as exc:  # noqa: BLE001 - action failures are recorded as evidence
            errors.append(f"option selection failed: {type(exc).__name__}: {exc}")

    observed: list[str] = []
    after_url = before_url
    after = before
    try:
        if not page.is_closed():
            after_url = page.url
            after = await _visible_state(page)
            if after_url != before_url:
                observed.append("URL changed")
            if after["dialogs"] > before["dialogs"]:
                observed.append("opened a page dialog")
            if _new_words(before["text"], after["text"]):
                observed.append("visible content changed")
            if abs(after["scrollY"] - before["scrollY"]) >= 20:
                observed.append("page scrolled to new content")
    except Exception as exc:  # noqa: BLE001 - navigation failures are evidence
        errors.append(f"response observation failed: {type(exc).__name__}: {exc}")
    if dialogs:
        observed.append(f"opened {dialogs[0]} dialog")
    if popups:
        observed.append("opened a new window")

    runtime_errors = [*page_errors, *console_errors]
    errors.extend(runtime_errors)
    if behavior == "cart-addition":
        cart_evidence = []
        if _new_evidence(_CART_EVIDENCE, before["text"], after["text"]):
            cart_evidence.append("visible cart state changed")
        if _new_evidence(_CART_EVIDENCE, before_url, after_url):
            cart_evidence.append("navigated to cart state")
        observed = cart_evidence
        passed = bool(cart_evidence) and not errors
        if not cart_evidence and not errors:
            observed.append(
                "add to cart stayed disabled in the opened product"
                if stuck
                else "activation produced no observable cart state"
            )
    else:
        passed = bool(observed) and not errors
        if not observed and not errors:
            observed.append("activation produced no observable response")
    return TaskResult(
        task_id=task.id,
        name=task.name,
        instruction=task.instruction,
        passed=passed,
        target=str(label)[:160],
        observed=observed,
        errors=errors,
    )


async def _form_completion(page: Any, task: BrowserTask) -> TaskResult:
    page_errors: list[str] = []
    console_errors: list[str] = []
    dialogs: list[str] = []
    popups: list[str] = []
    page.on("pageerror", lambda exc: page_errors.append(str(exc)))
    page.on(
        "console",
        lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
    )

    def on_dialog(dialog: Any) -> None:
        dialogs.append(dialog.type)
        asyncio.create_task(dialog.dismiss())

    page.on("dialog", on_dialog)
    page.context.on("page", lambda popup: popups.append(popup.url))

    forms = page.locator("form")
    candidates: list[dict[str, Any]] = await forms.evaluate_all(
        "forms => {"
        + _PERCEIVABLE_JS
        + """return forms.map((form, index) => {
          const r = form.getBoundingClientRect();
          const submit = form.querySelector(
            'button[type=submit], input[type=submit], button:not([type])'
          );
          return {
            index,
            id: form.id || '',
            className: typeof form.className === 'string' ? form.className : '',
            ariaLabel: form.getAttribute('aria-label'),
            dataPrimary: form.getAttribute('data-primary-action'),
            fieldCount: form.querySelectorAll('input:not([type=hidden]), textarea, select').length,
            hasSearch: Boolean(form.querySelector('input[type=search]')) ||
                       form.getAttribute('role') === 'search',
            submitText: submit ?
              (submit.innerText || submit.value || submit.getAttribute('aria-label') || '') : '',
            visible: perceivable(form, r),
          };
        })}"""
    )
    visible_forms = [candidate for candidate in candidates if candidate["visible"]]
    if not visible_forms:
        return TaskResult(
            task_id=task.id,
            name=task.name,
            instruction=task.instruction,
            passed=False,
            target=None,
            observed=["no visible form was available"],
        )

    selected = max(visible_forms, key=_form_score)
    form = forms.nth(selected["index"])
    label = (await form.get_attribute("aria-label")) or (await form.get_attribute("id")) or "form"
    fields = form.locator("input, textarea, select")
    errors: list[str] = []
    for index in range(await fields.count()):
        field = fields.nth(index)
        if not await field.is_visible() or await field.is_disabled():
            continue
        tag = await field.evaluate("el => el.tagName.toLowerCase()")
        input_type = ((await field.get_attribute("type")) or "text").lower()
        if input_type in {"hidden", "submit", "button", "reset", "image", "file"}:
            continue
        try:
            if tag == "select":
                options = await field.locator("option:not([disabled])").all()
                chosen = None
                for option in options:
                    value = await option.get_attribute("value")
                    if value:
                        chosen = value
                        break
                if chosen is not None:
                    await field.select_option(chosen)
            elif input_type in {"checkbox", "radio"}:
                await field.check()
            else:
                values = {
                    "email": "alex@example.com",
                    "tel": "4155550123",
                    "number": "2",
                    "url": "https://example.com",
                    "date": "2030-01-15",
                }
                await field.fill(values.get(input_type, "Alex Example"))
        except Exception as exc:  # noqa: BLE001 - field failures are evidence
            errors.append(f"could not complete field {index + 1}: {type(exc).__name__}: {exc}")

    before_url = page.url
    before = await _visible_state(page)
    submit = form.locator("button[type=submit], input[type=submit], button:not([type])").first
    try:
        if await submit.count() and await submit.is_visible():
            if task.interaction == "keyboard":
                await submit.focus()
                await page.keyboard.press("Enter")
            else:
                await submit.click(timeout=3000, no_wait_after=True)
        else:
            await form.evaluate("el => el.requestSubmit()")
        await page.wait_for_timeout(350)
    except Exception as exc:  # noqa: BLE001 - submission failures are evidence
        errors.append(f"submission failed: {type(exc).__name__}: {exc}")

    observed: list[str] = []
    after_url = before_url
    after = before
    try:
        if not page.is_closed():
            after_url = page.url
            after = await _visible_state(page)
            if after_url != before_url:
                observed.append("URL changed")
            if after["dialogs"] > before["dialogs"]:
                observed.append("opened a page dialog")
            if _new_words(before["text"], after["text"]):
                observed.append("visible content changed")
            if abs(after["scrollY"] - before["scrollY"]) >= 20:
                observed.append("page scrolled to new content")
    except Exception as exc:  # noqa: BLE001 - navigation failures are evidence
        errors.append(f"response observation failed: {type(exc).__name__}: {exc}")
    if dialogs:
        observed.append(f"opened {dialogs[0]} dialog")
    if popups:
        observed.append("opened a new window")
    errors.extend([*page_errors, *console_errors])
    meaningful_response = (
        _new_evidence(_FORM_SUCCESS_EVIDENCE, before["text"], after["text"])
        or after_url != before_url
        or bool(dialogs)
        or bool(popups)
    )
    passed = meaningful_response and not errors
    if not meaningful_response and not errors:
        observed.append("submission produced no semantic success response")
    return TaskResult(
        task_id=task.id,
        name=task.name,
        instruction=task.instruction,
        passed=passed,
        target=str(label)[:160],
        observed=observed,
        errors=errors,
    )


# Errors the evaluator reports about its own attempt, not about the page.
_OWN_ERRORS = ("activation failed:", "option selection failed:", "adding from the opened product")


async def _shop(page: Any, task: BrowserTask) -> TaskResult:
    """Buy something by exploring, for shops the direct route does not fit."""
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.on("dialog", lambda dialog: asyncio.create_task(dialog.dismiss()))
    visit = await shopper.explore(_shopper(page, task), lambda: _reload(page))
    return TaskResult(
        task_id=task.id,
        name=task.name,
        instruction=task.instruction,
        passed=visit.bought and not errors,
        target=" → ".join(visit.route)[:160] or None,
        observed=visit.observed,
        errors=errors,
    )


def _shopper(page: Any, task: BrowserTask) -> shopper.Shopper:
    return shopper.Shopper(
        page,
        keyboard=task.interaction == "keyboard",
        perceivable=_PERCEIVABLE_JS,
        state=_VISIBLE_STATE_JS,
    )


async def _cart_addition(new_page: Any, task: BrowserTask) -> TaskResult:
    """Try the direct route first, then explore. Either way, check the cart itself."""
    page = await new_page()
    result = await _primary_action(page, task)
    if result.passed:
        if await _shopper(page, task).contradicted():
            result.passed = False
            result.observed = [*result.observed, "but the cart itself is empty"]
        return result
    if any(not error.startswith(_OWN_ERRORS) for error in result.errors):
        return result  # the shop threw while being used
    explored = await _shop(await new_page(), task)
    # Exploring says little about why a shop failed; the direct attempt says more.
    stalled = any("add-to-cart control" in item for item in result.observed)
    if explored.passed or explored.errors or not result.target or (stalled and explored.target):
        return explored
    return result


async def evaluate(
    html: str,
    *,
    tasks: Iterable[BrowserTask] | None = None,
    viewport: tuple[int, int] = (1280, 800),
    trials_per_task: int = 1,
) -> EvaluationResult:
    """Replay the frozen suite in isolated Playwright pages."""
    from playwright.async_api import async_playwright

    suite = frozen_suite(tasks)
    if trials_per_task < 1 or trials_per_task > 50:
        raise ValueError("trials_per_task must be between 1 and 50")
    results: list[TaskResult] = []
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        try:
            for task in suite:
                for trial in range(1, trials_per_task + 1):
                    task_viewport = task.viewport or viewport
                    context = await browser.new_context(
                        viewport={"width": task_viewport[0], "height": task_viewport[1]}
                    )
                    await _serve(context, html)

                    async def new_page(context: Any = context) -> Any:
                        page = await context.new_page()
                        await _load(page)
                        return page

                    try:
                        behavior = task.behavior or task.id
                        if behavior == "cart-addition":
                            result = await _cart_addition(new_page, task)
                        elif behavior == "primary-action":
                            result = await _primary_action(await new_page(), task)
                        else:
                            result = await _form_completion(await new_page(), task)
                        result.trial = trial
                        result.split = task.split
                        result.interaction = task.interaction
                        result.viewport = task_viewport
                        results.append(result)
                    except Exception as exc:  # noqa: BLE001 - isolate each frozen task
                        results.append(
                            TaskResult(
                                task_id=task.id,
                                name=task.name,
                                instruction=task.instruction,
                                passed=False,
                                target=None,
                                trial=trial,
                                split=task.split,
                                interaction=task.interaction,
                                viewport=task_viewport,
                                errors=[f"evaluator failed: {type(exc).__name__}: {exc}"],
                            )
                        )
                    finally:
                        await context.close()
        finally:
            await browser.close()

    correctness_errors = [error for result in results for error in result.errors]
    score = round(100.0 * sum(result.passed for result in results) / len(results), 2)
    return EvaluationResult(
        score=score,
        tasks=results,
        correctness_errors=correctness_errors,
    )


def write_artifact(
    result: EvaluationResult,
    out_dir: Path,
    filename: str = "evaluation.json",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return path
