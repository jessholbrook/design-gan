"""A shopper that explores a store and judges each step by its effect.

Shops differ in wording and in how buying works: product pages, order sheets
with quantity steppers, bundles, step-by-step quizzes. So this does not follow
one route. It tries the likeliest untried control, looks at what changed, and
stops when the order visibly holds something. Wording only decides what to try
first; whether something was bought is read from the order itself.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

# Places a shop collects what is being bought.
_NOUN = (
    r"(?:cart|bag|basket|trolley|tote|order|slip|docket|pile|crate|haul|bundle|tray|"
    r"box|hamper|satchel|parcel|picks|selection|under your arm)"
)
_CART_NOUN = re.compile(rf"\b{_NOUN}\b", re.IGNORECASE)
_COMMIT = re.compile(
    r"^\W*(?:add|buy|put|pop|drop|toss|throw|place in|grab|get (?:it|this|one)|take (?:it|this|one|"
    r"them|me)|i'?ll (?:take|have)|i’ll (?:take|have)|i want|yes,|reserve|claim|bag (?:it|this)|"
    r"include|choose this|pick this|select this|order this)\b"
    rf"|\b(?:add|put|pop|drop|save|send|place|move)\b.{{0,60}}\b(?:to|in|into|on)\b.{{0,20}}\b{_NOUN}\b",
    re.IGNORECASE | re.DOTALL,
)
_CONTINUE = re.compile(
    r"\b(?:next|continue|proceed|review|done|finish|ready|confirm|that'?s (?:it|all|everything)|"
    r"see (?:my|your)|build|start|begin|let'?s go|shop now|browse)\b",
    re.IGNORECASE,
)
_CHECKOUT = re.compile(
    r"\b(?:check ?out|pay|purchase|place (?:my |your |the |an? )?order|send (?:my |the |this )?"
    r"(?:order|to)|complete|hand in|submit)\b",
    re.IGNORECASE,
)
_UNDO = re.compile(
    r"\b(?:remove|delete|take (?:out|off|away)|strike|cross out|put back|clear|undo|reset|"
    r"start (?:again|over)|empty (?:the |my |your )?\w+|cancel|discard|fewer|less|decrease|minus)\b"
    r"|^\W*[-−–×✕✖xX]\W*$",
    re.IGNORECASE,
)
_AVOID = re.compile(
    r"\b(?:back|previous|close|dismiss|filter|sort|search|wish ?list|favou?rites?|compare|share|"
    r"print|menu|log ?in|sign ?(?:in|up)|account|newsletter|subscribe|contact|about|help|faq|"
    r"terms|privacy|skip|no thanks|home|theme|language)\b",
    re.IGNORECASE,
)
_ALL = re.compile(r"^\s*(?:all|everything|show all|any)\b", re.IGNORECASE)
_MORE = re.compile(
    r"^\W*[+＋]\W*$|\b(?:one more|increase|increment|more of|\d+ ?\w* more)\b", re.IGNORECASE
)
_QUANTITY = re.compile(r"\b(?:how many|quantity|qty|amount|grams|number of)\b", re.IGNORECASE)

_EMPTY = re.compile(
    rf"\b{_NOUN}\b[^.!?£$€\d]{{0,14}}(?:\(?\b0\b\)?(?![.,]\d)|\bempty\b)"
    rf"|\b0 (?:items?|things|products|pieces)\b"
    rf"|\b{_NOUN}\b.{{0,20}}\b(?:is|are|looks|still|currently)\b.{{0,12}}\bempty\b"
    rf"|\bnothing (?:in|on|here|yet|added|chosen|picked)\b|\bno (?:items|products) (?:in|yet)\b",
    re.IGNORECASE,
)
_ADDED = re.compile(
    rf"\b(?:added to|is (?:now )?(?:in|on)|are (?:now )?(?:in|on)|in) (?:(?:my|your|the) )?{_NOUN}\b",
    re.IGNORECASE,
)

# "2 teas, 50 g, £7.00": a count together with a price.
_SUMMARY = re.compile(r"\b[1-9]\d*\b.*[$€£¥]\s?\d", re.DOTALL)

_MAX_STEPS = 18
_MAX_VISITS = 3
_TIME_LIMIT = 28.0

_SNAPSHOT_JS = r"""
  const NATIVE = 'a[href], button, summary, select, input:not([type=hidden]), textarea, ' +
                 '[role=button], [role=link], [role=radio], [role=option], [role=checkbox], [role=tab]';
  const MONEY = '(?:[$€£¥]\\s?(\\d[\\d,]*(?:\\.\\d+)?)|(\\d[\\d,]*(?:\\.\\d+)?)\\s?(?:€|USD|EUR|GBP|kr))';
  const PRICE = new RegExp(MONEY);
  const TOTAL = new RegExp('\\b(?:total|to pay|comes to|amount due|balance|sum)\\b[^$€£¥\\d]{0,30}' + MONEY, 'i');
  const clean = (value) => String(value || '').replace(/\s+/g, ' ').trim();
  const seen = (el) => perceivable(el, el.getBoundingClientRect());
  const off = (el) => Boolean(el.disabled) || el.getAttribute('aria-disabled') === 'true';
  const pointer = (el) => getComputedStyle(el).cursor === 'pointer';
  // Something drawn on top, such as an open dialog, puts a control out of reach.
  const covered = (el) => {
    const box = el.getBoundingClientRect();
    const x = box.left + box.width / 2, y = box.top + box.height / 2;
    if (x < 0 || y < 0 || x >= innerWidth || y >= innerHeight) return false;
    const top = document.elementFromPoint(x, y);
    return Boolean(top) && !el.contains(top) && !top.contains(el) &&
           !(el.labels && [...el.labels].some((label) => label.contains(top)));
  };
  const all = [...document.querySelectorAll('body *')];
  const position = new Map(all.map((el, index) => [el, index]));
  const label = (el) => clean([el.getAttribute('aria-label'), el.innerText,
    el.matches('input[type=submit], input[type=button]') ? el.value : '',
    el.labels && el.labels[0] ? el.labels[0].innerText : '', el.title,
    el.querySelector('img') ? el.querySelector('img').alt : ''].filter(Boolean).join(' | ')).slice(0, 160);
  const controls = [];
  const groups = new Map();
  const seenLabels = new Map();
  for (const el of all) {
    const native = el.matches(NATIVE);
    const tappable = !native && !el.querySelector(NATIVE) && pointer(el) &&
                     !(el.parentElement && pointer(el.parentElement));
    const focusCard = !native && el.tabIndex >= 0 && !el.querySelector(NATIVE);
    if (!native && !tappable && !focusCard) continue;
    if (!native && el.closest('a[href], button, label, [role=button]')) continue;
    const type = (el.getAttribute('type') || '').toLowerCase();
    const choice = el.matches('input[type=radio], [role=radio], [role=option], [role=tab]');
    const check = el.matches('input[type=checkbox], [role=checkbox]');
    // Styled radios are often invisible; their label is what gets pressed.
    let target = el;
    if (!seen(el)) {
      if (!(choice || check) || !el.labels || !el.labels[0] || !seen(el.labels[0])) continue;
      target = el.labels[0];
    }
    if (covered(target)) continue;
    const text = label(el);
    const holder = el.closest('[role=radiogroup], [role=listbox], [role=tablist], fieldset') ||
                   (el.parentElement && el.parentElement.matches('li') ? el.parentElement.parentElement
                                                                       : el.parentElement);
    const name = el.matches('input[type=radio]') && el.name ? 'radio:' + el.name
                                                             : 'el:' + position.get(holder);
    const peers = holder ? [...holder.querySelectorAll(el.tagName)].filter((x) => seen(x) || choice) : [];
    const picked = Boolean(el.checked) || ['aria-checked', 'aria-pressed', 'aria-selected'].some(
      (key) => el.getAttribute(key) === 'true') || /\b(?:selected|active|picked|chosen)\b/.test(el.className);
    if (picked && !check) groups.set(name, true);
    const repeat = seenLabels.get(text) || 0;
    seenLabels.set(text, repeat + 1);
    const box = target.getBoundingClientRect();
    controls.push({
      index: position.get(target), focus: position.get(el), text, repeat, type,
      tag: el.tagName.toLowerCase(), group: name, peers: peers.length, picked, choice, check,
      off: off(el), priced: PRICE.test(clean(el.innerText)), value: 'value' in el ? String(el.value) : '',
      title: Boolean(el.querySelector('h1, h2, h3, h4, h5, h6, img, svg') ||
                     el.closest('h2, h3, h4, h5, h6')),
      big: box.width >= 90 && box.height >= 60, focusable: el.tabIndex >= 0,
      nav: Boolean(el.closest('nav, footer')), link: el.matches('a[href], [role=link]'),
      outside: el.matches('a[href]') && /^(?:https?:|mailto:|tel:)/i.test(el.getAttribute('href') || ''),
      stated: el.hasAttribute('aria-pressed') || el.hasAttribute('aria-checked') || choice,
    });
  }
  for (const control of controls) control.answered = groups.has(control.group);

  // Short labels that carry a count, such as "Bag: 0" or "3 on your list". Counts
  // beside a stepper describe that product, not the order.
  const counters = {};
  for (const el of all) {
    if (el.children.length > 4 || !seen(el)) continue;
    const text = clean(el.innerText);
    if (!text || text.length > 60 || /\d\s*(?:of|\/)\s*\d/i.test(text)) continue;
    const near = el.parentElement && el.parentElement.parentElement;
    if (near && near !== document.body && near.querySelector('input[type=number], input[type=range]')) continue;
    const match = text.match(/^(.*?)(?<![$€£¥.,\d])(\d+|\bempty\b)(?![.,]?\d)(.*)$/i);
    if (!match) continue;
    const key = clean(match[1]).toLowerCase().replace(/[^a-z ]/g, '').trim();
    const rest = clean(match[3]).toLowerCase().replace(/[^a-z ]/g, '').trim();
    const name = key ? key + ' #' : rest ? '# ' + rest.replace(/s\b/g, '') : '';
    if (name) counters[name] = /empty/i.test(match[2]) ? 0 : Number(match[2]);
  }

  // The part of the page that adds the order up: the smallest area holding a
  // total and at least one control.
  const totals = [];
  for (const el of all) {
    if (!seen(el) || !TOTAL.test(clean(el.innerText))) continue;
    if ([...el.children].some((child) => TOTAL.test(clean(child.innerText)))) continue;
    const match = clean(el.innerText).match(TOTAL);
    let area = el;
    for (let i = 0; i < 5 && area.parentElement && area.parentElement !== document.body; i++) {
      if (area.querySelector('button, a[href], [role=button], input[type=submit]')) break;
      area = area.parentElement;
    }
    totals.push({
      amount: Number(String(match[1] || match[2]).replace(/,/g, '')),
      controls: [...area.querySelectorAll('button, a[href], [role=button], input[type=submit]')].map(label),
    });
  }
  const values = [...document.querySelectorAll('input, select, textarea')].map(
    (el) => el.type === 'checkbox' || el.type === 'radio' ? el.checked : el.value).join('|');
"""


def _snapshot_js(perceivable: str) -> str:
    return "() => {" + perceivable + _SNAPSHOT_JS + "return {controls, counters, totals, values};}"


@dataclass
class Visit:
    """What one shopping attempt found."""

    bought: bool = False
    route: list[str] = field(default_factory=list)
    observed: list[str] = field(default_factory=list)


def _short(text: str) -> str:
    return " ".join(text.split(" | ")[0].split())[:40]


def _count(pattern: re.Pattern[str], text: str) -> int:
    return len(pattern.findall(text))


def order_is_empty(text: str) -> bool:
    """Whether the page says, in so many words, that nothing has been bought."""
    return bool(_EMPTY.search(text))


def order_evidence(before: dict[str, Any], now: dict[str, Any]) -> str | None:
    """How the page shows that the order now holds something, if it does."""
    if order_is_empty(now["text"]):
        return None
    had = max((total["amount"] for total in before["totals"]), default=0)
    # An order that adds up as you go starts by showing a zero total, or by saying
    # it is empty. Either way a total now means it is not.
    running = (bool(before["totals"]) and had == 0) or order_is_empty(before["text"])
    for total in now["totals"]:
        labels = total["controls"]
        settled = running or any(_CHECKOUT.search(item) or _UNDO.search(item) for item in labels)
        if total["amount"] > had and settled and not any(_COMMIT.search(item) for item in labels):
            return "the order shows a total"
    for name, count in now["counters"].items():
        # A counter that was hidden until now only counts when it names the order.
        earlier = before["counters"].get(name, 0 if _CART_NOUN.search(name) else None)
        if earlier == 0 and count > 0:
            return "the order count went up"
    if _count(_ADDED, now["text"]) > _count(_ADDED, before["text"]):
        return "the page says it was added"
    return None


def _kind(control: dict[str, Any], commit_shown: bool) -> tuple[int, str]:
    """How promising a control is, and what sort of thing it seems to be."""
    text = control["text"]
    if control["outside"] or control["off"]:
        return 0, "skip"
    if control["tag"] == "select":
        return (95 if commit_shown else 40, "select") if not control["value"] else (0, "skip")
    if control["tag"] == "input" and control["type"] == "range":
        return 65, "range"
    if control["tag"] in {"input", "textarea"} and control["type"] in {"", "number", "text", "tel"}:
        counts = control["type"] == "number" or _QUANTITY.search(text)
        return (70, "quantity") if counts and control["value"] in {"", "0"} else (0, "skip")
    if control["tag"] == "textarea" or (
        control["tag"] == "input"
        and control["type"] not in {"radio", "checkbox", "submit", "button", "image"}
    ):
        return 0, "skip"
    if control["check"]:
        return (0, "skip") if control["picked"] else (30, "option")
    if _UNDO.search(text):
        return 0, "skip"
    if _MORE.search(text):
        return 90, "more"
    whole = control["priced"] or control["big"]
    if _COMMIT.search(text) and not (control["priced"] and control["title"]):
        return 100, "commit"
    if _CHECKOUT.search(text):
        return 0, "skip"
    if not whole and (_AVOID.search(text) or _ALL.search(text)):
        return 0, "skip"
    if _CART_NOUN.search(text) and not whole:
        return 0, "cart"
    if control["priced"]:
        return 60, "product"
    grouped = control["peers"] >= 2 and not control["link"]
    if control["stated"] or grouped:
        if control["answered"]:
            return 0, "skip"
        return (95 if commit_shown else 40), "option"
    if _CONTINUE.search(text) and not control["nav"]:
        return 55, "continue"
    if control["title"] and control["big"]:
        return 50, "product"
    if control["nav"]:
        return 5, "other"
    return (45 if control["title"] else 20), "other"


class Shopper:
    """Explores one freshly loaded page until the order holds something."""

    def __init__(self, page: Any, *, keyboard: bool, perceivable: str, state: str) -> None:
        self.page = page
        self.keyboard = keyboard
        self._snapshot = _snapshot_js(perceivable)
        self._state = state

    async def look(self) -> dict[str, Any]:
        view = await self.page.evaluate(self._snapshot)
        view["text"] = (await self.page.evaluate(self._state))["text"]
        view["url"] = self.page.url
        return view

    async def _press(self, control: dict[str, Any], kind: str) -> None:
        page = self.page
        nodes = page.locator("body *")
        if kind == "select":
            field_ = nodes.nth(control["focus"])
            value = await field_.evaluate(
                "el => ([...el.options].find((o) => o.value && !o.disabled) || {}).value"
            )
            if value:
                await field_.select_option(value, timeout=1500)
        elif kind == "quantity":
            field_ = nodes.nth(control["focus"])
            if not self.keyboard:
                await field_.click(timeout=1500)  # a blocked field cannot be typed in
            await field_.fill("1", timeout=1500)
            await field_.press("Tab")
        elif kind == "range":
            field_ = nodes.nth(control["focus"])
            await (field_.focus if self.keyboard else field_.click)(timeout=1500)
            for _ in range(3):
                await page.keyboard.press("ArrowRight")
        elif self.keyboard:
            field_ = nodes.nth(control["focus"])
            await field_.focus(timeout=1500)
            native_choice = control["type"] in {"radio", "checkbox"}
            await page.keyboard.press("Space" if native_choice else "Enter")
        else:
            await nodes.nth(control["index"]).click(timeout=1500, no_wait_after=True)
        await page.wait_for_timeout(350)

    async def open_order(
        self, view: dict[str, Any], before: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        """Go and look at the order, if the page has a control for that.

        With `before`, a summary bar that the last press changed also counts.
        """
        known = {control["text"] for control in before["controls"]} if before else None
        for control in view["controls"]:
            text = control["text"]
            summary = known is not None and text not in known and _SUMMARY.search(text)
            if (
                (_CART_NOUN.search(text) or summary)
                and not control["off"]
                and not control["outside"]
                and (summary or not control["priced"])
                and not control["check"] | control["choice"]
                and control["tag"] not in {"input", "select", "textarea"}
                and not (_COMMIT.search(text) or _CHECKOUT.search(text) or _UNDO.search(text))
                and (control["focusable"] or not self.keyboard)
            ):
                try:
                    await self._press(control, "cart")
                    return await self.look()
                except Exception:  # noqa: BLE001 - a covered control cannot be looked behind
                    return None
        return None

    async def contradicted(self) -> bool:
        """Whether the shop's own order view says it is empty after an apparent add."""
        view = await self.look()
        opened = await self.open_order(view)
        return opened is not None and order_is_empty(opened["text"]) and not opened_total(opened)

    async def shop(self, banned: set[str], deadline: float) -> tuple[Visit, str | None]:
        """Explore from the current page. Also returns the first product tried."""
        start = view = await self.look()
        visit = Visit()
        tried: dict[tuple[str, str, int], list[str]] = {}
        answered: set[str] = set()
        locked: set[str] = {control["text"] for control in view["controls"] if control["off"]}
        first: str | None = None
        for _ in range(_MAX_STEPS):
            if time.monotonic() > deadline:
                break
            mark = str(hash((view["text"], view["values"], view["url"])))
            commit_shown = any(_COMMIT.search(control["text"]) for control in view["controls"])
            best: tuple[int, str, dict[str, Any]] | None = None
            for control in view["controls"]:
                score, kind = _kind(control, commit_shown)
                if not score or (self.keyboard and not control["focusable"]):
                    continue
                if control["text"] in banned:
                    continue
                if kind == "option" and f"{view['url']} {control['group']}" in answered:
                    continue
                if control["text"] in locked and kind in {"other", "option", "continue"}:
                    score, kind = 98, "commit"  # it was waiting for what we just did
                # An add button that did nothing is no better on the next product.
                repeat = 0 if kind == "commit" else control["repeat"]
                marks = tried.get((kind, control["text"], repeat), [])
                again = kind == "commit" and mark not in marks and len(marks) < 5
                if marks and not again:
                    continue
                if best is None or score > best[0]:
                    best = (score, kind, control)
            if best is None:
                break
            _, kind, control = best
            repeat = 0 if kind == "commit" else control["repeat"]
            tried.setdefault((kind, control["text"], repeat), []).append(mark)
            try:
                await self._press(control, kind)
                after = await self.look()
            except Exception:  # noqa: BLE001 - a covered or vanished control is a failed try
                view = await self.look()
                continue
            changed = (after["text"], after["values"], after["url"]) != (
                view["text"],
                view["values"],
                view["url"],
            )
            if changed:
                visit.route.append(_short(control["text"]) or control["tag"])
                if kind == "option":
                    answered.add(f"{view['url']} {control['group']}")
                if kind == "product" and first is None:
                    first = control["text"]
            locked |= {item["text"] for item in after["controls"] if item["off"]}
            found = order_evidence(start, after)
            adding = kind in {"commit", "more", "quantity", "range"}
            if found is None and changed and adding and not order_is_empty(after["text"]):
                opened = await self.open_order(after, view)
                if opened is not None:
                    found, after = order_evidence(start, opened), opened
            if found:
                if await self.contradicted():
                    visit.observed = [f"{found}, but the order itself is empty"]
                    return visit, first
                visit.bought, visit.observed = True, [found]
                return visit, first
            view = after
        return visit, first


def opened_total(view: dict[str, Any]) -> bool:
    return any(total["amount"] > 0 for total in view["totals"])


async def explore(shopper: Shopper, reload: Any) -> Visit:
    """Shop from a fresh page up to a few times, starting with a different product."""
    deadline = time.monotonic() + _TIME_LIMIT
    banned: set[str] = set()
    best = Visit()
    for number in range(_MAX_VISITS):
        if number:
            await reload()
        visit, first = await shopper.shop(banned, deadline)
        if visit.bought:
            return visit
        if len(visit.route) >= len(best.route):
            best = visit
        if first is None or time.monotonic() > deadline:
            break
        banned.add(first)
    if not best.observed:
        best.observed = ["explored the shop, and the order never held anything"]
    return best
