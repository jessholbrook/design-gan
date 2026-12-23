"""Used blind exams, kept as practice so the tester cannot slip back.

These shops no longer say how the tester does on shops it has not seen: see
tests/exams/README.md for how to set a new exam.
"""

import asyncio
import json
from pathlib import Path

import pytest

from design_gan import browser_evaluator, shopper
from design_gan.product_domains import get_domain

EXAMS = Path(__file__).parent / "exams"
SIZES = [task for task in get_domain("storefront").tasks if task.split == "development"]


async def _judge(shops: dict[str, str]) -> dict[str, list[bool]]:
    limit = asyncio.Semaphore(4)

    async def one(name: str, html: str) -> tuple[str, list[bool]]:
        async with limit:
            result = await browser_evaluator.evaluate(html, tasks=SIZES)
            return name, [task.passed for task in result.tasks]

    # A group stops the other shops cleanly if one fails, such as with no browser.
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(one(*shop)) for shop in shops.items()]
    return dict(task.result() for task in tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize("exam", sorted(path.name for path in EXAMS.glob("exam-*")))
async def test_tester_agrees_with_the_blind_labels(exam: str):
    labels = json.loads((EXAMS / exam / "labels.json").read_text())
    shops = {name: (EXAMS / exam / "shops" / name).read_text() for name in labels}
    expected = {
        name: [label["desktop"] == "works", label["phone"] == "works"]
        for name, label in labels.items()
    }
    assert await _judge(shops) == expected


# Working shops from exam 1, each broken in one realistic way.
_ADD = "basket.push({...choice}); save(); location.hash = '#/basket';"
_LAYER = '<div style="position:fixed;inset:0;z-index:99999"></div>'
BROKEN = {
    "says added, adds nothing": (
        "shop-03.html",
        _ADD,
        "document.getElementById('tally').title = ''; const note = document.createElement('p');"
        "note.textContent = 'Added to your basket'; document.body.append(note);",
    ),
    "count goes up, basket stays empty": (
        "shop-03.html",
        _ADD,
        "document.getElementById('tally').textContent = 'Basket (1)';",
    ),
    "form reloads and loses the choice": ("shop-02.html", "  e.preventDefault();\n", ""),
    "add throws": (
        "shop-03.html",
        "basket.push({...choice});",
        "basket.push({...choice, sku: choice.variant.sku});",
    ),
    "added item is dropped": ("shop-13.html", "underArm.push(r);", "underArm.concat(r);"),
    "invisible layer blocks every tap": ("shop-14.html", "</body>", _LAYER + "</body>"),
}


@pytest.mark.asyncio
async def test_broken_variants_of_working_shops_fail():
    shops = {}
    for name, (source, old, new) in BROKEN.items():
        html = (EXAMS / "exam-1" / "shops" / source).read_text()
        assert old in html, name
        shops[name] = html.replace(old, new, 1)
    assert await _judge(shops) == {name: [False, False] for name in BROKEN}


@pytest.mark.parametrize(
    ("text", "empty"),
    [
        ("Bag 0", True),
        ("Basket: empty", True),
        ("Your trolley is empty. Have a look along the shelf.", True),
        ("Nothing on the counter yet", True),
        ("Bag 1", False),
        ("Basket: 2 items £24.59", False),
        ("Your order slip £0.50", False),
    ],
)
def test_empty_orders_are_recognized(text: str, empty: bool):
    assert shopper.order_is_empty(text) is empty
