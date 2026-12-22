"""Unit tests for scorer.py — SUS math, axe weighting, composite blending."""

from __future__ import annotations

import pytest

from design_gan import scorer
from design_gan.scorer import axe_penalty, design_score, score, sus_score


class TestSusScore:
    def test_all_fives_on_positives_and_ones_on_negatives_is_max(self):
        # Positive (odd, 1-indexed) items score (x-1); negative (even) items score (5-x).
        # Best possible: 5 on odd items, 1 on even items -> all 4s -> 40 * 2.5 = 100.
        answers = [5, 1, 5, 1, 5, 1, 5, 1, 5, 1]
        assert sus_score(answers) == 100.0

    def test_all_ones_on_positives_and_fives_on_negatives_is_zero(self):
        answers = [1, 5, 1, 5, 1, 5, 1, 5, 1, 5]
        assert sus_score(answers) == 0.0

    def test_all_threes_is_fifty(self):
        assert sus_score([3] * 10) == 50.0

    def test_alternating_pattern_demo(self):
        # Matches demo.py iter 3: SUS = 75
        assert sus_score([4, 2, 4, 2, 4, 2, 4, 2, 4, 2]) == 75.0

    def test_demo_iter4_is_95(self):
        assert sus_score([5, 1, 5, 1, 4, 2, 5, 1, 5, 1]) == 95.0

    def test_wrong_length_raises(self):
        with pytest.raises(ValueError, match="exactly 10"):
            sus_score([3] * 9)
        with pytest.raises(ValueError, match="exactly 10"):
            sus_score([3] * 11)

    def test_out_of_range_raises(self):
        bad = [3] * 10
        bad[4] = 6
        with pytest.raises(ValueError, match="out of range"):
            sus_score(bad)
        bad[4] = 0
        with pytest.raises(ValueError, match="out of range"):
            sus_score(bad)


class TestAxePenalty:
    def test_empty_is_zero(self):
        assert axe_penalty([]) == 0.0

    def test_impact_weights(self):
        cases = [
            ({"impact": "critical", "nodes": [{}]}, 5.0),
            ({"impact": "serious", "nodes": [{}]}, 3.0),
            ({"impact": "moderate", "nodes": [{}]}, 1.5),
            ({"impact": "minor", "nodes": [{}]}, 0.5),
            ({"impact": "", "nodes": [{}]}, 0.5),  # unknown falls back to minor weight
            ({"nodes": [{}]}, 0.5),  # missing impact also falls back
        ]
        for v, expected in cases:
            assert axe_penalty([v]) == expected

    def test_node_count_multiplies_weight(self):
        violation = {"impact": "critical", "nodes": [{}, {}, {}]}
        assert axe_penalty([violation]) == 15.0

    def test_missing_nodes_treated_as_one(self):
        assert axe_penalty([{"impact": "critical"}]) == 5.0

    def test_penalty_capped_at_thirty(self):
        # 10 critical violations with 10 nodes each = 500 raw, but cap at 30.
        many = [{"impact": "critical", "nodes": [{}] * 10}] * 10
        assert axe_penalty(many) == 30.0


class TestScore:
    def test_composite_is_sus_minus_penalty(self):
        result = score([3] * 10, [{"impact": "serious", "nodes": [{}]}])
        assert result.sus == 50.0
        assert result.axe_penalty == 3.0
        assert result.composite == 47.0

    def test_composite_floor_is_zero(self):
        # SUS 0 + large penalty -> composite clamped to 0, not negative.
        result = score([1, 5] * 5, [{"impact": "critical", "nodes": [{}] * 10}])
        assert result.sus == 0.0
        assert result.composite == 0.0

    def test_composite_ceiling_is_one_hundred(self):
        result = score([5, 1, 5, 1, 5, 1, 5, 1, 5, 1], [])
        assert result.sus == 100.0
        assert result.composite == 100.0

    def test_breakdown_included(self):
        result = score([3] * 10, [{"impact": "minor"}])
        assert result.breakdown["sus_answers"] == [3] * 10
        assert result.breakdown["axe_violation_count"] == 1


class TestDesignScore:
    def test_task_completion_is_primary_and_sus_is_diagnostic(self):
        low_sus = design_score(
            [1, 5] * 5,
            [],
            task_score=75,
            task_results=[],
            axe_error=None,
            console_errors=[],
            evaluator_errors=[],
        )
        high_sus = design_score(
            [5, 1] * 5,
            [],
            task_score=75,
            task_results=[],
            axe_error=None,
            console_errors=[],
            evaluator_errors=[],
        )
        assert low_sus.composite == high_sus.composite == 75.0
        assert low_sus.sus == 0.0
        assert high_sus.sus == 100.0
        assert low_sus.primary_metric == "task_completion_rate"

    def test_serious_accessibility_violation_blocks_promotion(self):
        result = design_score(
            [5, 1] * 5,
            [{"id": "contrast", "impact": "serious", "nodes": [{}]}],
            task_score=100,
            task_results=[],
            axe_error=None,
            console_errors=[],
            evaluator_errors=[],
        )
        assert result.composite == 100.0
        assert result.promotion_eligible is False
        assert result.guardrails["accessibility"]["passed"] is False

    def test_runtime_error_blocks_promotion(self):
        result = design_score(
            [3] * 10,
            [],
            task_score=100,
            task_results=[],
            axe_error=None,
            console_errors=["boom"],
            evaluator_errors=[],
        )
        assert result.promotion_eligible is False
        assert result.guardrails["correctness"]["errors"] == ["boom"]

    def test_artifact_boundary_blocks_promotion_without_changing_primary_score(self):
        result = design_score(
            [5, 1] * 5,
            [],
            task_score=100,
            task_results=[],
            axe_error=None,
            console_errors=[],
            evaluator_errors=[],
            artifact_validation={"passed": False, "violations": ["external URL"]},
        )
        assert result.composite == 100.0
        assert result.promotion_eligible is False
        assert result.guardrails["artifact_boundary"]["violations"] == ["external URL"]


class TestGuardrailFeedback:
    @staticmethod
    def _node(target: str, message: str, check: str = "check", related: str | None = None) -> dict:
        nodes = [{"target": [related]}] if related else []
        return {
            "target": [target],
            "any": [{"id": check, "message": message, "relatedNodes": nodes}],
        }

    def test_nothing_blocking_says_nothing(self):
        minor = {"id": "region", "impact": "moderate", "nodes": [self._node("p", "m")]}
        assert scorer.guardrail_feedback([minor], None, []) == ""

    def test_names_the_error_and_the_exact_controls(self):
        hidden = {
            "id": "aria-hidden-focus",
            "impact": "serious",
            "help": "Hidden element must not contain focusable elements",
            "nodes": [self._node("#drawer", "Focusable content", related="#cartClose")],
        }
        text = scorer.guardrail_feedback([hidden], None, ["null (reading 'name')"] * 10)
        assert text.count("null (reading 'name')") == 1
        assert "#drawer (because of #cartClose)" in text
        assert "inert" in text

    def test_groups_repeats_and_stays_short(self):
        contrast = {
            "id": "color-contrast",
            "impact": "serious",
            "nodes": [
                self._node(f".tag-{n}", "contrast of 3.02", "color-contrast", "body")
                for n in range(200)
            ],
        }
        text = scorer.guardrail_feedback([contrast], None, [])
        assert text.count("contrast of 3.02") == 1
        assert "and 196 more" in text and "because of" not in text
        assert len(text) < 1000

    def test_includes_what_makes_the_page_not_standalone(self):
        text = scorer.guardrail_feedback([], None, [], ['external URL found: src="/a.png"'])
        assert "Must fix" in text and 'src="/a.png"' in text
