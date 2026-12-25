"""Regression tests for the 2026-12-24 remediation round.

Each test pins behavior that was broken before the fix:
- analyze_mathematical_patterns must not count signs or fraction slashes
- batch_visualize must not mutate caller-owned task dictionaries
- comparative reports must export strict JSON instead of ``Infinity``
- the API reference must document every public computation export
"""

import copy
import json
from pathlib import Path

import pytest

import symergetics.computation as computation
import symergetics.visualization as visualization
from symergetics.computation.analysis import analyze_mathematical_patterns
from symergetics.core.numbers import SymergeticsNumber
from symergetics.utils.reporting import (
    export_report_to_json,
    generate_comparative_report,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _reject_constant(token):
    raise ValueError(f"non-standard JSON token: {token}")


def _strict_json_loads(text):
    return json.loads(text, parse_constant=_reject_constant)


class TestCanonicalDigitMetrics:
    """Issue #35: digit metrics must ignore signs and use the numerator."""

    @pytest.mark.parametrize("depth", [3, 5])
    def test_negative_int_is_analyzed_by_unsigned_digits(self, depth):
        result = analyze_mathematical_patterns(-121, analysis_depth=depth)

        assert result["length"] == 3
        assert result["digit_distribution"] == {"1": 2, "2": 1}
        assert result["is_palindromic"] is True
        assert result["symmetry_analysis"]["symmetry_score"] == 1.0

    @pytest.mark.parametrize("depth", [3, 5])
    def test_negative_symergetics_number_uses_absolute_numerator(self, depth):
        result = analyze_mathematical_patterns(SymergeticsNumber(-121), analysis_depth=depth)

        assert result["length"] == 3
        assert result["digit_distribution"] == {"1": 2, "2": 1}
        assert result["is_palindromic"] is True
        assert result["symmetry_analysis"]["symmetry_score"] == 1.0

    @pytest.mark.parametrize("depth", [3, 5])
    def test_fractional_symergetics_number_uses_numerator_digits(self, depth):
        result = analyze_mathematical_patterns(SymergeticsNumber(3, 4), analysis_depth=depth)

        assert result["length"] == 1
        assert result["digit_distribution"] == {"3": 1}
        assert "/" not in result["digit_distribution"]
        assert result["is_palindromic"] is True
        assert result["symmetry_analysis"] == analyze_mathematical_patterns(
            3, analysis_depth=depth
        )["symmetry_analysis"]


class TestBatchVisualizeIsolation:
    """Issue #36: batch_visualize must not mutate caller-owned task dicts."""

    def test_backend_override_does_not_mutate_task_kwargs(self, monkeypatch):
        seen = {}

        def fake_plot(number, **kwargs):
            seen["number"] = number
            seen.update(kwargs)
            return {"files": []}

        monkeypatch.setattr(visualization, "plot_palindromic_pattern", fake_plot)
        tasks = [
            {
                "function": "plot_palindromic_pattern",
                "args": [121],
                "kwargs": {"backend": "ascii"},
            }
        ]
        original = copy.deepcopy(tasks)

        results = visualization.batch_visualize(tasks, backend="matplotlib")

        assert tasks == original
        assert seen["number"] == 121
        assert seen["backend"] == "matplotlib"
        assert results == [{"files": []}]

    def test_failed_tasks_leave_input_unchanged(self, monkeypatch):
        def failing_plot(*args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(visualization, "plot_palindromic_pattern", failing_plot)
        tasks = [
            {
                "function": "plot_palindromic_pattern",
                "args": [121],
                "kwargs": {"backend": "ascii"},
            },
            {
                "function": "unknown_function",
                "args": [],
                "kwargs": {"backend": "ascii"},
            },
        ]
        original = copy.deepcopy(tasks)

        results = visualization.batch_visualize(tasks, backend="matplotlib")

        assert tasks == original
        assert len(results) == 2
        assert all("error" in result for result in results)


class TestComparativeReportJSON:
    """Issue #37: comparative reports must export valid RFC 8259 JSON."""

    def test_zero_palindromic_ratio_is_undefined_not_infinite(self, tmp_path):
        report = generate_comparative_report(
            [{"is_palindromic": False, "length": 3}],
            [{"is_palindromic": True, "length": 3}],
        )

        comparison = report["comparisons"]["palindromic_ratio"]
        assert comparison["ratio"] is None
        assert comparison["ratio_defined"] is False

        destination = tmp_path / "comparative.json"
        export_report_to_json(report, destination)
        text = destination.read_text(encoding="utf-8")
        assert "Infinity" not in text

        parsed = _strict_json_loads(text)
        assert parsed["comparisons"]["palindromic_ratio"]["ratio"] is None

    def test_empty_domains_export_strict_json(self, tmp_path):
        report = generate_comparative_report([], [])

        comparison = report["comparisons"]["palindromic_ratio"]
        assert comparison["ratio"] is None
        assert comparison["ratio_defined"] is False

        destination = tmp_path / "empty.json"
        export_report_to_json(report, destination)
        parsed = _strict_json_loads(destination.read_text(encoding="utf-8"))
        assert parsed["comparisons"]["palindromic_ratio"]["ratio"] is None


class TestComputationAPIDocumentation:
    """Issue #39: the API reference must cover every public computation export."""

    def test_reference_documents_all_computation_exports(self):
        reference = (REPOSITORY_ROOT / "docs" / "api" / "index.md").read_text(
            encoding="utf-8"
        )

        assert [name for name in computation.__all__ if name not in reference] == []
        assert "### Analysis and Mnemonics" in reference

    def test_computation_readme_links_to_analysis_contract(self):
        readme = (
            REPOSITORY_ROOT / "symergetics" / "computation" / "README.md"
        ).read_text(encoding="utf-8")

        assert "docs/api/index.md#analysis-and-mnemonics" in readme
