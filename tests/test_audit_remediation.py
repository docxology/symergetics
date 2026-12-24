"""Regression tests for the 2026-12-23 audit remediation.

Each test pins behavior that was broken before the fix:
- SymergeticsNumber formatting overflowed for values outside binary64 range
- pattern analysis / geometric mnemonics crashed on large exact values
- compare_mathematical_domains read per-item keys from aggregates
- pattern helpers treated signs and fraction slashes as digits
"""

from pathlib import Path

import pytest

from symergetics.computation.analysis import (
    analyze_mathematical_patterns,
    compare_mathematical_domains,
)
from symergetics.computation.geometric_mnemonics import (
    GeometricMnemonic,
    analyze_geometric_mnemonics,
)
from symergetics.core.numbers import SymergeticsNumber
from symergetics.utils.mnemonics import (
    compare_number_patterns,
    visualize_number_pattern,
)
from symergetics.visualization.numbers import plot_palindromic_pattern


class TestLargeExactNumberFormatting:
    """Issue #30: __str__/__repr__ must not overflow for huge exact values."""

    @pytest.mark.parametrize("value", [SymergeticsNumber(10**400),
                                       SymergeticsNumber(1001) ** 103])
    def test_str_and_repr_do_not_raise(self, value):
        text = str(value)
        rendered = repr(value)
        assert str(value.value) in text
        assert rendered.startswith("SymergeticsNumber(")

    def test_large_value_inside_geometric_mnemonic_is_printable(self):
        mnemonic = GeometricMnemonic(SymergeticsNumber(1001) ** 103)
        assert str(mnemonic).startswith("GeometricMnemonic(")

    def test_in_range_formats_unchanged(self):
        value = SymergeticsNumber(5, 2)
        assert str(value) == "5/2 (2.50000000)"
        assert repr(value) == "SymergeticsNumber(5/2) ≈ 2.500000"


class TestLargeValuePatternAnalysis:
    """Issue #31: analysis APIs must tolerate values they cannot float."""

    def test_large_integer_analysis(self):
        result = analyze_mathematical_patterns(10**400)
        assert isinstance(result, dict)
        assert {"number", "numeric_value", "string_representation", "length"} <= result.keys()
        assert result["length"] == 401

    def test_long_digit_string_depth_five(self):
        result = analyze_mathematical_patterns("1" * 400, analysis_depth=5)
        assert isinstance(result, dict)
        assert "cross_domain_correlations" in result

    def test_non_numeric_string_depth_five(self):
        result = analyze_mathematical_patterns("hello", analysis_depth=5)
        assert isinstance(result, dict)
        assert "cross_domain_correlations" in result

    def test_geometric_mnemonics_large_value(self):
        result = analyze_geometric_mnemonics(1001**103)
        assert isinstance(result, dict)
        assert {"number", "numeric_value", "geometric_mnemonics"} <= result.keys()
        assert result["numeric_value"] is None


class TestCrossDomainComparisonMetrics:
    """Issue #32: comparison must read aggregate metric keys."""

    def test_distinct_domains_do_not_report_zero_similarity(self):
        left = [analyze_mathematical_patterns(121, analysis_depth=3)]
        right = [analyze_mathematical_patterns(12345, analysis_depth=3)]
        comparison = compare_mathematical_domains(left, right)

        assert "Similar symmetry: 0.00 vs 0.00" not in comparison.cross_domain_patterns
        assert "Similar complexity: 0.00 vs 0.00" not in comparison.cross_domain_patterns

    def test_similar_metrics_are_reported_with_real_values(self):
        domain = [analyze_mathematical_patterns(121, analysis_depth=3)]
        comparison = compare_mathematical_domains(domain, domain)

        assert any(pattern.startswith("Similar complexity:")
                   for pattern in comparison.cross_domain_patterns)
        assert any(pattern.startswith("Similar symmetry:")
                   for pattern in comparison.cross_domain_patterns)

    def test_missing_metrics_do_not_emit_similarity_claims(self):
        comparison = compare_mathematical_domains(
            [{"is_palindromic": True, "length": 5}],
            [{"is_palindromic": False, "length": 4}],
        )
        assert not any("Similar complexity" in pattern
                       for pattern in comparison.cross_domain_patterns)
        assert not any("Similar symmetry" in pattern
                       for pattern in comparison.cross_domain_patterns)


class TestSymergeticsNumberPatternHelpers:
    """Issue #33: negative and fractional SymergeticsNumber inputs."""

    @pytest.mark.parametrize("backend", ["ascii", "matplotlib"])
    def test_negative_palindromic_number_succeeds(self, backend):
        result = plot_palindromic_pattern(SymergeticsNumber(-121), backend=backend)
        assert result["metadata"].get("error") is None
        assert result["metadata"]["number"] == "121"
        assert result["files"]
        for file_path in result["files"]:
            assert "-" not in Path(file_path).name
            assert "/" not in Path(file_path).name

    @pytest.mark.parametrize("backend", ["ascii", "matplotlib"])
    def test_fraction_uses_numerator_convention(self, backend):
        result = plot_palindromic_pattern(SymergeticsNumber(3, 4), backend=backend)
        assert result["metadata"].get("error") is None
        assert result["metadata"]["number"] == "3"
        assert result["files"]
        for file_path in result["files"]:
            assert "/" not in Path(file_path).name

    def test_visualize_negative_number(self):
        rendered = visualize_number_pattern(SymergeticsNumber(-121))
        assert rendered.startswith("Number: 121")

    def test_compare_negative_number(self):
        comparison = compare_number_patterns(SymergeticsNumber(-121), 121)
        assert comparison["same_length"] is True
        assert comparison["same_digit_sum"] is True
        assert comparison["both_palindromic"] is True
