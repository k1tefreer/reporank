"""W7 门控诊断的纯函数。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import pytest

from qpp_diag import binary_auc, oracle_gate, relative_margin, simulate_gate


class TestMargin:
    def test_relative(self):
        assert relative_margin([1.0, 0.75, 0.1]) == pytest.approx(0.25)

    def test_tie_is_zero(self):
        assert relative_margin([0.5, 0.5]) == 0.0

    def test_single_candidate_is_confident(self):
        assert relative_margin([0.3]) == 1.0


class TestBinaryAuc:
    def test_perfect(self):
        assert binary_auc([0.9, 0.8, 0.1, 0.2], [True, True, False, False]) == 1.0

    def test_ties_count_half(self):
        assert binary_auc([0.5, 0.5], [True, False]) == 0.5

    def test_one_class_is_nan(self):
        assert binary_auc([0.1, 0.2], [True, True]) != binary_auc([0.1, 0.2], [True, True])


# 三条查询：a 基础排对且有把握；b 基础排错、先验救回；c 基础排对但先验会挤掉
BASE = {"a": (1.0, 1.0), "b": (0.0, 0.5), "c": (1.0, 1.0)}
PRIOR = {"a": (1.0, 1.0), "b": (1.0, 1.0), "c": (0.0, 0.5)}


class TestGate:
    def test_no_gate_equals_base(self):
        r1, mrr, n = simulate_gate({"a": 0.9, "b": 0.1, "c": 0.5}, BASE, PRIOR, 0.0)
        assert (r1, n) == (pytest.approx(2 / 3), 0)

    def test_full_gate_equals_prior(self):
        r1, _, n = simulate_gate({"a": 0.9, "b": 0.1, "c": 0.5}, BASE, PRIOR, 1.0)
        assert (r1, n) == (pytest.approx(2 / 3), 3)

    def test_gate_only_least_confident(self):
        # b 的 margin 最低，只门控它：救回 b，不伤 c
        r1, mrr, n = simulate_gate({"a": 0.9, "b": 0.1, "c": 0.5}, BASE, PRIOR, 1 / 3)
        assert n == 1 and r1 == pytest.approx(1.0) and mrr == pytest.approx(1.0)

    def test_oracle(self):
        assert oracle_gate(BASE, PRIOR) == (pytest.approx(1.0), pytest.approx(1.0))