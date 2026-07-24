import json

import pytest

from crewai_tools import NumGuardTool


@pytest.fixture
def tool():
    return NumGuardTool()


def test_overfit_backtest_is_flagged(tool):
    out = json.loads(tool.run(kind="backtest", params={"sr": 0.12, "T": 250, "n_trials": 100}))
    assert out["survives"] is False
    assert "verdict" in out


def test_real_edge_survives(tool):
    out = json.loads(tool.run(kind="backtest", params={"sr": 0.15, "T": 1000, "n_trials": 1}))
    assert out["survives"] is True


def test_model_gap_below_mde_is_flagged(tool):
    out = json.loads(tool.run(kind="model_gap", params={"n": 200, "p1": 0.85, "p2": 0.84}))
    assert out["survives"] is False


def test_unknown_kind_is_reported_not_raised(tool):
    out = tool.run(kind="not_a_real_kind", params={})
    assert "Could not verify" in out or "numguard is not installed" in out
