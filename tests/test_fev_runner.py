"""
evaluate_fev.load_model: a model trained to read items reads the items of a task whole, a
model that reads series does not, and `alone` has the first forecast series by themselves.
"""

import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("timessm")
import evaluate_fev as EF  # noqa: E402
from timessm.conditioned import ConditionedSSM  # noqa: E402
from timessm.hub import _builder, export  # noqa: E402

BLOCK = dict(name="tiny", seq_length=256, prediction_length=64, patch=16, d_model=32, n_layers=2,
             d_state=4, expand=2, n_heads=4, attention=True, dropout=0.0, causal=True, loops=2)


def _export(tmp_path, name, **more):
    block = {**BLOCK, **more}
    model = _builder(block)(OmegaConf.create({"model": block}))
    return str(export(model, block, tmp_path / name))


def test_a_model_trained_on_items_reads_them_unless_alone(tmp_path):
    series = _export(tmp_path, "series", builder="timessm.patched:build_from_config")
    whole = _export(tmp_path, "whole", builder="timessm.conditioned:build_from_config",
                    causal_horizon=True, cond=dict(sites=[0, 1], qk=16, v=16, heads=4, code=8))
    assert not EF.load_model(series)[1]
    model, items = EF.load_model(whole)
    assert items and isinstance(model, ConditionedSSM)
    assert not EF.load_model(whole, alone=True)[1]


def test_a_forecast_stays_within_what_its_context_shows():
    import numpy as np
    fan = np.array([[-1.4, 0.4, 2.6], [0.2, 1.5, 3.49]])
    counts, signed, level = np.array([0.0, 3.0, np.nan, 1.0]), np.array([-2.0, 3.0]), np.array([0.5, 2.25])
    np.testing.assert_array_equal(EF.in_support(fan, counts, ""), fan)
    np.testing.assert_array_equal(EF.in_support(fan, counts, "floor"), [[0.0, 0.4, 2.6], [0.2, 1.5, 3.49]])
    np.testing.assert_array_equal(EF.in_support(fan, counts, "floor,round"), [[0.0, 0.0, 3.0], [0.0, 2.0, 3.0]])
    # A series that went below 0 is not floored; one that is not of whole values is not rounded.
    np.testing.assert_array_equal(EF.in_support(fan, signed, "floor,round"), np.round(fan))
    np.testing.assert_array_equal(EF.in_support(fan, level, "floor,round"), np.maximum(fan, 0.0))
    np.testing.assert_array_equal(EF.in_support(fan, np.array([np.nan]), "floor,round"), fan)
