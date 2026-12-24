"""load_checkpoint runs no code from a file unless the file is trusted, and
reads the safetensors weights of the published models."""

import os
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from timejepa.evaluation.loading import load_checkpoint                  # noqa: E402
from test_checkpoint_loading import _model                              # noqa: E402


class Payload:
    def __reduce__(self):
        return (os.system, ("echo unpickled",))


def _save(model, path, **extra):
    torch.save({"state_dict": {f"model.{k}": v for k, v in model.state_dict().items()}, **extra}, path)


def test_safetensors_weights(tmp_path):
    model = _model()
    save_file({k: v.clone() for k, v in model.state_dict().items()}, str(tmp_path / "m.safetensors"))
    loaded = load_checkpoint(_model(), str(tmp_path / "m.safetensors"), torch.device("cpu"))
    for k, v in model.state_dict().items():
        if "target_encoder" not in k and not k.endswith((".mean", ".std")):
            assert torch.equal(loaded.state_dict()[k], v), k


def test_code_is_refused_unless_trusted(tmp_path):
    _save(_model(), tmp_path / "m.ckpt", extra=Payload())
    with pytest.raises(Exception, match="Weights only load failed"):
        load_checkpoint(_model(), str(tmp_path / "m.ckpt"), torch.device("cpu"))


def test_lightning_hyperparameters_need_trusted(tmp_path):
    model = _model()
    _save(model, tmp_path / "m.ckpt", hyper_parameters={"cfg": OmegaConf.create({"d_model": 32})})
    with pytest.raises(Exception, match="Weights only load failed"):
        load_checkpoint(_model(), str(tmp_path / "m.ckpt"), torch.device("cpu"))
    loaded = load_checkpoint(_model(), str(tmp_path / "m.ckpt"), torch.device("cpu"), trusted=True)
    k = next(iter(model.state_dict()))
    assert torch.equal(loaded.state_dict()[k], model.state_dict()[k])
