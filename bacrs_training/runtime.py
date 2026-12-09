"""Runtime configuration, model factories and result files."""

import importlib
import json
import os
import random
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


CONDITIONS = {"bicubic-vit": "BIC", "swinir-vit": "S", "ds": "DS", "par": "PAR",
              "ser": "SER", "dts-adapted": "DTS_ADAPTED", "bacrs": "FULL", "bicubic-bacrs": "FULL"}
BICUBIC = {"bicubic-vit", "bicubic-bacrs"}
RESIDUAL = {"ds", "par", "ser", "bacrs", "bicubic-bacrs"}
NEEDS_OOF = {"par", "bacrs", "bicubic-bacrs"}


def main_method(method):
    return "bicubic-vit" if method in BICUBIC else "swinir-vit"


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise ValueError("Expected a positive integer")
    return number


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose a CPU or CUDA device")
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    return device


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def model_provider(spec, config_path):
    module, colon, name = spec.partition(":")
    if not colon or not module or not name:
        raise ValueError("Use an importable model factory in the form module:callable")
    factory = getattr(importlib.import_module(module), name)
    options = {}
    if config_path:
        options = json.loads(Path(config_path).read_text(encoding="utf-8"))
        if not isinstance(options, dict):
            raise ValueError("Model configuration must be a JSON object")

    def build(method, seed, stage):
        seed_everything(seed)
        config = dict(options, method=method, condition=CONDITIONS[method],
                      arm="BIC" if method in BICUBIC else "SR", stage=stage,
                      seed=seed, initialization_seed=seed)
        model = factory(config)
        if not isinstance(model, torch.nn.Module):
            raise TypeError("The model factory must return a torch.nn.Module")
        return model

    return build


def cache_row_keys(rows):
    return [(r.name, str(r.index), str(r.label), str(r.fold), r.group) for r in rows]


@contextmanager
def atomic_file(destination, *, binary=False):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    options = {"mode": "wb"} if binary else {"mode": "w", "encoding": "utf-8", "newline": ""}
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".writing-", delete=False, **options) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
