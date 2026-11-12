"""Shared fixtures: a fake TPU, so every test here runs without a Coral and without ai-edge-litert."""
import io
import os
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from coral_hub import config, models  # noqa: E402
from coral_hub.tpu import TPUExecutor  # noqa: E402


class FakeInterp:
    """Stands in for a TFLite interpreter with the Edge TPU delegate: records calls, returns canned tensors."""

    def __init__(self, outputs=None, log=None, name="", gate=None, entered=None, fail=False):
        self.outputs = outputs or [np.zeros((1, 1), np.uint8)]
        self.log, self.name, self.gate, self.entered, self.fail = log if log is not None else [], name, gate, entered, fail
        self.last_input = None

    def set_tensor(self, idx, t):
        self.last_input = np.array(t)

    def invoke(self):
        if self.entered is not None:
            self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(10), "test gate never opened"
        if self.fail:
            raise RuntimeError("fake USB wedge")
        self.log.append(self.name)

    def get_tensor(self, idx):
        return self.outputs[idx]


@pytest.fixture(autouse=True)
def no_usb(monkeypatch):
    """The executor probes /sys/bus/usb for the Coral; there is none here."""
    monkeypatch.setattr(TPUExecutor, "_device_id", staticmethod(lambda: {"usb_id": None, "state": "mock"}))


@pytest.fixture(autouse=True)
def path_roots(tmp_path, monkeypatch):
    """Input files may only come from the test's own temp directory (the real default is /opt/coral/testimg)."""
    monkeypatch.setattr(config, "PATH_ROOTS", [str(tmp_path)])


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    d = tmp_path / "models"
    d.mkdir()
    monkeypatch.setattr(config, "MODELS_DIR", str(d))
    monkeypatch.setattr(config, "MANIFEST", str(d / "models.json"))
    monkeypatch.setattr(config, "JOBS", str(tmp_path / "jobs"))
    models._TEXTSETS.clear()
    yield d
    models._TEXTSETS.clear()


@pytest.fixture
def heads_dir(tmp_path, monkeypatch):
    d = tmp_path / "heads"
    monkeypatch.setattr(config, "HEADS_DIR", str(d))
    from coral_hub import heads
    heads._CACHE.clear()
    yield d
    heads._CACHE.clear()


@pytest.fixture
def executor_factory():
    made = []

    def make(specs):
        ex = TPUExecutor(specs)
        made.append(ex)
        return ex

    yield make
    for ex in made:
        ex.stop = True
        with ex.cv:
            ex.cv.notify_all()


def fake_spec(interp):
    return SimpleNamespace(interp=interp, inp={"index": 0}, outs=[{"index": 0}])


def jpeg_bytes(size, color=(10, 200, 30), exif_orientation=None, quality=85):
    im = Image.new("RGB", size, color)
    buf = io.BytesIO()
    if exif_orientation:
        ex = Image.Exif()
        ex[0x0112] = exif_orientation
        im.save(buf, "JPEG", quality=quality, exif=ex)
    else:
        im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def stub_spec(task, h, w, outs, labels=None, name="m"):
    """A ModelSpec with the tensor details the executor would have filled in on load."""
    spec = models.ModelSpec(name, name + "_edgetpu.tflite", task)
    spec.h, spec.w, spec.outs = h, w, outs
    spec.inp = {"index": 0, "dtype": np.uint8, "shape": [1, h, w, 3], "quantization": (1 / 128, 128)}
    spec.labels = labels or {}
    return spec


__all__ = ["FakeInterp", "fake_spec", "jpeg_bytes", "stub_spec", "threading"]
