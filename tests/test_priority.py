"""Scheduling: urgent lanes first, same-model runs kept together, oldest-waiting model next, errors do not stop the thread."""
import threading

import numpy as np
import pytest

from conftest import FakeInterp, fake_spec
from coral_hub import config


def _blocked_executor(executor_factory, names, log, **kw):
    """An executor whose first request ('blocker') is held inside invoke() so the test can queue everything else."""
    gate, entered = threading.Event(), threading.Event()
    specs = {"blocker": fake_spec(FakeInterp(log=log, name="blocker", gate=gate, entered=entered))}
    for n in names:
        specs[n] = fake_spec(FakeInterp(log=log, name=n, **kw))
    ex = executor_factory(specs)
    first = ex.submit("blocker", np.zeros(1, np.uint8), "background")
    assert entered.wait(5)
    return ex, gate, first


def test_lanes_served_most_urgent_first(executor_factory):
    log = []
    ex, gate, first = _blocked_executor(executor_factory, ["bg", "batch", "ia", "rt"], log)
    futs = [ex.submit("bg", np.zeros(1, np.uint8), "background"),
            ex.submit("batch", np.zeros(1, np.uint8), "batch"),
            ex.submit("ia", np.zeros(1, np.uint8), "interactive"),
            ex.submit("rt", np.zeros(1, np.uint8), "realtime")]
    assert ex.queues() == {"realtime": 1, "interactive": 1, "batch": 1, "background": 1}   # the running blocker is not queued
    gate.set()
    for f in [first] + futs:
        f.result(5)
    assert log == ["blocker", "rt", "ia", "batch", "bg"]


def test_priority_accepts_ints_and_clamps(executor_factory):
    log = []
    ex, gate, first = _blocked_executor(executor_factory, ["a", "b"], log)
    fb = ex.submit("b", np.zeros(1, np.uint8), 99)     # clamps to background
    fa = ex.submit("a", np.zeros(1, np.uint8), -5)     # clamps to realtime
    gate.set()
    for f in (first, fa, fb):
        f.result(5)
    assert log == ["blocker", "a", "b"]


def test_model_affinity_then_oldest_waiting(executor_factory, monkeypatch):
    monkeypatch.setattr(config, "AFFINITY", 2)
    log = []
    ex, gate, first = _blocked_executor(executor_factory, ["a", "b", "c"], log)
    z = np.zeros(1, np.uint8)
    futs = [ex.submit("c", z, "interactive")]
    futs += [ex.submit("a", z, "background"), ex.submit("b", z, "background"), ex.submit("a", z, "background"),
             ex.submit("a", z, "background")]
    gate.set()
    for f in [first] + futs:
        f.result(5)
    # c is urgent; then a (oldest) runs 2 in a row (the affinity cap), then b has waited longest, then the last a.
    assert log == ["blocker", "c", "a", "a", "b", "a"]
    assert ex.stats.swaps == 4      # blocker>c, c>a, a>b, b>a


def test_load_only_request_returns_without_running(executor_factory):
    log = []
    ex = executor_factory({"m": fake_spec(FakeInterp(log=log, name="m"))})
    out, ms = ex.submit("m", None, "interactive").result(5)
    assert out is None and ms == 0.0 and log == []


def test_failed_inference_reports_and_the_thread_keeps_serving(executor_factory):
    log = []
    ex = executor_factory({"bad": fake_spec(FakeInterp(log=log, name="bad", fail=True)),
                           "ok": fake_spec(FakeInterp(log=log, name="ok"))})
    with pytest.raises(RuntimeError, match="wedge"):
        ex.submit("bad", np.zeros(1, np.uint8), "realtime").result(5)
    ex.submit("ok", np.zeros(1, np.uint8), "realtime").result(5)
    assert log == ["ok"] and ex.stats.errors == 1


def test_stats_snapshot_counts_and_percentiles(executor_factory):
    ex = executor_factory({"m": fake_spec(FakeInterp(name="m"))})
    for _ in range(5):
        ex.submit("m", np.zeros(1, np.uint8), "interactive").result(5)
    s = ex.stats.snapshot(ex.queues())
    assert s["inferences"] == 5 and s["models"]["m"]["inferences"] == 5
    assert s["models"]["m"]["ms_p50"] is not None and s["errors"] == 0
