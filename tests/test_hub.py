"""The hub end to end with a mocked TPU: Hub.infer, the HTTP API, deny patterns, resumable jobs, metrics."""
import asyncio
import base64
import json
import os
import re

import numpy as np
import pytest
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer

from conftest import FakeInterp, jpeg_bytes
from coral_hub import config, server
from coral_hub.tpu import TPUExecutor

# name -> (canned model outputs, input tensor details, output tensor details, (h, w))
N = 84
FAKES = {
    "cls": ([np.array([[0, 0, 255, 51, 0]], np.uint8)],
            {"index": 0, "dtype": np.uint8, "shape": [1, 224, 224, 3], "quantization": (1 / 128, 128)},
            [{"index": 0, "shape": [1, 5], "quantization": (1 / 255, 0)}], (224, 224)),
    "yolo": ([np.full((1, N, 3), -10.0, np.float32), np.zeros((1, N, 64), np.float32)],
             {"index": 0, "dtype": np.uint8, "shape": [1, 64, 64, 3], "quantization": (1 / 128, 128)},
             [{"index": 0, "shape": [1, N, 3], "quantization": (0.0, 0)}, {"index": 1, "shape": [1, N, 64], "quantization": (0.0, 0)}], (64, 64)),
    "clipx": ([np.array([[10, 0, 0, 0]], np.int8)],
              {"index": 0, "dtype": np.int8, "shape": [1, 224, 224, 3], "quantization": (0.05, 0)},
              [{"index": 0, "shape": [1, 4], "quantization": (0.1, 0)}], (224, 224)),
    "ssd": ([np.array([[[0.1, 0.2, 0.5, 0.6], [0, 0, 1, 1], [0, 0, 0.2, 0.2]]], np.float32), np.array([[0, 2, 1]], np.float32),
             np.array([[0.9, 0.4, 0.7]], np.float32), np.array([3], np.float32)],
            {"index": 0, "dtype": np.uint8, "shape": [1, 320, 320, 3], "quantization": (1 / 128, 128)},
            [{"index": i, "shape": s, "quantization": (0.0, 0)} for i, s in enumerate([[1, 3, 4], [1, 3], [1, 3], [1]])], (320, 320)),
}


@pytest.fixture
def hub(models_dir, monkeypatch):
    for f in ("cls_quant_edgetpu.tflite", "yolo_edgetpu.tflite", "clipx_edgetpu.tflite", "ssd_quant_postprocess_edgetpu.tflite"):
        (models_dir / f).write_bytes(b"\0" * 2048)
    (models_dir / "models.json").write_text(json.dumps({
        "cls": {"labels": None}, "yolo": {"task": "detect_yolo", "labels": None},
        "clipx": {"task": "embed", "prep": "clip"}, "ssd": {"labels": None}}))
    (models_dir / "text").mkdir()
    np.savez(models_dir / "text" / "t.npz", embs=np.array([[1, 0, 0, 0], [7, 7, 0, 0]], np.float32), labels=np.array(["a", "c"]))

    def fake_load(self, name):
        spec = self.specs[name]
        if spec.interp is None:
            outs, inp, outd, (h, w) = FAKES[name]
            spec.interp, spec.inp, spec.outs, spec.h, spec.w, spec.load_ms = FakeInterp(outs, name=name), inp, outd, h, w, 0.0
        return spec
    monkeypatch.setattr(TPUExecutor, "ensure_loaded", fake_load)
    h = server.Hub()
    yield h
    h.tpu.stop = True


def run(coro):
    return asyncio.run(coro)


def test_discover_finds_models_and_tasks(hub):
    assert {n: s.task for n, s in hub.specs.items()} == {"cls": "classify", "yolo": "detect_yolo", "clipx": "embed", "ssd": "detect"}
    assert hub.specs["yolo"].letterbox and not hub.specs["ssd"].letterbox and hub.specs["clipx"].prep == "clip"


def test_infer_classifier_from_jpeg_bytes(hub):
    r = run(hub.infer("cls", jpeg_bytes((300, 200)), "interactive", 5, 0.3))
    assert [(l["id"], l["score"]) for l in r["labels"]] == [(2, 1.0), (3, 0.2)]
    assert r["image"] == [300, 200] and r["tpu_ms"] >= 0 and "prep_ms" in r


def test_infer_ssd_boxes_in_source_pixels(hub):
    r = run(hub.infer("ssd", jpeg_bytes((200, 100)), "realtime", 5, 0.5))
    assert [(o["id"], o["box"]) for o in r["objects"]] == [(0, [40, 10, 120, 50]), (1, [0, 0, 40, 20])]


def test_infer_yolo_letterboxes_by_default_and_stretches_on_request(hub):
    run(hub.infer("yolo", jpeg_bytes((200, 100)), "interactive"))
    t = hub.specs["yolo"].interp.last_input
    assert t.shape == (1, 64, 64, 3) and t[0, 10, 10, 0] != 114 and t[0, 50, 10, 0] == 114     # aspect kept, padding below
    run(hub.infer("yolo", jpeg_bytes((200, 100)), "interactive", fit="stretch"))
    assert hub.specs["yolo"].interp.last_input[0, 50, 10, 0] != 114                            # whole frame stretched


def test_infer_clip_embedding_with_textset(hub):
    r = run(hub.infer("clipx", jpeg_bytes((300, 200)), "interactive", 2, 0.3, textset="t"))
    assert r["dims"] == 4 and r["labels"][0]["label"] == "a" and r["labels"][1]["label"] == "c"
    assert hub.specs["clipx"].interp.last_input.shape == (1, 224, 224, 3)
    assert hub.specs["clipx"].interp.last_input.dtype == np.int8


def test_infer_tiles_run_the_frame_plus_crops(hub):
    r = run(hub.infer("ssd", jpeg_bytes((640, 480)), "interactive", 5, 0.5, tiles=[2, 2]))
    assert r["tiles"] == [2, 2] and r["task"] == "detect"
    assert hub.tpu.stats.total == 5                                                            # 1 full frame + 4 crops
    assert all(len(o["box"]) == 4 for o in r["objects"])


def test_unknown_model_is_404(hub):
    from aiohttp import web
    with pytest.raises(web.HTTPNotFound):
        run(hub.infer("nope", jpeg_bytes((10, 10))))


def test_deny_patterns_refuse_paths(hub, monkeypatch, tmp_path):
    monkeypatch.setattr(server, "DENY", [re.compile(r"private_[0-9]+"), re.compile(r"\.secret/")])
    p = tmp_path / "private_42.jpg"
    p.write_bytes(jpeg_bytes((10, 10)))
    with pytest.raises(PermissionError, match="CORAL_DENY_PATTERNS"):
        run(hub.infer("cls", str(p)))
    ok = tmp_path / "fine.jpg"
    ok.write_bytes(jpeg_bytes((10, 10)))
    assert "labels" in run(hub.infer("cls", str(ok)))


def test_deny_patterns_default_empty():
    assert config.DENY_PATTERNS == [] and server.DENY == []


def test_job_skips_denied_and_non_image_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "DENY", [re.compile("private")])
    (tmp_path / "private").mkdir()
    paths = [str(tmp_path / n) for n in ("x.jpg", "private/y.jpg", "notes.txt", "Z.PNG", "x.jpg")] + ["/etc/outside.jpg"]
    got = server.Job._paths({"paths": paths})
    assert [os.path.basename(p) for p in got] == ["x.jpg", "Z.PNG"]       # denied, non-image, duplicate and out-of-root paths dropped


async def with_client(hub, fn):
    async with TestClient(TestServer(server.make_app(hub))) as c:
        return await fn(c)


def test_http_health_models_stats_metrics(hub):
    async def go(c):
        assert (await (await c.get("/v1/health")).json())["models"] == 4
        assert {m["name"] for m in await (await c.get("/v1/models")).json()} == {"cls", "yolo", "clipx", "ssd"}
        await c.post("/v1/infer", json={"model": "cls", "image_b64": base64.b64encode(jpeg_bytes((50, 50))).decode()})
        s = await (await c.get("/v1/stats")).json()
        assert s["inferences"] == 1 and s["throttle_state"] == "off" and set(s["queued"]) == {"realtime", "interactive", "batch", "background"}
        text = await (await c.get("/metrics")).text()
        assert "coral_inferences_total 1" in text and 'coral_queue_depth{lane="realtime"} 0' in text and 'coral_model_inferences_total{model="cls"} 1' in text
    run(with_client(hub, go))


def test_http_infer_errors_and_deny(hub, monkeypatch, tmp_path):
    monkeypatch.setattr(server, "DENY", [re.compile("blocked")])

    async def go(c):
        assert (await c.post("/v1/infer", json={"model": "cls"})).status == 400
        r = await c.post("/v1/infer", json={"model": "cls", "path": "/data/blocked/a.jpg"})
        assert r.status == 403 and "CORAL_DENY_PATTERNS" in (await r.json())["error"]
        assert (await c.post("/v1/infer", json={"model": "cls", "path": str(tmp_path / "missing.jpg")})).status == 400
        assert (await c.post("/v1/infer", json={"model": "nope", "path": str(tmp_path / "x.jpg")})).status == 404
    run(with_client(hub, go))


def test_http_deepstack_endpoint_maps_detections(hub, monkeypatch):
    monkeypatch.setattr(config, "DETECTOR", "ssd")

    async def go(c):
        f = FormData()
        f.add_field("image", jpeg_bytes((200, 100)), filename="a.jpg", content_type="image/jpeg")
        f.add_field("min_confidence", "0.5")
        d = await (await c.post("/v1/vision/detection", data=f)).json()
        assert d["success"] is True and d["duration"] >= 0
        assert d["predictions"][0] == {"label": "0", "confidence": 0.9, "x_min": 40, "y_min": 10, "x_max": 120, "y_max": 50}
        assert (await c.post("/v1/vision/detection", json={})).status == 400                   # multipart image required
    run(with_client(hub, go))


def test_http_multipart_infer_with_priority_and_textset(hub):
    async def go(c):
        f = FormData()
        f.add_field("image", jpeg_bytes((300, 200)), filename="a.jpg", content_type="image/jpeg")
        f.add_field("model", "clipx")
        f.add_field("textset", "t")
        f.add_field("priority", "background")
        d = await (await c.post("/v1/infer", data=f)).json()
        assert d["labels"][0]["label"] == "a"
    run(with_client(hub, go))


def test_job_runs_and_resumes_without_redoing_work(hub, tmp_path):
    imgs = []
    for i in range(3):
        p = tmp_path / f"i{i}.jpg"
        p.write_bytes(jpeg_bytes((40, 40), color=(i * 50, 0, 0)))
        imgs.append(str(p))

    async def wait_done(c, jid):
        for _ in range(200):
            st = await (await c.get(f"/v1/jobs/{jid}")).json()
            if st["state"] in ("done", "cancelled"):
                return st
            await asyncio.sleep(0.05)
        raise AssertionError("job did not finish")

    async def go(c):
        body = {"id": "j1", "models": ["cls"], "paths": imgs, "priority": "batch"}
        assert (await c.post("/v1/jobs", json=body)).status == 202
        st = await wait_done(c, "j1")
        assert st["total"] == 3 and st["done"] == 3 and st["errors"] == 0 and st["skipped_already_done"] == 0
        lines = [json.loads(l) for l in open(st["results"], encoding="utf-8")]
        assert sorted(l["path"] for l in lines) == sorted(os.path.realpath(i) for i in imgs)
        before = hub.tpu.stats.total
        hub.jobs.clear()
        await c.post("/v1/jobs", json=body)                    # same id again: everything is already in results.jsonl
        st = await wait_done(c, "j1")
        assert st["skipped_already_done"] == 3 and hub.tpu.stats.total == before
        assert (await c.get("/v1/jobs/none")).status == 404
        assert len(await (await c.get("/v1/jobs")).json()) == 1
    run(with_client(hub, go))


def test_bench_reports_numbers(hub):
    async def go(c):
        d = await (await c.post("/v1/bench", json={"models": ["cls"], "seconds": 0.05})).json()
        assert d["cls"]["runs"] >= 1 and d["cls"]["fps_queue_full"] > 0 and d["cls"]["input"] == [224, 224]
    run(with_client(hub, go))


def test_cli_builds_requests(monkeypatch, capsys):
    from coral_hub import cli
    seen = []
    monkeypatch.setattr(cli, "call", lambda m, u, b=None: seen.append((m, u, b)) or {"ok": 1})
    cli.main(["infer", "a,b", "/x.jpg", "--priority", "batch", "--top-k", "3"])
    cli.main(["job", "submit", "a", "--glob", "/d/*.jpg"])
    cli.main(["job", "cancel", "j9"])
    cli.main(["stats"])
    assert seen[0] == ("POST", "/v1/infer", {"models": ["a", "b"], "path": "/x.jpg", "priority": "batch", "top_k": 3, "threshold": 0.3})
    assert seen[1][1] == "/v1/jobs" and seen[1][2]["glob"] == "/d/*.jpg" and seen[1][2]["priority"] == "batch"
    assert seen[2] == ("DELETE", "/v1/jobs/j9", None) and seen[3] == ("GET", "/v1/stats", None)


# ---------------------------------------------------------------- heads and return_vector (0.1.4)
def head_b64(model="clipx", gate=None, W=None):
    import io
    buf = io.BytesIO()
    W = np.array([[5, -5], [0, 0], [0, 0], [0, 0]], np.float32) if W is None else W
    np.savez(buf, W=W, b=np.zeros(2, np.float32), T=np.float32(1), classes=np.array(["left", "right"]), multi=np.int8(0),
             model=np.array(model), gate=np.array(json.dumps({"pass": True} if gate is None else gate)))
    return base64.b64encode(buf.getvalue()).decode()


def test_infer_applies_heads_to_the_vector_and_can_drop_or_pack_it(hub, heads_dir):
    from coral_hub import heads
    heads.put("lr", "v1", head_b64())
    r = run(hub.infer("clipx", jpeg_bytes((300, 200)), "interactive", 2, 0.3, heads=["lr"]))
    assert r["heads"]["lr"]["label"] == "left" and r["heads"]["lr"]["ver"] == "v1" and len(r["vector"]) == 4
    r = run(hub.infer("clipx", jpeg_bytes((300, 200)), "interactive", 2, 0.3, heads=["lr"], return_vector="none"))
    assert "vector" not in r and "vector_f16b64" not in r and r["heads"]["lr"]["label"] == "left"
    r = run(hub.infer("clipx", jpeg_bytes((300, 200)), "interactive", 2, 0.3, return_vector="f16b64"))
    v = np.frombuffer(base64.b64decode(r["vector_f16b64"]), np.float16)
    assert "vector" not in r and v.shape == (4,) and abs(float(v[0]) - 1.0) < 1e-2


def test_heads_are_ignored_for_non_embedding_models(hub, heads_dir):
    r = run(hub.infer("cls", jpeg_bytes((50, 50)), "interactive", heads=["lr"]))
    assert "heads" not in r and "labels" in r


def test_http_heads_lifecycle(hub, heads_dir):
    async def go(c):
        assert await (await c.get("/v1/heads")).json() == []
        r = await c.put("/v1/heads/lr", json={"ver": "v1", "npz_b64": head_b64(gate={"pass": False})})
        assert r.status == 403 and "gate" in (await r.json())["error"]
        assert (await c.put("/v1/heads/lr", json={"ver": "v1", "npz_b64": "!!!"})).status == 400
        r = await c.put("/v1/heads/lr", json={"ver": "v1", "npz_b64": head_b64()})
        assert r.status == 200 and (await r.json())["classes"] == ["left", "right"]
        await c.put("/v1/heads/lr", json={"ver": "v2", "npz_b64": head_b64(W=-np.array([[5, -5], [0, 0], [0, 0], [0, 0]], np.float32))})
        img = base64.b64encode(jpeg_bytes((300, 200))).decode()
        body = {"model": "clipx", "image_b64": img, "heads": "lr"}                # a comma-separated string is accepted
        assert (await (await c.post("/v1/infer", json=body)).json())["heads"]["lr"]["label"] == "right"       # v2 is live
        assert (await (await c.post("/v1/heads/lr/rollback")).json())["ver"] == "v1"
        assert (await (await c.post("/v1/infer", json=body)).json())["heads"]["lr"]["label"] == "left"
        assert (await c.post("/v1/heads/lr/rollback")).status == 400               # nothing older
        listed = await (await c.get("/v1/heads")).json()
        assert listed[0]["name"] == "lr" and listed[0]["ver"] == "v1" and listed[0]["gate"] == {"pass": True}
        r = await c.post("/v1/infer", json={**body, "heads": "missing"})
        assert r.status == 400                                                       # unknown head: a client error, not a crash
        r = await c.post("/v1/infer", json={**body, "heads": "lr", "model": "clipx", "return_vector": "f16b64"})
        assert "vector_f16b64" in await r.json()
    run(with_client(hub, go))
