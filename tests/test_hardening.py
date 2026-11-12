"""Security and robustness: job-id and path traversal, path roots, symlinks, zip bombs, bad input -> 4xx, TCP face, file modes."""
import base64
import io
import json
import os
import re
import types
import zipfile

import numpy as np
import pytest

from conftest import jpeg_bytes
from coral_hub import config, models, server
from coral_hub import heads as H
from test_hub import hub, run, with_client            # noqa: F401  (the hub fixture builds a Hub on a mocked TPU)
from test_heads import CLASSES, npz


def b64(data):
    return base64.b64encode(data).decode()


# ---------------------------------------------------------------- job ids
BAD_IDS = ["../x", "..", "a/b", "a\\b", ".hidden", "-lead", "", "x" * 65, "a b", "..\\..\\evil", "id\x00", "ünï"]


@pytest.mark.parametrize("jid", [i for i in BAD_IDS if i])
def test_job_id_validator_rejects_traversal(jid):
    with pytest.raises(ValueError):
        server.Job.job_id({"id": jid})


def test_job_id_validator_accepts_good_ids_and_generates_one():
    for ok in ("a", "photos-2026", "A_b.c-1", "x" * 64):
        assert server.Job.job_id({"id": ok}) == ok
    assert server.JOB_ID.fullmatch(server.Job.job_id({}))
    with pytest.raises(ValueError):
        server.Job.job_id({"id": 12})


def test_http_job_with_traversal_id_is_400_and_creates_nothing(hub, tmp_path):
    img = tmp_path / "a.jpg"
    img.write_bytes(jpeg_bytes((20, 20)))

    async def go(c):
        for jid in ("../../escaped", "..", "a/b", "x" * 65, 5, ["a"], str(tmp_path / "abs_job")):    # last: an absolute id
            r = await c.post("/v1/jobs", json={"id": jid, "models": ["cls"], "paths": [str(img)]})
            assert r.status == 400, jid
        assert (await c.post("/v1/jobs", data=b"[1, 2]", headers={"Content-Type": "application/json"})).status == 400
        assert (await c.post("/v1/jobs", data=b"{nope", headers={"Content-Type": "application/json"})).status == 400
        assert (await c.post("/v1/jobs", json={"paths": []})).status == 400                     # no model
        assert (await c.post("/v1/jobs", json={"models": [5], "paths": []})).status == 400      # models must be names
        assert (await c.post("/v1/jobs", json={"models": "cls", "paths": [], "top_k": "x"})).status == 400
    run(with_client(hub, go))
    assert not (tmp_path.parent / "escaped").exists() and not (tmp_path / "abs_job").exists()
    jobs_dir = tmp_path / "jobs"
    assert not jobs_dir.exists() or all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", p.name) for p in jobs_dir.iterdir())


def test_running_job_id_gives_409(hub, tmp_path):
    hub.jobs["busy"] = types.SimpleNamespace(state="running", id="busy")

    async def go(c):
        r = await c.post("/v1/jobs", json={"id": "busy", "models": ["cls"], "paths": []})
        assert r.status == 409 and "still running" in (await r.json())["error"]
        hub.jobs["busy"].state = "done"
        assert (await c.post("/v1/jobs", json={"id": "busy", "models": ["cls"], "paths": []})).status == 202
    run(with_client(hub, go))


# ---------------------------------------------------------------- path roots
def test_check_path_roots_and_deny_on_realpath(tmp_path, monkeypatch):
    ok = tmp_path / "ok.jpg"
    ok.write_bytes(b"x")
    assert server.check_path(str(ok)) == os.path.realpath(ok)
    for bad in ("/etc/passwd", str(tmp_path / ".." / "outside.jpg"), "C:\\Windows\\win.ini"):
        with pytest.raises(PermissionError):
            server.check_path(bad)
    for bad in ("", None, 5, "a\x00b"):
        with pytest.raises(ValueError):
            server.check_path(bad)
    monkeypatch.setattr(server, "DENY", [re.compile("secret")])
    with pytest.raises(PermissionError, match="DENY_PATTERNS"):
        server.check_path(str(tmp_path / "secret_1.jpg"))


def test_empty_roots_allow_nothing_and_slash_allows_all(tmp_path, monkeypatch):
    f = tmp_path / "a.jpg"
    f.write_bytes(b"x")
    monkeypatch.setattr(config, "PATH_ROOTS", [])
    with pytest.raises(PermissionError):
        server.check_path(str(f))
    monkeypatch.setattr(config, "PATH_ROOTS", [os.path.abspath(os.sep)])
    assert server.check_path(str(f))


def _symlink(target, link):
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available here")


def test_symlink_cannot_lead_out_of_the_roots(tmp_path, monkeypatch):
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "x.jpg").write_bytes(b"x")
    _symlink(outside / "x.jpg", root / "link.jpg")
    _symlink(outside, root / "dir")
    monkeypatch.setattr(config, "PATH_ROOTS", [str(root)])
    for p in (root / "link.jpg", root / "dir" / "x.jpg"):
        with pytest.raises(PermissionError, match="outside"):
            server.check_path(str(p))
    assert server.Job._paths({"paths": [str(root / "link.jpg")]}) == []


def test_deny_pattern_is_matched_against_the_resolved_path(tmp_path, monkeypatch):
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "a.jpg").write_bytes(b"x")
    _symlink(tmp_path / "private" / "a.jpg", tmp_path / "innocent.jpg")
    monkeypatch.setattr(server, "DENY", [re.compile("private")])
    with pytest.raises(PermissionError, match="DENY_PATTERNS"):
        server.check_path(str(tmp_path / "innocent.jpg"))


def test_http_paths_outside_roots_are_403(hub, tmp_path):
    async def go(c):
        for p in ("/etc/passwd", str(tmp_path / ".." / "x.jpg")):
            r = await c.post("/v1/infer", json={"model": "cls", "path": p})
            assert r.status == 403 and "CORAL_PATH_ROOTS" in (await r.json())["error"]
        r = await c.post("/v1/jobs", json={"id": "g", "models": ["cls"], "glob": "/etc/**/*.jpg"})
        assert r.status == 403                                          # the tree is not even walked
        r = await c.post("/v1/jobs", json={"id": "l", "models": ["cls"], "list_file": "/etc/passwd"})
        assert r.status == 403
    run(with_client(hub, go))


def test_glob_and_list_file_inside_roots_work_and_filter_results(hub, tmp_path):
    for n in ("a.jpg", "b.png", "c.txt"):
        (tmp_path / n).write_bytes(jpeg_bytes((20, 20)))
    lst = tmp_path / "list.txt"
    lst.write_text("%s\n/etc/hostname.jpg\n" % (tmp_path / "a.jpg"))
    got = server.Job._paths({"glob": str(tmp_path / "*.*"), "list_file": str(lst)})
    assert sorted(os.path.basename(p) for p in got) == ["a.jpg", "b.png"]


# ---------------------------------------------------------------- priority, tiles, sizes, bad input
@pytest.mark.parametrize("p,want", [("realtime", 0), ("interactive", 1), ("batch", 2), ("background", 3), (0, 0), (3, 3), ("2", 2), (None, 1)])
def test_norm_priority_accepts_names_and_ints(p, want):
    assert server.norm_priority(p) == want


@pytest.mark.parametrize("p", ["urgent", 4, -1, "9", True, 1.5, [1], {"a": 1}, ""])
def test_norm_priority_rejects_the_rest(p):
    with pytest.raises(ValueError):
        server.norm_priority(p)


def test_bad_priority_is_400_over_http_and_integer_lanes_work(hub, tmp_path):
    img = base64.b64encode(jpeg_bytes((30, 30))).decode()

    async def go(c):
        for p in ("urgent", 7, True, [1]):
            assert (await c.post("/v1/infer", json={"model": "cls", "image_b64": img, "priority": p})).status == 400
        assert (await c.post("/v1/infer", json={"model": "cls", "image_b64": img, "priority": 0})).status == 200
        assert (await c.post("/v1/infer", json={"model": "cls", "image_b64": img, "priority": "3"})).status == 200
        assert (await c.post("/v1/jobs", json={"id": "p", "models": ["cls"], "paths": [], "priority": "nope"})).status == 400
    run(with_client(hub, go))
    # the same lane numbers drive the queue and the decode limiter: an int priority and its name behave alike
    assert server.norm_priority("realtime") == server.norm_priority(0) == 0


def test_priority_uses_one_lane_for_queue_and_decode_limiter(hub):
    seen = []
    orig = hub.tpu.submit
    hub.tpu.submit = lambda model, x, pri="interactive": (seen.append(pri), orig(model, x, pri))[1]
    run(hub.infer("cls", jpeg_bytes((30, 30)), 1))
    run(hub.infer("cls", jpeg_bytes((30, 30)), "background"))
    assert seen[-2:] == [1, 3]


def test_tiles_are_capped(hub):
    img = jpeg_bytes((320, 240))
    for bad in ([9, 9], [5, 1], [0, 2], "22", [2], [2, 2, 2], [1.5, "x"], {"a": 1}):
        with pytest.raises(ValueError):
            run(hub.infer("ssd", img, "interactive", 5, 0.5, tiles=bad))
    assert run(hub.infer("ssd", img, "interactive", 5, 0.5, tiles=[4, 4]))["tiles"] == [4, 4]


def test_oversized_images_are_refused_before_decoding(hub, monkeypatch):
    monkeypatch.setattr(config, "MAX_PIXELS", 5000)
    with pytest.raises(ValueError, match="too large"):
        run(hub.infer("cls", jpeg_bytes((100, 100))))
    assert "labels" in run(hub.infer("cls", jpeg_bytes((50, 50))))
    assert models.Image.MAX_IMAGE_PIXELS == 50_000_000


def test_bad_inputs_are_400_not_500(hub, monkeypatch, tmp_path):
    ok = base64.b64encode(jpeg_bytes((30, 30))).decode()
    monkeypatch.setattr(config, "MAX_PIXELS", 2000)
    monkeypatch.setattr(config, "DETECTOR", "ssd")

    async def go(c):
        post = lambda **kw: c.post("/v1/infer", **kw)
        hdr = {"Content-Type": "application/json"}
        assert (await post(data=b"{not json", headers=hdr)).status == 400
        assert (await post(data=b"[1]", headers=hdr)).status == 400
        assert (await post(json={"model": "cls", "image_b64": "!!!"})).status == 400
        assert (await post(json={"model": "cls", "image_b64": b64(b"not an image")})).status == 400
        assert (await post(json={"model": "cls", "image_b64": ok, "top_k": "many"})).status == 400
        assert (await post(json={"model": "cls", "image_b64": ok, "threshold": "x"})).status == 400
        assert (await post(json={"model": "cls", "image_b64": ok, "tiles": [9, 9]})).status == 400
        assert (await post(json={"model": "cls", "rgb_b64": b64(b"\0" * 10), "shape": [4, 4]})).status == 400
        assert (await post(json={"model": "cls", "rgb_b64": b64(b"\0" * 10), "shape": "big"})).status == 400
        assert (await post(json={"model": "cls", "image_b64": b64(jpeg_bytes((100, 100)))})).status == 400      # too many pixels
        assert (await post(json={"model": "nope", "image_b64": ok})).status == 404
        assert (await post(json={"model": "clipx", "image_b64": ok, "heads": "no_such_head"})).status == 400
        assert (await c.post("/v1/bench", data=b"{x", headers=hdr)).status == 400
        r = await c.post("/v1/vision/detection", data=b"{x", headers=hdr)                 # DeepStack keeps its own error shape
        assert r.status == 400 and (await r.json())["success"] is False
        f = __import__("aiohttp").FormData()
        f.add_field("image", b"not an image", filename="a.jpg", content_type="image/jpeg")
        r = await c.post("/v1/vision/detection", data=f)
        assert r.status == 400 and (await r.json())["success"] is False
        monkeypatch.setattr(config, "DETECTOR", "cls")                                      # a classifier has no boxes: still a 4xx
        f = __import__("aiohttp").FormData()
        f.add_field("image", jpeg_bytes((30, 30)), filename="a.jpg", content_type="image/jpeg")
        assert (await c.post("/v1/vision/detection", data=f)).status == 400
        assert (await c.get("/v1/jobs/..%2f..%2fetc")).status == 404
    run(with_client(hub, go))


# ---------------------------------------------------------------- the TCP face
def test_tcp_face_serves_only_health_and_deepstack(hub, monkeypatch):
    monkeypatch.setattr(config, "DETECTOR", "ssd")
    from aiohttp.test_utils import TestClient, TestServer

    async def go():
        async with TestClient(TestServer(server.make_app(hub, restricted=True))) as c:
            assert (await c.get("/v1/health")).status == 200
            for method, path in (("get", "/v1/models"), ("get", "/v1/stats"), ("get", "/metrics"), ("get", "/v1/heads"), ("get", "/v1/jobs"),
                                 ("post", "/v1/infer"), ("post", "/v1/jobs"), ("post", "/v1/bench"), ("put", "/v1/heads/x"),
                                 ("post", "/v1/heads/x/rollback")):
                assert (await getattr(c, method)(path)).status == 404, path
            f = __import__("aiohttp").FormData()
            f.add_field("image", jpeg_bytes((200, 100)), filename="a.jpg", content_type="image/jpeg")
            r = await c.post("/v1/vision/detection", data=f)
            assert r.status == 200 and (await r.json())["success"] is True
    run(go())


def test_full_app_has_all_routes_by_default(hub):
    paths = {r.resource.canonical for r in server.make_app(hub).router.routes() if r.resource}
    assert {"/v1/infer", "/v1/jobs", "/v1/heads", "/metrics"} <= paths
    assert {r.resource.canonical for r in server.make_app(hub, restricted=True).router.routes() if r.resource} == set(server.TCP_ROUTES)


# ---------------------------------------------------------------- heads: names, zip bombs
def test_head_name_traversal_is_refused_before_anything_is_written(heads_dir, tmp_path):
    good = npz(np.random.default_rng(1).normal(size=(8, 3)), [0, 0, 0], CLASSES, {"pass": True})
    for name in ("../evil", "..", "a/b", "a\\b", "", "x" * 65, "evil\x00"):
        with pytest.raises(ValueError):
            H.put(name, "v1", good)
    assert not heads_dir.exists() or list(heads_dir.iterdir()) == []
    assert not (tmp_path / "evil").exists()


def test_zip_bombs_are_refused_before_numpy_opens_them(heads_dir):
    def make(members, size=8):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for i in range(members):
                z.writestr("m%d.npy" % i, b"\0" * size)
        return b64(buf.getvalue())
    with pytest.raises(ValueError, match="too large"):
        H.put("bomb", "v1", make(17))                                  # too many members
    big = make(1, 65 * 2 ** 20)                                         # 65 MiB unpacked, a few dozen KB packed
    assert len(big) < 200_000
    with pytest.raises(ValueError, match="too large"):
        H.put("bomb", "v1", big)
    with pytest.raises(ValueError, match="not an npz"):
        H.put("bomb", "v1", b64(b"PK-not-really"))
    assert not heads_dir.exists() or list(heads_dir.iterdir()) == []


def test_http_head_upload_errors_are_400_and_gate_is_403(hub, heads_dir):
    good = npz(np.random.default_rng(1).normal(size=(4, 3)), [0, 0, 0], CLASSES, {"pass": False})

    async def go(c):
        assert (await c.put("/v1/heads/..%2fevil", json={"ver": "v1", "npz_b64": good})).status in (400, 404)
        assert (await c.put("/v1/heads/ok", json={"ver": "v1", "npz_b64": good})).status == 403
        assert (await c.put("/v1/heads/ok", json={"ver": "../v", "npz_b64": good})).status == 400
        assert (await c.put("/v1/heads/ok", data=b"nope", headers={"Content-Type": "application/json"})).status == 400
    run(with_client(hub, go))


# ---------------------------------------------------------------- file modes
@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_job_and_stats_files_are_not_world_readable(hub, tmp_path):
    p = tmp_path / "a.jpg"
    p.write_bytes(jpeg_bytes((20, 20)))

    async def go(c):
        await c.post("/v1/jobs", json={"id": "m", "models": ["cls"], "paths": [str(p)]})
        for _ in range(100):
            st = await (await c.get("/v1/jobs/m")).json()
            if st["state"] == "done":
                return st
            await __import__("asyncio").sleep(0.05)
    st = run(with_client(hub, go))
    for name in ("results.jsonl", "job.json", "status.json"):
        assert os.stat(os.path.join(config.JOBS, "m", name)).st_mode & 0o007 == 0
    f = tmp_path / "x.json"
    with server.open_private(str(f)) as fh:
        fh.write("{}")
    assert os.stat(f).st_mode & 0o007 == 0


# ---------------------------------------------------------------- second review (0.1.5): inputs the first pass missed
def test_client_supplied_bytes_field_never_names_a_file(hub, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DETECTOR", "ssd")
    img = tmp_path / "in_root.jpg"
    img.write_bytes(jpeg_bytes((64, 48)))
    from aiohttp import FormData
    from aiohttp.test_utils import TestClient, TestServer

    async def go():
        async with TestClient(TestServer(server.make_app(hub, restricted=True))) as c:     # the TCP face
            r = await c.post("/v1/vision/detection", json={"_bytes": str(img)})
            assert r.status == 400 and (await r.json())["success"] is False
            f = FormData()
            f.add_field("_bytes", str(img))
            f.add_field("pad", b"x", filename="pad.bin")          # a file part makes it multipart/form-data
            assert (await c.post("/v1/vision/detection", data=f)).status == 400
        async with TestClient(TestServer(server.make_app(hub))) as c:
            assert (await c.post("/v1/infer", json={"model": "cls", "_bytes": str(img)})).status == 400
    run(go())


def test_non_string_paths_and_bad_raw_shapes_are_400(hub):
    rgb = b64(b"\0" * 48)

    async def go(c):
        for p in (5, [1], {"a": 1}, True):
            assert (await c.post("/v1/infer", json={"model": "cls", "path": p})).status == 400, p
        for shape in ([100], [-1, 4], [0, 16], [4, 4, 3], [None, 4]):
            assert (await c.post("/v1/infer", json={"model": "cls", "rgb_b64": rgb, "shape": shape})).status == 400, shape
        assert (await c.post("/v1/infer", json={"model": "cls", "rgb_b64": rgb, "shape": [4, 4]})).status == 200
    run(with_client(hub, go))


def test_bench_seconds_and_models_are_validated(hub):
    async def go(c):
        for s in (0, -1, "nan", 61, "x"):
            assert (await c.post("/v1/bench", json={"models": ["cls"], "seconds": s})).status == 400, s
        assert (await c.post("/v1/bench", json={"models": "cls"})).status == 400
        r = await c.post("/v1/bench", json={"models": ["cls"], "seconds": 0.000001})
        assert r.status == 200 and (await r.json())["cls"]["runs"] >= 1
    run(with_client(hub, go))


def test_two_concurrent_submissions_of_one_job_id_give_one_409(hub, tmp_path, monkeypatch):
    import asyncio
    import time
    img = tmp_path / "a.jpg"
    img.write_bytes(jpeg_bytes((20, 20)))
    real = server.Job._paths

    def slow_paths(d):
        time.sleep(0.3)                                  # a slow glob keeps the first request inside its await
        return real(d)
    monkeypatch.setattr(server.Job, "_paths", staticmethod(slow_paths))

    async def go(c):
        rs = await asyncio.gather(*[c.post("/v1/jobs", json={"id": "dup", "models": ["cls"], "paths": [str(img)]}) for _ in range(2)])
        return sorted(r.status for r in rs)
    assert run(with_client(hub, go)) == [202, 409]
    assert not hub.starting


def test_rollback_refuses_a_pointer_with_a_bad_previous_version(heads_dir):
    H.put("light", "v1", npz(np.random.default_rng(1).normal(size=(8, 3)), [0, 0, 0], CLASSES, {"pass": True}))
    p = heads_dir / "light.json"
    ptr = json.loads(p.read_text())
    ptr["prev"] = "../../elsewhere"
    p.write_text(json.dumps(ptr))
    with pytest.raises(ValueError, match="no previous version"):
        H.rollback("light")
