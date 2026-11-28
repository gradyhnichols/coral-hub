"""coral-hub HTTP API on a unix socket (no network port unless CORAL_TCP is set).

Endpoints
  GET  /v1/health                     device state and version
  GET  /v1/models                     every compiled model the hub can serve
  POST /v1/infer                      one image through one or more models (JSON or multipart)
  POST /v1/vision/detection           DeepStack-style detection (what Frigate's "deepstack" detector calls)
  POST /v1/jobs | GET /v1/jobs[/id] | DELETE /v1/jobs/id    batch jobs over local files (resumable)
  POST /v1/bench                      speed of each model on this Coral (background priority)
  GET  /v1/stats | /metrics           live numbers (JSON | Prometheus text)
"""
import asyncio
import base64
import binascii
import concurrent.futures
import glob
import json
import os
import re
import time
import uuid

import numpy as np
from aiohttp import web

from . import __version__, config
from . import heads as H
from .models import (
    decode,
    discover,
    letterbox_rgb,
    load_clip,
    load_image,
    load_letterbox,
    load_rgb,
    merge_boxes,
    resize_rgb,
    tile_regions,
    to_input,
    zero_shot,
)
from .tpu import TPUExecutor

DENY = [re.compile(p) for p in config.DENY_PATTERNS]   # CORAL_DENY_PATTERNS: paths matching any of these are never read

JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
PRI_NAMES = ["realtime", "interactive", "batch", "background"]
TCP_ROUTES = ("/v1/health", "/v1/vision/detection")      # all that the TCP listener serves unless CORAL_TCP_FULL=1


def norm_priority(p, default="interactive"):
    """Lane number 0-3 from a name or an int (form fields arrive as strings); anything else is a client error."""
    if p is None:
        p = default
    if isinstance(p, str):
        if p in config.PRIORITIES:
            return config.PRIORITIES[p]
        if p.isdigit():
            p = int(p)
    if isinstance(p, int) and not isinstance(p, bool) and 0 <= p <= 3:
        return p
    raise ValueError("bad priority (realtime, interactive, batch, background, or 0-3)")


def _under(rp, root):
    try:
        return os.path.commonpath([os.path.normcase(rp), os.path.normcase(root)]) == os.path.normcase(root)
    except ValueError:                                    # different drives
        return False


def check_path(p):
    """Resolve symlinks, then refuse a path that matches the deny patterns (given text or resolved) or lies outside
    CORAL_PATH_ROOTS. Returns the resolved path, which is what must be opened. This assumes the roots are writable only by
    trusted users: someone who can write inside a root could still swap a directory for a link between check and open."""
    if not isinstance(p, str) or not p or "\0" in p:
        raise ValueError("bad path")
    rp = os.path.realpath(p)
    if any(h.search(p) or h.search(rp) for h in DENY):
        raise PermissionError("path matches CORAL_DENY_PATTERNS")
    if not any(_under(rp, os.path.realpath(r)) for r in config.PATH_ROOTS):
        raise PermissionError("path is outside CORAL_PATH_ROOTS")
    return rp


def glob_base(pattern):
    """The literal directory part of a glob pattern (everything before the first wildcard)."""
    mt = re.search(r"[*?\[]", pattern)
    return pattern[:mt.start()] if mt else pattern


def parse_tiles(t):
    if not isinstance(t, (list, tuple)) or len(t) != 2:
        raise ValueError("tiles must be [cols, rows]")
    cols, rows = int(t[0]), int(t[1])
    if not (1 <= cols <= config.MAX_TILES and 1 <= rows <= config.MAX_TILES):
        raise ValueError("tiles: at most %d x %d" % (config.MAX_TILES, config.MAX_TILES))
    return [cols, rows]


def open_private(path, mode="w"):
    """Text file readable by the owner and group only (results and stats can contain file names)."""
    return open(path, mode, encoding="utf-8", opener=lambda p, fl: os.open(p, fl, 0o640))


class Limiter:
    """A resizable semaphore: how many CPU decode threads a class of work may use right now."""

    def __init__(self, n):
        self.n, self.active, self.cv = n, 0, asyncio.Condition()

    async def __aenter__(self):
        async with self.cv:
            await self.cv.wait_for(lambda: self.active < self.n)
            self.active += 1

    async def __aexit__(self, *a):
        async with self.cv:
            self.active -= 1
            self.cv.notify_all()

    async def resize(self, n):
        async with self.cv:
            self.n = n
            self.cv.notify_all()


class Job:
    @staticmethod
    def job_id(d):
        """The job id: generated, or the caller's (letters, digits, _ . -; at most 64; must start with a letter or digit)."""
        jid = d.get("id") or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        if not isinstance(jid, str) or not JOB_ID.fullmatch(jid):
            raise ValueError("bad job id")
        return jid

    def __init__(self, hub, d, paths=None):
        self.hub = hub
        self.id = self.job_id(d)
        self.dir = os.path.join(config.JOBS, self.id)
        if not _under(os.path.realpath(self.dir), os.path.realpath(config.JOBS)):
            raise ValueError("bad job id")
        self.spec = d
        self.models = d["models"] if isinstance(d.get("models"), list) else [d.get("models") or d["model"]]
        if not self.models or not all(isinstance(x, str) for x in self.models):
            raise ValueError("models must be names")
        self.priority = norm_priority(d.get("priority"), "batch")
        self.top_k, self.threshold = int(d.get("top_k", 5)), float(d.get("threshold", 0.3))
        self.paths = self._paths(d) if paths is None else paths
        os.makedirs(self.dir, exist_ok=True)
        self.total = len(self.paths) * len(self.models)
        self.done = self.errors = self.skipped = 0
        self.state, self.t0, self.t1 = "queued", time.time(), None
        self.task = None
        with open_private(os.path.join(self.dir, "job.json")) as f:
            json.dump({**d, "id": self.id, "total": self.total}, f, indent=1)

    @staticmethod
    def _paths(d):
        """Image paths of a job, resolved and checked: inside CORAL_PATH_ROOTS, not denied, an image extension."""
        ps = list(d.get("paths") or [])
        if d.get("list_file"):
            with open(check_path(d["list_file"]), encoding="utf-8") as f:
                ps += [l.strip() for l in f if l.strip()]
        if d.get("glob"):
            check_path(glob_base(d["glob"]))                 # do not even walk a tree outside the roots
            ps += sorted(glob.glob(d["glob"], recursive=True))
        ext = tuple(d.get("extensions", [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"]))
        out = []
        for p in dict.fromkeys(ps):
            if not (isinstance(p, str) and p.lower().endswith(ext)):
                continue
            try:
                out.append(check_path(p))
            except (PermissionError, ValueError):
                continue
        return list(dict.fromkeys(out))

    def status(self):
        el = (self.t1 or time.time()) - self.t0
        return {"id": self.id, "state": self.state, "models": self.models, "priority": PRI_NAMES[self.priority], "total": self.total,
                "done": self.done, "errors": self.errors, "skipped_already_done": self.skipped,
                "per_s": round(self.done / el, 2) if el > 0 else None, "elapsed_s": round(el), "results": os.path.join(self.dir, "results.jsonl")}

    async def run(self):
        self.state = "running"
        out = os.path.join(self.dir, "results.jsonl")
        seen = set()
        if os.path.exists(out):
            with open(out, encoding="utf-8") as rf:
                for line in rf:
                    try:
                        r = json.loads(line)
                        seen.add((r["path"], r["model"]))
                    except Exception:
                        pass
        f = open_private(out, "a")
        sem = asyncio.Semaphore(2 * config.PREP_WORKERS + 4)

        async def one(path, model):
            try:
                res = await self.hub.infer(model, path, self.priority, self.top_k, self.threshold)
                line = {"path": path, **res}
            except Exception as e:
                self.errors += 1
                line = {"path": path, "model": model, "error": f"{type(e).__name__}: {str(e)[:200]}"}
            f.write(json.dumps(line) + "\n")
            self.done += 1
            sem.release()

        tasks = []
        try:
            for model in self.models:          # model-major order: long same-model runs keep weights on the chip
                for p in self.paths:
                    if (p, model) in seen:
                        self.skipped += 1
                        self.done += 1
                        continue
                    await sem.acquire()
                    tasks.append(asyncio.create_task(one(p, model)))
            await asyncio.gather(*tasks)
            self.state = "done"
        except asyncio.CancelledError:
            self.state = "cancelled"
            for t in tasks:
                t.cancel()
        finally:
            self.t1 = time.time()
            f.close()
            with open_private(os.path.join(self.dir, "status.json")) as sf:
                json.dump(self.status(), sf, indent=1)


class Hub:
    def __init__(self):
        self.specs = discover()
        self.tpu = TPUExecutor(self.specs)
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=config.PREP_WORKERS + config.PREP_LIVE, thread_name_prefix="prep")
        self.live = Limiter(config.PREP_LIVE)
        self.bulk = Limiter(config.PREP_WORKERS)
        self.throttle = "off"
        self.jobs = {}
        self.starting = set()                          # job ids between validation and registration (see job_new)

    async def ready(self, model, priority="interactive"):
        if model not in self.specs:
            raise web.HTTPNotFound(text=json.dumps({"error": f"unknown model {model}"}), content_type="application/json")
        spec = self.specs[model]
        if spec.interp is None:
            await asyncio.wrap_future(self.tpu.submit(model, None, priority))
        return spec

    async def infer(self, model, src, priority="interactive", top_k=5, threshold=0.3, tiles=None, fit=None, textset=None,
                    heads=None, return_vector=None):
        """fit: None = the model's natural fit (YOLO letterbox, SSD stretch), or 'letterbox' / 'stretch' to compare.
        textset (v0.1.3): for CLIP-space embedders, also return the top_k labels of models/text/<textset>.npz.
        heads (v0.1.4): trained heads applied to the vector; return_vector: None (JSON floats), 'f16b64' or 'none'."""
        priority = norm_priority(priority)
        if isinstance(src, str):
            src = check_path(src)                      # realpath; inside CORAL_PATH_ROOTS; not denied
        elif not (isinstance(src, (bytes, bytearray)) or (isinstance(src, tuple) and len(src) == 3 and src[0] == "rgb")):
            raise ValueError("bad image: give a path, image bytes or raw RGB")    # e.g. a number or a list as "path"
        if tiles:
            tiles = parse_tiles(tiles)
        spec = await self.ready(model, priority)
        lb = spec.letterbox if not fit else fit == "letterbox"
        if tiles and spec.task in ("detect", "detect_yolo"):
            return await self.infer_tiled(spec, src, priority, threshold, tiles, lb=lb)
        lim = self.live if priority <= 1 else self.bulk
        loop = asyncio.get_running_loop()
        t0 = time.monotonic()
        sc = None
        async with lim:
            if spec.prep == "clip":
                arr, orig = await loop.run_in_executor(self.pool, load_clip, src, spec.w)
            elif lb:
                arr, orig, sc = await loop.run_in_executor(self.pool, load_letterbox, src, (spec.w, spec.h))
            else:
                arr, orig = await loop.run_in_executor(self.pool, load_image, src, (spec.w, spec.h))
        x = to_input(spec, arr)
        t1 = time.monotonic()
        outs, tpu_ms = await asyncio.wrap_future(self.tpu.submit(model, x, priority))
        res = decode(spec, outs, orig, top_k, threshold, sc)
        if textset and spec.task == "embed":
            res["labels"] = zero_shot(res["vector"], textset, top_k)
        if heads and spec.task == "embed":
            res["heads"] = {n: H.apply(res["vector"], n, model, top_k) for n in heads}
        if spec.task == "embed" and return_vector in ("f16b64", "none"):
            v = res.pop("vector")
            if return_vector == "f16b64":
                res["vector_f16b64"] = base64.b64encode(np.asarray(v, np.float16).tobytes()).decode("ascii")
        res.update({"model": model, "task": spec.task, "image": list(orig), "tpu_ms": round(tpu_ms, 2),
                    "prep_ms": round((t1 - t0) * 1000, 1), "total_ms": round((time.monotonic() - t0) * 1000, 1)})
        return res

    async def infer_tiled(self, spec, src, priority, threshold, tiles, overlap=0.2, lb=None):
        """Small objects: the detector sees the full frame plus a cols x rows grid of overlapping crops (each at the
        model's own input size, so distant cars get 2x the pixels); boxes map back to the frame and duplicates merge."""
        cols, rows = max(1, int(tiles[0])), max(1, int(tiles[1]))
        lim = self.live if priority <= 1 else self.bulk
        loop = asyncio.get_running_loop()
        t0 = time.monotonic()
        async with lim:
            full, (W, H) = await loop.run_in_executor(self.pool, load_rgb, src)
        objs, tpu_ms = [], 0.0
        for (x0, y0, x1, y1) in [(0, 0, W, H), *tile_regions(W, H, cols, rows, overlap)]:
            crop, sc = full[y0:y1, x0:x1], None
            if (spec.letterbox if lb is None else lb):
                arr, sc = await loop.run_in_executor(self.pool, letterbox_rgb, crop, (spec.w, spec.h))
            else:
                arr = await loop.run_in_executor(self.pool, resize_rgb, crop, (spec.w, spec.h))
            outs, ms = await asyncio.wrap_future(self.tpu.submit(spec.name, to_input(spec, arr), priority))
            tpu_ms += ms
            for o in decode(spec, outs, (x1 - x0, y1 - y0), 5, threshold, sc)["objects"]:
                b = o.pop("box")
                o.pop("box_norm", None)
                o["box"] = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
                objs.append(o)
        return {"objects": merge_boxes(objs), "model": spec.name, "task": "detect", "image": [W, H], "tiles": [cols, rows],
                "tpu_ms": round(tpu_ms, 2), "total_ms": round((time.monotonic() - t0) * 1000, 1)}

    async def bench(self, models, seconds=2.0):
        out = {}
        for m in models:
            spec = await self.ready(m, "background")
            shape = tuple(int(s) for s in spec.inp["shape"])
            x = np.random.randint(0, 256, size=shape, dtype=np.uint8) if spec.inp["dtype"] == np.uint8 \
                else np.random.randint(-128, 128, size=shape, dtype=np.int8)
            _, first = await asyncio.wrap_future(self.tpu.submit(m, x, "background"))
            lat, t_end = [], time.monotonic() + seconds
            while (time.monotonic() < t_end or not lat) and len(lat) < 2000:      # at least one timed run
                _, ms = await asyncio.wrap_future(self.tpu.submit(m, x, "background"))
                lat.append(ms)
            t = time.monotonic()                       # throughput with the queue kept full
            futs = [self.tpu.submit(m, x, "background") for _ in range(max(10, len(lat)))]
            await asyncio.gather(*[asyncio.wrap_future(f) for f in futs])
            fps = len(futs) / (time.monotonic() - t)
            lat.sort()
            out[m] = {"task": spec.task, "input": [spec.h, spec.w], "size_kb": spec.describe()["size_kb"], "load_ms": round(spec.load_ms or 0, 1),
                      "first_ms": round(first, 2), "ms_mean": round(sum(lat) / len(lat), 2), "ms_p50": round(lat[len(lat) // 2], 2),
                      "ms_p99": round(lat[min(len(lat) - 1, int(.99 * len(lat)))], 2), "fps_queue_full": round(fps, 1), "runs": len(lat)}
        return out

    def stats(self):
        s = self.tpu.stats.snapshot(self.tpu.queues())
        s.update({"version": __version__, "device": self.tpu.device, "throttle_state": self.throttle,
                  "cpu_decode_threads_batch": self.bulk.n, "loaded_models": [m for m, sp in self.specs.items() if sp.interp is not None],
                  "jobs": {i: {"state": j.state, "done": j.done, "total": j.total} for i, j in self.jobs.items()}, "t": time.strftime("%F %T")})
        return s

    async def governor(self):
        """Every 5 s: follow the optional throttle file for batch decode threads and write the stats file."""
        while True:
            try:
                th = "off"
                if config.THROTTLE_FILE and os.path.exists(config.THROTTLE_FILE):
                    th = "throttle" if open(config.THROTTLE_FILE).read().strip() == "throttle" else "off"
                if th != self.throttle:
                    self.throttle = th
                    await self.bulk.resize(config.PREP_WORKERS_THROTTLED if th == "throttle" else config.PREP_WORKERS)
                tmp = config.STATS + ".tmp"
                with open_private(tmp) as sf:
                    json.dump(self.stats(), sf, indent=1)
                os.replace(tmp, config.STATS)
            except Exception:
                pass
            await asyncio.sleep(5)


# ---------------------------------------------------------------- HTTP
def j(data, status=200):
    return web.json_response(data, status=status, dumps=lambda o: json.dumps(o, default=str))


async def json_body(req):
    """The request body as a JSON object; a list, a string or malformed JSON is a client error (400)."""
    d = await req.json()
    if not isinstance(d, dict):
        raise ValueError("JSON object expected")
    return d


async def read_request(req):
    """JSON {model|models, path|image_b64, ...} or multipart with an 'image' file part. '_bytes' (the uploaded image) is
    set here and only from a real file part: a '_bytes' key or form field sent by the client is dropped, so it can never
    smuggle a file path (for example through the restricted TCP face)."""
    if req.content_type.startswith("multipart/"):
        form = await req.post()
        d = {k: v for k, v in form.items() if not hasattr(v, "file") and k != "_bytes"}
        img = form.get("image")
        if img is not None and hasattr(img, "file"):
            d["_bytes"] = img.file.read()
        return d
    d = await json_body(req)
    d.pop("_bytes", None)
    return d


@web.middleware
async def errors_mw(req, handler):
    """Client mistakes are 4xx, never a 500 with a traceback: PermissionError 403; bad values and files 400."""
    try:
        return await handler(req)
    except web.HTTPException:
        raise
    except PermissionError as e:
        status, msg = 403, str(e)
    except (ValueError, TypeError, KeyError, OSError, binascii.Error) as e:      # json errors are ValueErrors
        status, msg = 400, "%s: %s" % (type(e).__name__, str(e)[:160])
    body = {"error": msg}
    if req.path == "/v1/vision/detection":
        body["success"] = False
    return j(body, status)


def make_app(hub, restricted=False):
    """restricted=True is the TCP face: only the health check and the DeepStack endpoint."""
    r = web.RouteTableDef()

    @r.get("/v1/health")
    async def health(req):
        return j({"ok": True, "version": __version__, "device": hub.tpu.device, "models": len(hub.specs)})

    @r.get("/v1/models")
    async def models(req):
        return j([s.describe() for s in hub.specs.values()])

    @r.post("/v1/infer")
    async def infer(req):
        d = await read_request(req)
        src = d.get("_bytes") or (base64.b64decode(d["image_b64"]) if d.get("image_b64") else d.get("path"))
        if d.get("rgb_b64") and d.get("shape"):          # raw RGB uint8 pixels [h, w, 3]: skips decoding entirely
            src = ("rgb", d["shape"], base64.b64decode(d["rgb_b64"]))
        if not src:
            return j({"error": "give path, image_b64, rgb_b64 + shape, or a multipart 'image'"}, 400)
        ms = d.get("models") or [d.get("model")]
        ms = ms if isinstance(ms, list) else [m.strip() for m in str(ms).split(",")]
        hs = d.get("heads")
        hs = (hs if isinstance(hs, list) else [h.strip() for h in str(hs).split(",") if h.strip()]) if hs else None
        try:
            res = [await hub.infer(m, src, d.get("priority", "interactive"), int(d.get("top_k", 5)), float(d.get("threshold", 0.3)),
                                   d.get("tiles"), d.get("fit"), d.get("textset"), hs, d.get("return_vector")) for m in ms]
        except PermissionError as e:
            return j({"error": str(e)}, 403)
        except (FileNotFoundError, ValueError) as e:
            return j({"error": str(e)[:200]}, 400)
        return j(res[0] if len(res) == 1 else {"results": res})

    @r.get("/v1/heads")
    async def heads_list(req):
        return j(H.list_all())

    @r.put("/v1/heads/{name}")
    async def heads_put(req):
        d = await json_body(req)
        try:
            return j(H.put(req.match_info["name"], d.get("ver", ""), d.get("npz_b64", "")))
        except PermissionError as e:
            return j({"error": str(e)}, 403)
        except Exception as e:      # a truncated or garbage upload (EOFError, BadZipFile, ...) is a client error, not a crash
            return j({"error": repr(e)[:200]}, 400)

    @r.post("/v1/heads/{name}/rollback")
    async def heads_rollback(req):
        try:
            return j(H.rollback(req.match_info["name"]))
        except (ValueError, FileNotFoundError, OSError) as e:
            return j({"error": repr(e)[:200]}, 400)

    @r.post("/v1/vision/detection")
    async def deepstack(req):
        d = await read_request(req)
        if "_bytes" not in d:
            return j({"success": False, "error": "multipart 'image' required"}, 400)
        res = await hub.infer(d.get("model", config.DETECTOR), d["_bytes"], "realtime", 20, float(d.get("min_confidence", 0.4)))
        preds = [{"label": o["label"], "confidence": o["score"], "x_min": o["box"][0], "y_min": o["box"][1],
                  "x_max": o["box"][2], "y_max": o["box"][3]} for o in res["objects"]]
        return j({"success": True, "predictions": preds, "duration": res["total_ms"]})

    @r.post("/v1/jobs")
    async def job_new(req):
        d = await json_body(req)
        if not isinstance(d, dict):
            raise ValueError("JSON object expected")
        jid = Job.job_id(d)                              # validated before anything is looked up or created
        old = hub.jobs.get(jid)
        if jid in hub.starting or (old is not None and old.state in ("queued", "running")):
            return j({"error": "job %s is still running" % jid}, 409)
        hub.starting.add(jid)                            # held across the await below, so a second POST with this id gets 409
        try:
            d = {**d, "id": jid}
            paths = await asyncio.get_running_loop().run_in_executor(None, Job._paths, d)    # glob can be slow: off the loop
            job = Job(hub, d, paths)
        finally:
            hub.starting.discard(jid)
        hub.jobs[job.id] = job
        job.task = asyncio.create_task(job.run())
        return j(job.status(), 202)

    @r.get("/v1/jobs")
    async def job_list(req):
        return j([x.status() for x in hub.jobs.values()])

    @r.get("/v1/jobs/{id}")
    async def job_get(req):
        x = hub.jobs.get(req.match_info["id"])
        return j(x.status()) if x else j({"error": "no such job"}, 404)

    @r.delete("/v1/jobs/{id}")
    async def job_del(req):
        x = hub.jobs.get(req.match_info["id"])
        if not x:
            return j({"error": "no such job"}, 404)
        x.task.cancel()
        return j({"cancelled": x.id})

    @r.post("/v1/bench")
    async def bench(req):
        d = await json_body(req) if req.can_read_body else {}
        ms = d.get("models") or list(hub.specs)
        seconds = float(d.get("seconds", 2))
        if not 0 < seconds <= 60:                        # also refuses nan
            raise ValueError("seconds must be more than 0 and at most 60")
        if not isinstance(ms, list) or not all(isinstance(m, str) for m in ms):
            raise ValueError("models must be a list of names")
        return j(await hub.bench(ms, seconds))

    @r.get("/v1/stats")
    async def stats(req):
        return j(hub.stats())

    @r.get("/metrics")
    async def metrics(req):
        s = hub.stats()
        lines = [f"coral_tpu_busy_pct_60s {s['tpu_busy_pct_60s']}", f"coral_inferences_total {s['inferences']}",
                 f"coral_model_swaps_total {s['model_swaps']}", f"coral_errors_total {s['errors']}"]
        lines += [f'coral_queue_depth{{lane="{k}"}} {v}' for k, v in s["queued"].items()]
        for m, p in s["models"].items():
            lines.append(f'coral_model_inferences_total{{model="{m}"}} {p["inferences"]}')
            if p["ms_p50"] is not None:
                lines.append(f'coral_model_ms_p50{{model="{m}"}} {p["ms_p50"]}')
        return web.Response(text="\n".join(lines) + "\n", content_type="text/plain")

    app = web.Application(client_max_size=64 * 1024 * 1024, middlewares=[errors_mw])
    app.add_routes([x for x in r if not restricted or x.path in TCP_ROUTES])
    return app


async def main():
    hub = Hub()
    app = make_app(hub)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    os.makedirs(os.path.dirname(config.SOCK), exist_ok=True)
    if os.path.exists(config.SOCK):
        os.unlink(config.SOCK)
    await web.UnixSite(runner, config.SOCK).start()
    os.chmod(config.SOCK, config.SOCK_MODE)
    if config.TCP:
        tcp_runner = web.AppRunner(make_app(hub, restricted=not config.TCP_FULL), access_log=None)
        await tcp_runner.setup()
        host, port = config.TCP.rsplit(":", 1)
        await web.TCPSite(tcp_runner, host, int(port)).start()
    hub.gov_task = asyncio.create_task(hub.governor())   # keep a reference so the task is never collected
    if config.DETECTOR in hub.specs:     # warm the default detector: this also boots the Coral's firmware
        try:
            await hub.ready(config.DETECTOR, "background")
        except Exception as e:
            print("warm-up failed:", e, flush=True)
    print(f"coral-hub {__version__} on {config.SOCK}; {len(hub.specs)} models; device {hub.tpu.device}", flush=True)
    await asyncio.Event().wait()


def run():
    asyncio.run(main())


if __name__ == "__main__":
    run()
