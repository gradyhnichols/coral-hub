"""The TPU executor: one thread owns the Edge TPU and runs one inference at a time, chosen by priority.

Scheduling rule: always serve the most urgent lane that has work (0 realtime ... 3 background). Inside a
lane, keep serving the model that is already on the chip (its weights are cached in the TPU's ~8 MB SRAM)
for up to AFFINITY requests in a row, then hand the chip to the model whose oldest request has waited
longest. A model switch can mean re-sending weights over USB, so runs of the same model are cheaper.
"""
import collections
import concurrent.futures
import os
import threading
import time

import numpy as np

from . import config


class Request:
    __slots__ = ("pri", "seq", "model", "tensor", "future", "t_enq")

    def __init__(self, pri, seq, model, tensor):
        self.pri, self.seq, self.model, self.tensor = pri, seq, model, tensor
        self.future = concurrent.futures.Future()
        self.t_enq = time.monotonic()


class Stats:
    def __init__(self):
        self.t0 = time.time()
        self.lock = threading.Lock()
        self.per = collections.defaultdict(lambda: {"n": 0, "ms": 0.0, "lat": collections.deque(maxlen=2000),
                                                     "wait": collections.deque(maxlen=2000)})
        self.window = collections.deque()   # (t_end, busy_s) for the last 60 s
        self.busy_total = 0.0
        self.swaps = 0
        self.errors = 0
        self.total = 0

    def record(self, model, busy_s, wait_s):
        now = time.monotonic()
        with self.lock:
            p = self.per[model]
            p["n"] += 1
            p["ms"] += busy_s * 1000
            p["lat"].append(busy_s * 1000)
            p["wait"].append(wait_s * 1000)
            self.window.append((now, busy_s))
            self.busy_total += busy_s
            self.total += 1
            while self.window and now - self.window[0][0] > 60:
                self.window.popleft()

    def snapshot(self, queues):
        now = time.monotonic()
        with self.lock:
            while self.window and now - self.window[0][0] > 60:
                self.window.popleft()
            busy60 = sum(b for _, b in self.window)
            per = {}
            for m, p in self.per.items():
                lat = sorted(p["lat"])
                wait = sorted(p["wait"])
                pick = lambda a, q: round(a[min(len(a) - 1, int(q * len(a)))], 2) if a else None
                per[m] = {"inferences": p["n"], "tpu_ms_total": round(p["ms"]), "ms_p50": pick(lat, .5),
                          "ms_p95": pick(lat, .95), "queue_wait_ms_p50": pick(wait, .5), "queue_wait_ms_p95": pick(wait, .95)}
            up = time.time() - self.t0
            return {"uptime_s": round(up), "inferences": self.total, "model_swaps": self.swaps, "errors": self.errors,
                    "tpu_busy_pct_60s": round(100 * busy60 / 60, 1), "tpu_busy_pct_since_start": round(100 * self.busy_total / max(up, 1), 1),
                    "inferences_per_s_60s": round(len(self.window) / 60, 2), "queued": queues, "models": per}


class TPUExecutor:
    def __init__(self, specs):
        self.specs = specs
        self.lanes = [collections.OrderedDict() for _ in range(4)]   # lane -> {model: deque[Request]}
        self.cv = threading.Condition()
        self.seq = 0
        self.current = None
        self.streak = 0
        self.stats = Stats()
        self.stop = False
        self.device = self._device_id()
        self.thread = threading.Thread(target=self._run, name="tpu", daemon=True)
        self.thread.start()

    @staticmethod
    def _device_id():
        for d in os.listdir("/sys/bus/usb/devices"):
            try:
                v = open(f"/sys/bus/usb/devices/{d}/idVendor").read().strip()
                p = open(f"/sys/bus/usb/devices/{d}/idProduct").read().strip()
                if (v, p) in (("18d1", "9302"), ("1a6e", "089a")):
                    sp = open(f"/sys/bus/usb/devices/{d}/speed").read().strip()
                    return {"usb_id": f"{v}:{p}", "state": "running firmware" if v == "18d1" else "not initialized yet",
                            "usb_speed_mbps": int(sp)}
            except OSError:
                continue
        return {"usb_id": None, "state": "not found"}

    # ------------------------------------------------------------ loading
    def ensure_loaded(self, name):
        spec = self.specs[name]
        if spec.interp is None:
            t = time.monotonic()
            from ai_edge_litert import interpreter as lit     # imported late so the package imports without the runtime
            delegate = lit.load_delegate("libedgetpu.so.1")
            it = lit.Interpreter(model_path=os.path.join(config.MODELS_DIR, spec.file), experimental_delegates=[delegate],
                                 num_threads=config.CPU_THREADS)
            it.allocate_tensors()
            spec.inp = it.get_input_details()[0]
            spec.outs = it.get_output_details()
            spec.h, spec.w = int(spec.inp["shape"][1]), int(spec.inp["shape"][2])
            spec.interp = it
            spec.load_ms = (time.monotonic() - t) * 1000
            self.device = self._device_id()
        return spec

    # ------------------------------------------------------------ queueing
    def submit(self, model, tensor, priority="interactive"):
        pri = config.PRIORITIES.get(priority, priority) if isinstance(priority, str) else int(priority)
        with self.cv:
            self.seq += 1
            r = Request(max(0, min(3, pri)), self.seq, model, tensor)
            self.lanes[r.pri].setdefault(model, collections.deque()).append(r)
            self.cv.notify()
        return r.future

    def queues(self):
        with self.cv:
            names = ["realtime", "interactive", "batch", "background"]
            return {names[i]: sum(len(q) for q in lane.values()) for i, lane in enumerate(self.lanes)}

    def _pick(self):
        for lane in self.lanes:
            live = {m: q for m, q in lane.items() if q}
            if not live:
                continue
            if self.current in live and self.streak < config.AFFINITY:
                m = self.current
            else:
                m = min(live, key=lambda k: live[k][0].seq)
            r = lane[m].popleft()
            if not lane[m]:
                del lane[m]
            return r
        return None

    # ------------------------------------------------------------ the one TPU thread
    def _run(self):
        while not self.stop:
            with self.cv:
                r = self._pick()
                while r is None and not self.stop:
                    self.cv.wait(timeout=1.0)
                    r = self._pick()
            if r is None:
                continue
            try:
                spec = self.ensure_loaded(r.model)
                if r.tensor is None:          # a "load only" request: the caller needs the input size first
                    r.future.set_result((None, 0.0))
                    continue
                if r.model != self.current:
                    if self.current is not None:
                        self.stats.swaps += 1
                    self.current, self.streak = r.model, 0
                self.streak += 1
                it = spec.interp
                t = time.monotonic()
                it.set_tensor(spec.inp["index"], r.tensor)
                it.invoke()
                outs = [np.copy(it.get_tensor(o["index"])) for o in spec.outs]
                busy = time.monotonic() - t
                self.stats.record(r.model, busy, t - r.t_enq)
                r.future.set_result((outs, busy * 1000))
            except Exception as e:  # keep serving; a failed request reports its error
                self.stats.errors += 1
                if not r.future.done():
                    r.future.set_exception(e)
