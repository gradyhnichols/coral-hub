"""Priority test: how fast is a realtime request served while background work keeps the Coral busy?
The Edge TPU cannot pause an inference half way, so a realtime request waits for the one already running,
then jumps the whole queue. Background jobs on slow models therefore cost realtime latency; fast ones barely do."""
import concurrent.futures
import os
import statistics
import time

from coral_hub.cli import call

IMG = os.environ.get("CORAL_TESTIMG", "/opt/coral/testimg").rstrip("/") + "/kite_and_cold.jpg"
RT = "ssdlite_mobiledet_coco"


def rt_round(n=20, gap=0.15):
    tot, tpu = [], []
    for _ in range(n):
        r = call("POST", "/v1/infer", {"models": [RT], "path": IMG, "priority": "realtime", "threshold": 0.4})
        tot.append(r["total_ms"])
        tpu.append(r["tpu_ms"])
        time.sleep(gap)
    return tot, tpu


def show(name, tot, tpu):
    q = statistics.quantiles(tot, n=20)
    print(f"{name:44s} total p50 {statistics.median(tot):6.1f} ms  p95 {q[18]:6.1f}  max {max(tot):6.1f} | tpu p50 {statistics.median(tpu):5.1f}")


show("idle Coral", *rt_round())
for bg in ("efficientnet-edgetpu-S", "efficientdet_lite3_512"):
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        before = call("GET", "/v1/stats")
        fut = ex.submit(call, "POST", "/v1/bench", {"models": [bg], "seconds": 6})
        time.sleep(0.5)
        tot, tpu = rt_round()
        b = fut.result()[bg]
        after = call("GET", "/v1/stats")
    show(f"busy: background {bg} ({b['ms_p50']:.0f} ms each)", tot, tpu)
    print(f"    background inferences meanwhile: {after['inferences'] - before['inferences'] - len(tot)}; "
          f"model swaps +{after['model_swaps'] - before['model_swaps']}; TPU busy last 60 s {after['tpu_busy_pct_60s']}%")
