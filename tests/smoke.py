"""On-hardware smoke test: one known picture through each kind of model; one line per test.
Run it where the hub socket is reachable (set CORAL_SOCK if needed). Test images: scripts/get-models.sh --testimg
(into CORAL_TESTIMG, default /opt/coral/testimg/). Models that are not installed are reported, not fatal."""
import collections
import json
import os

from coral_hub.cli import call

T = os.environ.get("CORAL_TESTIMG", "/opt/coral/testimg/").rstrip("/") + "/"
TESTS = [
    ("mobilenet_v2_1.0_224", "grace_hopper.bmp", {}),
    ("efficientnet-edgetpu-S", "grace_hopper.bmp", {}),
    ("mobilenet_v2_1.0_224_inat_bird", "parrot.jpg", {}),
    ("ssdlite_mobiledet_coco", "pets.jpg", {"threshold": 0.4}),
    ("ssdlite_mobiledet_coco", "kite_and_cold.jpg", {"threshold": 0.4}),
    ("efficientdet_lite3_512", "kite_and_cold.jpg", {"threshold": 0.4}),
    ("movenet_single_pose_lightning", "grace_hopper.bmp", {}),
    ("deeplabv3_mnv2_pascal", "bird.bmp", {}),
    ("tf2_mobilenet_v3_edgetpu_1.0_224", "grace_hopper.bmp", {}),
    ("ssd_mobilenet_v2_face", "face.jpg", {"threshold": 0.4}),
    ("ssd_mobilenet_v2_face", "grace_hopper.bmp", {"threshold": 0.4}),
]


def short(r):
    if not isinstance(r, dict):
        return str(r)[:200]
    if "error" in r:
        return "ERROR " + str(r["error"])[:200]
    if "labels" in r:
        return ", ".join(f'{l["label"]} {l["score"]:.2f}' for l in r["labels"][:3])
    if "objects" in r:
        c = collections.Counter(o["label"] for o in r["objects"])
        best = max(r["objects"], key=lambda o: o["score"], default=None)
        return f'{len(r["objects"])} objects: ' + ", ".join(f"{n} {k}" for k, n in c.most_common()) + \
            (f' (best {best["label"]} {best["score"]:.2f})' if best else "")
    if "keypoints" in r:
        good = [k for k in r["keypoints"] if k["score"] >= 0.3]
        return f'{len(good)}/17 body points sure (>=0.3): ' + ", ".join(k["name"] for k in good[:7])
    if "classes" in r:
        return ", ".join(f'{c["label"]} {100 * c["share"]:.0f}% of pixels' for c in r["classes"][:4])
    return json.dumps(r)[:200]


for model, img, extra in TESTS:
    r = call("POST", "/v1/infer", {"models": [model], "path": T + img, **extra})
    tpu = r.get("tpu_ms", "?") if isinstance(r, dict) else "?"
    prep = r.get("prep_ms", "?") if isinstance(r, dict) else "?"
    print(f"{model:31s} {img:17s} tpu {tpu:>7} ms prep {prep:>6} ms | {short(r)}")

# Fingerprints: a mirrored, cropped, re-saved copy of a photo should land close to the original; another photo far away.
import base64
import io

import numpy as np
from PIL import Image, ImageOps

src = Image.open(T + "grace_hopper.bmp").convert("RGB")
w, h = src.size
buf = io.BytesIO()
ImageOps.mirror(src).crop((w // 20, h // 20, w - w // 20, h - h // 20)).save(buf, "JPEG", quality=85)
# Sent inline, not as a temp file: the hub's PrivateTmp and CORAL_PATH_ROOTS would hide a file in /tmp from it.
variant = base64.b64encode(buf.getvalue()).decode("ascii")
E = "efficientnet-edgetpu-S_embedding_extractor"
vec = {}
for name, img in (("original", {"path": T + "grace_hopper.bmp"}), ("mirrored+cropped copy", {"image_b64": variant}),
                  ("cat photo", {"path": T + "cat.bmp"})):
    r = call("POST", "/v1/infer", {"models": [E], **img})
    if "vector" not in r:
        print("fingerprint test failed:", short(r))
        raise SystemExit
    vec[name] = np.array(r["vector"])
for name in ("mirrored+cropped copy", "cat photo"):
    print(f"fingerprint similarity, original vs {name}: {float(vec['original'] @ vec[name]):.3f} "
          f"(1 = identical; {len(vec['original'])} numbers per photo)")
