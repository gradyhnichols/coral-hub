# coral-hub

[![CI](https://github.com/gradyhnichols/coral-hub/actions/workflows/ci.yml/badge.svg)](https://github.com/gradyhnichols/coral-hub/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)

One owner for a Coral USB Edge TPU, serving many apps.

An Edge TPU can only run one inference at a time, and the Python runtime wants exclusive use of the USB device. That is
fine until a second program wants it: your NVR, a photo-tagging batch job and a script you are testing all end up
fighting over one chip, and a wedged USB pipe takes everything down. coral-hub is a small service that owns the device
and lets every program share it over a unix-socket HTTP API, with the scheduling and the recovery that sharing needs.

- **Priority lanes**: `realtime`, `interactive`, `batch`, `background`. The most urgent lane with work is always served
  next, so a live camera never waits behind a 20,000-photo job (it waits for at most the one inference already running).
- **Model-affinity scheduling**: inside a lane the hub keeps serving the model whose weights are already on the chip (up
  to `CORAL_AFFINITY` requests in a row), then hands the chip to the model that has waited longest. This limits
  parameter-cache swaps, which cost real time (see Honest limits).
- **CPU-side JPEG draft decoding**: big JPEGs are decoded at a reduced DCT scale (the smallest one still at least the
  model input), so a 12 MP photo for a 320 px model decodes about 4 times faster and keeps the TPU fed with little CPU
  (measured 2026-11-11: a 4000 x 3000 JPEG to a 320 px input in 27 ms instead of 107 ms, one core of an Intel
  i5-13600T, Pillow 13.0).
- **Tiles for small objects**: `"tiles": [2, 2]` runs the full frame plus overlapping crops, each at the model's own
  input size, maps boxes back to the frame and merges duplicates.
- **Letterbox or stretch fit**: YOLO models get an aspect-preserving letterbox, SSD-style models a stretch; override per
  request with `"fit"`.
- **YOLOv9 decoding** for the Edge TPU builds Frigate's `yologeneric` detector uses (two output tensors, DFL or ltrb
  boxes): sigmoid, box decode and NMS on the CPU, after dropping candidates while still quantised.
- **CLIP-space zero-shot** with ReLU-CLIP: the image tower runs on the TPU, and a *textset* (a file of text embeddings)
  turns the vector into labels for any prompts you encode once, with no retraining.
- **DeepStack-compatible** `POST /v1/vision/detection`, so tools that speak to DeepStack / CodeProject.AI (including
  Frigate's `deepstack` detector type) can use the Coral through the hub.
- **Trained heads**: small classifiers installed at runtime on top of an embedder's vector (for example a "is it night?"
  head over ReLU-CLIP's 768-d vector), applied by the hub on the CPU so a caller gets labels, not 768 floats. A head is
  versioned, refuses to go live unless its own gate record says it passed, and can be rolled back.
- **Resumable jobs**: batch over a glob or a list of files; results are appended to a JSONL file and a re-submitted job
  with the same id skips what is already done.
- **Stats and Prometheus `/metrics`**: per-model latency and queue-wait percentiles, TPU busy percentage, swaps, queue depth.
- **Watchdog** (`watchdog/`): a systemd timer runs one *real* inference through the hub every 2 minutes. Two failures in
  a row restart the hub; still failing, it de-authorises and re-authorises the Coral's own USB port (the device re-boots its
  firmware) and restarts again. If the device left the bus it only logs: that needs a replug.

Not a model zoo and not a trainer: it runs models that are already compiled for the Edge TPU.

## Measured numbers

Measured on the maintainer's hub with `GET /v1/stats`, `POST /v1/bench` and `tests/priority.py`, in **November 2026**:
Coral USB Accelerator on **USB 3** (`usb_speed_mbps: 5000`), **max clock** runtime (`libedgetpu1-max 16.0tf2.19.1-1`),
`ai-edge-litert 2.3.0`, Python 3.12.3, Ubuntu 24.04 in an LXC container limited to 2 CPU cores of an Intel i5-13600T host. Your numbers will differ
with the host, the USB controller and the clock. The device was also serving a live camera consumer, so these are not lab-clean.

`POST /v1/bench`, 3 s per model at `background` priority (`ms` = time on the TPU per inference, queue empty; `fps` = queue kept full):

| model | input | file | p50 ms | p99 ms | fps (queue full) |
|---|---|---|---|---|---|
| ssdlite_mobiledet_coco | 320 | 5.1 MiB | 11.3 | 18.9 | 112 |
| yolov9_s_relu6_320 | 320 | 7.8 MiB | 8.5 | 25.1 | 98.8 |
| yolov9_s_relu6_512 | 512 | 7.8 MiB | 18.4 | 19.5 | 53.6 |
| reluclip_efflite4_vitl14 | 224 | 15.4 MiB | 21.0 | 21.4 | 36.2 |
| reluclip_efflite0_vitl14 (compiled locally, see docs/COMPILING.md) | 224 | 5.0 MiB | 4.7 (interactive lane) | n/a | n/a |
| reluclip_mbv2_vitl14 (compiled locally) | 224 | 3.6 MiB | 4.1 (interactive lane) | n/a | n/a |
| efficientdet_lite3_512 | 512 | 14.4 MiB | 109.4 | 127.3 | 8.8 |
| inception_v4_299 | 299 | 43.0 MiB | 85.0 | 94.2 | 11.3 |

The two small ReLU-CLIP rows were measured in a separate session (same USB 3, max-clock setup, p50 of requests in the
`interactive` lane), so they are not directly comparable with the benchmark rows above.

From live traffic in `/v1/stats` (346 s uptime, 484 inferences, 0 errors): YOLOv9-s 512 p50 18.56 ms / p95
19.31 ms over 443 requests, ReLU-CLIP p50 21.23 ms / p95 21.80 ms over 38 requests, queue wait p50 0.05 to 0.09 ms.
The first model load after a hub start took 2.6 s because it includes booting the Coral's firmware (`18d1:9302` appears
after that); later loads took 3 to 46 ms.

The mismatch worth knowing: the two 7.8 MiB YOLO builds and the 5 MiB MobileDet fit the 8 MiB on-chip cache and run at
the speed of the chip. Models above it (EfficientDet-Lite3 and Inception here; ReLU-CLIP, whose authors report 7.5 MiB streamed off-chip) stream weights over USB.
`tests/priority.py` (realtime requests while a background benchmark keeps the chip busy) on the same hub: realtime total
latency p50 72.8 ms with no background load, 88.6 ms with a 6 ms background model, 204.8 ms with a 304 ms-per-run background
model. "Idle" there was not idle (live traffic shared the chip, so models swapped), and a realtime request cannot interrupt
the inference already running: slow background models cost realtime latency, fast ones barely do.

## Honest limits

- **8 MB parameter cache.** The Edge TPU holds about 8 MB of model parameters. A model that fits runs from cache; a larger
  one streams the rest of its weights over USB on **every** run (it still runs, just slower). Swapping between models also
  re-sends weights, which is why the scheduler groups same-model requests, and why mixing many models costs throughput.
- **One device, one inference at a time.** The hub shares a single chip; it does not multiply it. Lanes decide *who waits*.
- **Runtimes**: `libedgetpu` and `ai-edge-litert` exist for Linux x86-64 and ARM64 (and macOS builds exist); coral-hub is
  developed and tested on Linux x86-64 only. Windows is not supported.
- **The compiler is closed.** Models must be compiled with Google's `edgetpu_compiler` (a binary, Linux x86-64 only). Google's apt
  repository for it is gone and Google's GitHub copy is version 14.1; 16.0 survives in the Internet Archive's copy of Google's
  `.deb` and in github.com/mbrooksx/edgetpu-compilers (byte-identical). See [docs/COMPILING.md](docs/COMPILING.md).
  Operations it cannot map run on the CPU (the YOLO builds below keep 2 of 334 on the CPU at 512), and many modern
  architectures do not compile well at all.
- **Trust boundary.** The API has no authentication. It listens on a unix socket (mode 660 by default, owned by the
  unprivileged `coral` user and group of the shipped unit); whoever can open the socket can use the chip and can make the hub
  read files, so give socket access only to callers you trust. Reads are fenced twice: `CORAL_PATH_ROOTS` (default
  `/opt/coral/testimg`; colon-separated; a path is allowed only if its **real path**, after symlinks, is under a root) and
  `CORAL_DENY_PATTERNS` (tested on the given text and on the real path). Set `CORAL_PATH_ROOTS` to your photo directories,
  and keep them writable only by users you trust (the check runs just before the file is opened). A root of `/` removes the
  fence, which you should do only on a machine where every caller is trusted; an empty value allows no paths at all
  (images sent inline still work).
  The optional `CORAL_TCP` listener is unauthenticated and serves only `/v1/health` and `/v1/vision/detection` (the
  DeepStack-compatible endpoint) unless `CORAL_TCP_FULL=1`; keep it on a trusted network.
- **Input limits.** Job ids must match `[A-Za-z0-9][A-Za-z0-9_.-]{0,63}`; images over `CORAL_MAX_PIXELS` (50 million) are
  refused before decoding; tiles are capped at 4x4; trained-head uploads are rejected if the archive has more than 16 members
  or more than 64 MiB unpacked.
- The max-clock runtime makes the Coral USB Accelerator run hot (the libedgetpu fork's README warns about thermals). Use the `std` package if you need it cooler.
- YOLOv9 decoding is tested with the dbro v1.0 (320) and v1.5 (512) builds only; the newer v2.x release uses a different layout.

## Install

Short version (details in [docs/INSTALL.md](docs/INSTALL.md); Proxmox containers in [docs/PROXMOX-LXC.md](docs/PROXMOX-LXC.md)):

```bash
# 1. libedgetpu runtime (feranick build, "max" clock), ai-edge-litert from PyPI, a venv: see docs/INSTALL.md
sudo python3 -m venv /opt/coral/venv && sudo /opt/coral/venv/bin/pip install .
# 2. models and test images (downloaded from their original sources, sha256-checked; nothing is bundled)
sudo env PATH="/opt/coral/venv/bin:$PATH" bash scripts/get-models.sh --all
# 3. service: an unprivileged user, the udev rule that lets it open the Coral, then the unit
sudo useradd --system --uid 990 --home-dir /var/lib/coral --shell /usr/sbin/nologin coral
sudo install -m 644 deploy/71-coral-usb.rules /etc/udev/rules.d/ && sudo udevadm control --reload && sudo udevadm trigger
sudo install -m 644 deploy/coral-hub.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable --now coral-hub
sudo /opt/coral/venv/bin/coral health
```

The shipped unit is sandboxed (the `coral` user, a read-only file system, a private `/tmp`). As of 2026-11-11 it has been
checked without a Coral only; if the hub does not start or cannot open the device, use the fallback in
[docs/INSTALL.md](docs/INSTALL.md) section 5.

## Use

The socket is `/run/coral/hub.sock` by default (`CORAL_SOCK` to change it). With curl:

```bash
S="--unix-socket /run/coral/hub.sock"
curl -s $S http://coral/v1/health
curl -s $S http://coral/v1/models | head
curl -s $S -X POST http://coral/v1/infer -H 'Content-Type: application/json' \
     -d '{"model":"ssdlite_mobiledet_coco","path":"/opt/coral/testimg/pets.jpg","threshold":0.4}'
```

or with the CLI: `coral infer ssdlite_mobiledet_coco /path/photo.jpg --threshold 0.4`.

### API reference

Everything is JSON unless noted. `priority` is `realtime | interactive | batch | background` (an integer 0 to 3 also works).

**`GET /v1/health`** gives `{"ok": true, "version", "device": {"usb_id", "state", "usb_speed_mbps"}, "models": N}`.
`18d1:9302` = firmware running; `1a6e:089a` = not initialised yet (the first model load boots it).

**`GET /v1/models`** lists every model the hub can serve with `name, task, file, size_kb, labels`, and after first load
`input, input_dtype, outputs, load_ms`. Tasks: `classify, detect, detect_yolo, pose, segment, embed`.

**`POST /v1/infer`** runs one image through one or more models. Give the image as one of: `"path"` (file readable by the
hub), `"image_b64"` (encoded JPEG/PNG), `"rgb_b64"` + `"shape": [h, w]` (raw RGB uint8, skips decoding), or a multipart
form with an `image` file part (other fields as form values). Options:

| field | meaning |
|---|---|
| `model` or `models` | a name, a list, or a comma-separated string; several models give `{"results": [...]}` |
| `priority` | default `interactive` |
| `top_k` | classifier labels / zero-shot labels returned (default 5) |
| `threshold` | minimum score (default 0.3); classifiers return labels down to `min(threshold, 0.05)` |
| `tiles` | `[cols, rows]`, detectors only: full frame plus overlapping crops |
| `fit` | `letterbox` or `stretch`, overriding the model's natural fit |
| `textset` | embedding models only: also return the top `top_k` labels of `<models>/text/NAME.npz` |
| `heads` | embedding models only: list (or comma-separated string) of trained heads to apply to the vector |
| `return_vector` | embedding models only: `none` drops the vector, `f16b64` returns it as base64 float16 |

```bash
# detection with tiles, a JPEG sent inline
curl -s $S -X POST http://coral/v1/infer -H 'Content-Type: application/json' \
  -d "{\"model\":\"yolov9_s_relu6_512\",\"priority\":\"realtime\",\"tiles\":[2,2],\"threshold\":0.25,\"image_b64\":\"$(base64 -w0 street.jpg)\"}"
# multipart upload, zero-shot labels from a CLIP-space model
curl -s $S -X POST http://coral/v1/infer -F model=reluclip_efflite4_vitl14 -F textset=imagenet1k_vitl14 -F top_k=3 -F image=@cat.jpg
```

Responses carry timing (`tpu_ms`, `prep_ms`, `total_ms`) and the original `image: [w, h]` plus, by task:
`objects: [{label, id, score, box: [x1,y1,x2,y2] in source pixels, box_norm}]` (detect), `labels: [{id,label,score}]`
(classify), `keypoints` (pose), `classes: [{id,label,share}]` (segment), `dims, vector` (+ `labels: [{label, cos, p}]`
with a textset) (embed). Errors: 400 bad input (bad JSON, wrong types, bad priority, bad job id or head name), 403 path outside `CORAL_PATH_ROOTS` or matching `CORAL_DENY_PATTERNS`, 404 unknown model, 409 a job with that id is still running. `priority` is `realtime`, `interactive`, `batch`, `background` or the integers 0 to 3.

**Heads** (embedding models only, see `coral_hub/heads.py`). A head is an `.npz` of plain arrays: `W` (D x K float32),
`b` (K), `T` (temperature, default 1), `classes` (K strings), `multi` (0 = softmax, 1 = independent sigmoids), `model` (the
embedder it was trained on; the hub refuses to apply it to another), and `gate` (JSON text that must contain `"pass": true`).

```bash
curl -s $S http://coral/v1/heads                                    # name, ver, classes, dim, model, prev, gate summary
curl -s $S -X PUT http://coral/v1/heads/lighting -H 'Content-Type: application/json' \
     -d "{\"ver\":\"v3\",\"npz_b64\":\"$(base64 -w0 lighting_v3.npz)\"}"   # 403 unless gate.pass is true; 400 if malformed or version exists
curl -s $S -X POST http://coral/v1/heads/lighting/rollback         # back to the previous version (one level of history)
curl -s $S -X POST http://coral/v1/infer -F model=reluclip_efflite4_vitl14 -F heads=lighting,camera_trouble -F return_vector=none -F image=@still.jpg
```

The reply gains `"heads": {"lighting": {"label", "p", "ver", "probs": {class: p, ...}}}`. `return_vector` is `none` (drop the
vector) or `f16b64` (the same vector as base64 float16, `vector_f16b64`). Be clear about what the gate is: it is a record
written by whoever trained the head (the hub checks that it says `"pass": true`, not that it is true). It stops accidents,
not a caller you do not trust; protect `PUT` with the same access control as the socket.

**`POST /v1/vision/detection`** is DeepStack-compatible: multipart `image`, optional `min_confidence` (default 0.4),
optional `model` (default `CORAL_DETECTOR`). Always runs at `realtime`. Returns
`{"success": true, "predictions": [{"label","confidence","x_min","y_min","x_max","y_max"}], "duration": ms}`.
For Frigate's `deepstack` detector, start the hub with `CORAL_TCP=127.0.0.1:8099` and point `api_url` at
`http://127.0.0.1:8099/v1/vision/detection`.

**Jobs** run a model over many local files at `batch` priority:

```bash
curl -s $S -X POST http://coral/v1/jobs -H 'Content-Type: application/json' \
  -d '{"id":"photos-2026","models":["efficientnet-edgetpu-S","ssdlite_mobiledet_coco"],"glob":"/data/photos/**/*.jpg","threshold":0.4}'
curl -s $S http://coral/v1/jobs/photos-2026          # state, done, total, per_s, errors, results path
curl -s $S -X DELETE http://coral/v1/jobs/photos-2026
```

Fields: `models`, `paths` / `list_file` / `glob`, `priority`, `top_k`, `threshold`, `extensions`, `id`. Results go to
`$CORAL_JOBS/<id>/results.jsonl`, one line per (file, model). Models run one after another so weights stay on the chip.
POST the same `id` again after a restart and finished pairs are skipped.

**`POST /v1/bench`** with `{"models": [...], "seconds": 2}` (at most 60) measures each model at `background` priority (latency
percentiles, throughput with the queue full). **`GET /v1/stats`** returns live numbers (per-model p50/p95 and queue wait,
`tpu_busy_pct_60s`, `model_swaps`, queue depth per lane, `throttle_state`, device). The hub also rewrites `stats.json`
next to the socket every 5 s. **`GET /metrics`** is Prometheus text: `coral_tpu_busy_pct_60s`, `coral_inferences_total`,
`coral_model_swaps_total`, `coral_errors_total`, `coral_queue_depth{lane=}`, `coral_model_inferences_total{model=}`,
`coral_model_ms_p50{model=}`.

### Configuration (environment variables, e.g. in `/etc/default/coral-hub`)

| variable | default | meaning |
|---|---|---|
| `CORAL_MODELS` | `/opt/coral/models` | compiled `*_edgetpu.tflite` files, labels, `text/` textsets |
| `CORAL_MANIFEST` | `$CORAL_MODELS/models.json` | per-model `task`, `labels`, `notes`, `prep`, `disabled` |
| `CORAL_RUN_DIR` / `CORAL_SOCK` / `CORAL_STATS` | `/run/coral`, `<run>/hub.sock`, `<run>/stats.json` | socket and stats file |
| `CORAL_SOCK_MODE` | `660` | octal permissions of the socket |
| `CORAL_TCP` | empty | `host:port` for an extra, unauthenticated TCP listener; serves only `/v1/health` and `/v1/vision/detection` |
| `CORAL_TCP_FULL` | empty | `1` = the TCP listener serves the whole API (trusted networks only) |
| `CORAL_PATH_ROOTS` | `/opt/coral/testimg` | colon-separated directories the hub may read images from (real path, after symlinks); `/` = no fence; empty = no paths |
| `CORAL_MAX_PIXELS` | `50000000` | images with more pixels are refused before decoding |
| `CORAL_JOBS` | `/var/lib/coral/jobs` | job state and results |
| `CORAL_HEADS` | `/var/lib/coral/heads` | trained heads (`<name>/<ver>.npz` and `<name>.json` pointers) |
| `CORAL_DETECTOR` | `ssdlite_mobiledet_coco` | default model of the DeepStack endpoint; warmed at start (this boots the firmware) |
| `CORAL_AFFINITY` | 32 | same-model requests in a row before another model gets a turn |
| `CORAL_PREP_WORKERS` / `CORAL_PREP_LIVE` | 3 / 2 | CPU decode threads for batch work / reserved for realtime and interactive |
| `CORAL_CPU_THREADS` | 2 | threads for the parts of a model the TPU cannot run |
| `CORAL_THROTTLE_FILE`, `CORAL_PREP_WORKERS_THROTTLED` | empty, 1 | while that file contains `throttle`, batch decoding uses fewer threads |
| `CORAL_DENY_PATTERNS` | empty | comma-separated regexes, matched against the given path and its real path; matches are refused (403) and skipped by jobs |

## Models

`scripts/get-models.sh` downloads models from their original sources and checks a pinned sha256 for each file; no weights
are in this repository, and each keeps its own license:

| models | source | license |
|---|---|---|
| Google Coral models, labels, test images | [google-coral/test_data](https://github.com/google-coral/test_data) | Apache-2.0 |
| ReLU-CLIP (image tower distilled from CLIP ViT-L/14 into EfficientNet-Lite4, compiled for the Edge TPU; text sets) | [jiaheguo521/relu-clip](https://huggingface.co/jiaheguo521/relu-clip), Guo & Kloda 2026 | MIT |
| ReLU-CLIP small students (EfficientNet-Lite0, MobileNetV2): int8 graphs from the same repository, **compiled by you** (`get-models.sh --reluclip-small`, [docs/COMPILING.md](docs/COMPILING.md)) | same | MIT |
| YOLOv9-s Edge TPU builds (320 and 512) | [dbro/frigate-detector-edgetpu-yolo9](https://github.com/dbro/frigate-detector-edgetpu-yolo9) | weights derived from [YOLOv9](https://github.com/WongKinYiu/yolov9): **GPL-3.0** (the dbro repository's own code is MIT) |

The YOLOv9 weights are GPL-3.0. coral-hub (MIT) only runs them and the script only fetches them to your machine, but if you
*distribute* those weights, or a product or image that bundles them, the GPL's terms apply to that distribution. They are
link-only here for that reason. The authors' ReLU-CLIP figures (68.25% ImageNet zero-shot top-1 in int8, 26.5 ms on a USB
Coral) are theirs; the "Measured numbers" table is what this hub measured.

## Tests

`pip install -e '.[test]' && pytest`: 128 unit tests (4 of them need POSIX symlinks, file modes or bash and are skipped on Windows) with the TPU mocked (decode paths, EXIF and draft decoding, letterbox
math, tiles, YOLO decoding on synthetic tensors, textset zero-shot, trained heads, priority ordering, the HTTP API, jobs, and the hardening: job-id and head-name traversal, path roots and symlink escapes, zip bombs, oversized images, bad input giving 400, concurrent job ids, the watchdog's status directory). They need no
Coral and no `ai-edge-litert`. `tests/smoke.py` and `tests/priority.py` are the on-hardware tests against a running hub.

## License

MIT for the code (see `LICENSE`), Copyright (c) 2026 Grady Nichols. The YOLOv9 decoder follows an MIT-licensed one; see `THIRD_PARTY_NOTICES`. Models and the Edge TPU runtime keep their own licenses.
