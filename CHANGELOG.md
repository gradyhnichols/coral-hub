# Changelog

## Unreleased: tooling
- CI on GitHub Actions: `ruff check`, `mypy`, the unit tests on Python 3.10, 3.11, 3.12 and 3.13, and an sdist and wheel
  build checked with `twine check`. Dependabot keeps the workflow actions current.
- Ruff and mypy settings live in `pyproject.toml`; a `dev` extra installs the tools. Lint fixes only, no behaviour change:
  sorted imports, `zip(..., strict=False)` made explicit, a nested `if` folded into one, unused test variables dropped.
- README badges for CI, Python version, license and lint.

## 0.1.5 (2026-11-11): security hardening after two red-team reviews (separate AI review agents)
- **Fixed: job id path traversal.** Job ids are validated (`[A-Za-z0-9][A-Za-z0-9_.-]{0,63}`, else 400) and the job directory
  must resolve under `CORAL_JOBS`. A job id that is still running gives 409.
- New `CORAL_PATH_ROOTS` (default `/opt/coral/testimg`): every image path, job path, list file and glob result must resolve
  (real path) under a root. `CORAL_DENY_PATTERNS` is also matched against the real path. Globs run off the event loop.
- Trained heads: the name is validated before anything touches the disk; uploads are checked for zip bombs (at most 16
  members, 64 MiB unpacked) before `np.load`.
- One error middleware: `PermissionError` is 403; bad JSON, wrong types, bad priority and bad base64 are 400, never 500 (also
  on the DeepStack endpoint). Priority is normalised once (names or 0 to 3) and used for the lane and the decode limiter.
- Caps: tiles at most 4x4; images over `CORAL_MAX_PIXELS` (50 million) are refused before decoding.
- `CORAL_TCP` serves only `/v1/health` and `/v1/vision/detection` unless `CORAL_TCP_FULL=1`.
- Results, job and stats files are created mode 0640.
- Service unit runs as an unprivileged `coral` user with `UMask=0007`, `NoNewPrivileges`, `ProtectSystem=strict`,
  `ProtectHome=read-only`, `PrivateTmp`. Proxmox docs use socket mode 660 and a host-owned read-only watchdog status
  directory. The watchdog writes its status with `mktemp` and `mv -fT`.
- `get-models.sh` honours `CORAL_PYTHON`. Licensing: `THIRD_PARTY_NOTICES` credits the MIT decoder the YOLOv9 path follows;
  `pyproject.toml` uses an SPDX license expression and ships the license files.
- Second review:
  - **Fixed:** a `_bytes` key in a JSON body, or a `_bytes` form field, was taken as the uploaded image and so could name
    a file path, also on the restricted TCP face (only inside `CORAL_PATH_ROOTS`). Only a real `image` file part sets it now.
  - Bad input that still gave 500 now gives 400: a `path` that is not a string, a raw RGB `shape` that is not two positive
    sizes, `POST /v1/bench` with `seconds` of 0, below 0, over 60 or `nan`. A benchmark always times at least one run.
  - Two submissions of the same job id at the same moment: the second now gets 409 (the id is held while files are listed).
  - Rollback checks the previous version name in the pointer file. The watchdog skips its status line when the status
    directory is not owned by the user running it or is writable by group or others.
  - `pyproject.toml` and `coral_hub.__version__` say 0.1.5 (they still said 0.1.4). The job-id test also covers an absolute id.
  - `tests/smoke.py` sends its test variant inline instead of writing `/tmp/gh_variant.jpg` (which the sandboxed hub could
    not see). The packaging test skips the `tomllib` check on Python 3.10, which the package still supports.
  - Docs: the short install creates the `coral` user and installs the udev rule; INSTALL and PROXMOX-LXC say what the
    sandboxed unit was tested on (no Coral yet) and give a fallback drop-in; an empty `CORAL_PATH_ROOTS` allows no paths
    (it does not remove the fence); `background`, not `bulk`; the JPEG draft speed-up is a measured 4x (with hardware and
    date); the measured section names the host CPU; `THIRD_PARTY_NOTICES` names the dbro commit the license text is from;
    the path fence notes that the roots must be writable only by trusted users; `models.json` calls EfficientDet-Lite3 the
    most accurate of Google's USB detectors (not of all detectors).
- Docs: the ReLU-CLIP small-student figures (61.5% / 5.4 ms, 58.5% / 4.25 ms) now cite their exact source, the authors'
  `matrix.csv` and `latency_measured.csv` in the Hugging Face repository.

## 0.1.4
- Trained heads: small classifiers (softmax, or per-class sigmoid for multi-label) that run on the CPU over an embedding
  model's vector. `coral_hub/heads.py`; files `<CORAL_HEADS>/<name>/<ver>.npz` (plain arrays, no pickles) plus a pointer
  `<name>.json`. `PUT /v1/heads/{name}` installs a version only if the head's own gate record says `"pass": true`;
  `POST /v1/heads/{name}/rollback` returns to the previous version (one level); `GET /v1/heads` lists them.
- `/v1/infer`: `heads` (list or comma-separated string) applies heads to an embedding result; `return_vector`
  (`f16b64` = base64 float16, or `none`) shrinks the response for embedders.
- Two more ReLU-CLIP embedders in `models.json`, `reluclip_efflite0_vitl14` and `reluclip_mbv2_vitl14`. There are no prebuilt
  Edge TPU files for them: `scripts/get-models.sh --reluclip-small` fetches the sha256-checked int8 graphs and compiles them
  if `edgetpu_compiler` is installed (docs/COMPILING.md).
- Fix (open-source tree): a truncated or garbage `PUT /v1/heads/{name}` upload returns 400 instead of a 500.

## Open-source preparation (included in 0.1.4)
- `CORAL_DENY_PATTERNS`, default empty: input paths matching any comma-separated regex are refused with HTTP 403 and
  skipped by jobs.
- Optional throttle file: `CORAL_THROTTLE_FILE` (holds `throttle`) and `CORAL_PREP_WORKERS_THROTTLED`; `/v1/stats`
  reports `throttle_state`.
- Socket mode is configurable (`CORAL_SOCK_MODE`, default 660; was always 666). Default run directory `/run/coral`.
- `ai-edge-litert` is imported when the first model loads, so the package imports (and the unit tests run) without it.
- Fix: a YOLO request with `threshold` 1.0 (or 0.0) no longer fails with a division by zero.
- Console scripts `coral` and `coral-hub`; `pyproject.toml`; unit tests with a mocked TPU; install and Proxmox docs.

## 0.1.3
- ReLU-CLIP support: models with `"prep": "clip"` get CLIP-style preprocessing (shortest side bicubic resize, centre crop,
  CLIP mean/std) and return a 768-d CLIP-space vector.
- Zero-shot labels: `"textset": NAME` on `/v1/infer` returns the top-k labels of `<models>/text/NAME.npz`
  (L2-normalised on load, softmax at CLIP's logit scale 100; no pickles).

## 0.1.2
Not tagged in the original code comments; the features below were added between 0.1.1 and 0.1.3:
- Tiles for small objects (`"tiles": [cols, rows]`: full frame plus overlapping crops, boxes merged by per-label IoU).
- `fit` (`letterbox` / `stretch`) to override a model's natural input fit; raw RGB input (`rgb_b64` + `shape`).
- YOLOv9 Edge TPU decoding (DFL or ltrb boxes, sigmoid, NMS on the CPU) with letterboxed input.
- Stats: queue wait and latency percentiles per model, Prometheus `/metrics`.

## 0.1.1
- JPEG draft decoding now picks the smallest DCT scale that is still at least the model input size (was 2x), which cuts
  decode time for large photos.

## 0.1.0
- First version: one thread owns the Edge TPU; priority lanes (realtime, interactive, batch, background);
  model-affinity scheduling; unix-socket HTTP API (`/v1/infer`, `/v1/models`, `/v1/health`, `/v1/stats`);
  DeepStack-compatible `/v1/vision/detection`; resumable batch jobs; `coral` CLI; host watchdog.
