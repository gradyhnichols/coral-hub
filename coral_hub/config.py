"""Settings, all overridable by environment variables (set them in the systemd unit)."""
import os

MODELS_DIR = os.environ.get("CORAL_MODELS", "/opt/coral/models")
MANIFEST = os.environ.get("CORAL_MANIFEST", os.path.join(MODELS_DIR, "models.json"))
# Directory for the unix socket and the stats file. Under systemd, RuntimeDirectory=coral creates /run/coral.
# In an LXC container, point this at a bind mount that is NOT under /run (see docs/PROXMOX-LXC.md).
RUN_DIR = os.environ.get("CORAL_RUN_DIR", "/run/coral")
SOCK = os.environ.get("CORAL_SOCK", os.path.join(RUN_DIR, "hub.sock"))      # the API
SOCK_MODE = int(os.environ.get("CORAL_SOCK_MODE", "660"), 8)                  # octal; use 666 when callers run as other uids
STATS = os.environ.get("CORAL_STATS", os.path.join(RUN_DIR, "stats.json"))
JOBS = os.environ.get("CORAL_JOBS", "/var/lib/coral/jobs")
HEADS_DIR = os.environ.get("CORAL_HEADS", "/var/lib/coral/heads")   # trained heads (see heads.py)
# Optional throttle file. When it exists and holds the word "throttle", batch/background decoding drops to
# CORAL_PREP_WORKERS_THROTTLED threads, so a latency-sensitive neighbour on the same CPU keeps its cores.
THROTTLE_FILE = os.environ.get("CORAL_THROTTLE_FILE", "")
TCP = os.environ.get("CORAL_TCP", "")                    # "host:port" also listens on TCP; empty = unix socket only
DETECTOR = os.environ.get("CORAL_DETECTOR", "ssdlite_mobiledet_coco")   # default for the DeepStack-style endpoint
PREP_WORKERS = int(os.environ.get("CORAL_PREP_WORKERS", "3"))            # CPU decode threads for batch work
PREP_WORKERS_THROTTLED = int(os.environ.get("CORAL_PREP_WORKERS_THROTTLED", "1"))
PREP_LIVE = int(os.environ.get("CORAL_PREP_LIVE", "2"))                  # reserved decode threads for realtime/interactive
CPU_THREADS = int(os.environ.get("CORAL_CPU_THREADS", "2"))  # threads for the parts of a model the TPU can't run (e.g. box cleanup)
AFFINITY = int(os.environ.get("CORAL_AFFINITY", "32"))   # same-model requests in a row before other models get a turn
# Comma-separated regular expressions. Any input path that matches one is refused (HTTP 403) and skipped by jobs.
DENY_PATTERNS = [p for p in os.environ.get("CORAL_DENY_PATTERNS", "").split(",") if p]
# Colon-separated directories the hub may read input files from (jobs, "path" requests, list files, glob results). Every path is
# resolved with realpath first, so symlinks cannot lead out. "/" allows everything; an empty value allows nothing.
PATH_ROOTS = [r for r in os.environ.get("CORAL_PATH_ROOTS", "/opt/coral/testimg").split(":") if r]
MAX_PIXELS = int(os.environ.get("CORAL_MAX_PIXELS", "50000000"))   # images with more pixels are refused (decompression bombs)
MAX_TILES = 4                                                       # tiles per axis
TCP_FULL = os.environ.get("CORAL_TCP_FULL", "") == "1"             # TCP serves only /v1/health and /v1/vision/detection unless 1
PRIORITIES = {"realtime": 0, "interactive": 1, "batch": 2, "background": 3}
