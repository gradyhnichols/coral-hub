"""Trained heads (v0.1.4): small classifiers that run on the CPU over an embedder's vector (e.g. ReLU-CLIP's 768-d).

Layout under config.HEADS_DIR:   <name>/<ver>.npz   and the pointer   <name>.json {"ver", "sha256", "prev", "t"}
npz fields (plain arrays, no pickles): W [D,K] float32, b [K] float32, T scalar temperature (default 1), classes [K] unicode,
multi 0/1 (sigmoid per class instead of softmax), model (the embedder it was trained on), gate (JSON text; must say "pass": true).
A head goes live only through put(), which refuses anything without a passing gate; rollback() returns to the previous version."""
import base64
import hashlib
import io
import json
import os
import re
import time
import zipfile
from typing import Any

import numpy as np

from . import config

_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_VER = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_CACHE: dict[str, Any] = {}


def _ptr(name):
    if not _NAME.fullmatch(name or ""):
        raise ValueError("bad head name")
    return os.path.join(config.HEADS_DIR, name + ".json")


def _check(z):
    W, b = z["W"].astype(np.float32), z["b"].astype(np.float32)
    classes = [str(c) for c in z["classes"]]
    if W.ndim != 2 or W.shape[1] != len(classes) or b.shape != (len(classes),) or not classes:
        raise ValueError("bad head shape: W %s, b %s, %d classes" % (W.shape, b.shape, len(classes)))
    T = float(z["T"]) if "T" in z.files else 1.0
    gate = json.loads(str(z["gate"])) if "gate" in z.files else {}
    return {"W": W, "b": b, "T": T if T > 0 else 1.0, "classes": classes,
            "multi": bool(int(z["multi"])) if "multi" in z.files else False,
            "model": str(z["model"]) if "model" in z.files else "", "gate": gate}


def load(name):
    p = _ptr(name)
    st = os.stat(p)
    c = _CACHE.get(name)
    if c and c[0] == st.st_mtime_ns:
        return c[1]
    ptr = json.load(open(p))
    if not _VER.fullmatch(ptr.get("ver", "")):
        raise ValueError("bad head version")
    h = _check(np.load(os.path.join(config.HEADS_DIR, name, ptr["ver"] + ".npz"), allow_pickle=False))
    h["ver"] = ptr["ver"]
    _CACHE[name] = (st.st_mtime_ns, h)
    return h


def apply(vec, name, model="", top_k=5):
    h = load(name)
    if h["model"] and model and h["model"] != model:
        raise ValueError("head %s was trained on %s, not %s" % (name, h["model"], model))
    x = np.asarray(vec, np.float32)
    if x.shape[0] != h["W"].shape[0]:
        raise ValueError("head %s expects %d-d vectors, got %d" % (name, h["W"].shape[0], x.shape[0]))
    z = (x @ h["W"] + h["b"]) / h["T"]
    if h["multi"]:
        p = 1.0 / (1.0 + np.exp(-z))
    else:
        p = np.exp(z - z.max())
        p /= p.sum()
    order = np.argsort(-p)
    i = int(order[0])
    return {"label": h["classes"][i], "p": round(float(p[i]), 4), "ver": h["ver"],
            "probs": {h["classes"][j]: round(float(p[j]), 4) for j in order[:max(1, top_k)]}}


def list_all():
    out = []
    if not os.path.isdir(config.HEADS_DIR):
        return out
    for f in sorted(os.listdir(config.HEADS_DIR)):
        if not f.endswith(".json") or f.endswith(".history.json"):
            continue
        name = f[:-5]
        try:
            h = load(name)
            ptr = json.load(open(_ptr(name)))
            out.append({"name": name, "ver": h["ver"], "classes": h["classes"], "multi": h["multi"], "model": h["model"],
                        "dim": int(h["W"].shape[0]), "prev": ptr.get("prev"), "t": ptr.get("t"),
                        "gate": {k: h["gate"].get(k) for k in ("pass", "n_blind", "acc", "baseline_acc", "delta", "p_value") if k in h["gate"]}})
        except Exception as e:
            out.append({"name": name, "error": repr(e)[:160]})
    return out


def _write_ptr(name, ver, sha, prev):
    tmp = _ptr(name) + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"ver": ver, "sha256": sha, "prev": prev, "t": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    os.replace(tmp, _ptr(name))
    _CACHE.pop(name, None)


MAX_MEMBERS, MAX_UNPACKED = 16, 64 * 2 ** 20


def _zip_guard(raw):
    """Refuse zip bombs before numpy opens the archive: few members, bounded unpacked size."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            infos = z.infolist()
    except zipfile.BadZipFile as e:
        raise ValueError("not an npz file") from e
    if len(infos) > MAX_MEMBERS or sum(i.file_size for i in infos) > MAX_UNPACKED:
        raise ValueError("npz too large: at most %d members and %d MiB unpacked" % (MAX_MEMBERS, MAX_UNPACKED >> 20))


def put(name, ver, npz_b64):
    """Install a new version and point to it - only when its own gate record says it beat the baseline."""
    _ptr(name)                                       # validates the name before anything touches the disk
    if not _VER.fullmatch(ver or ""):
        raise ValueError("bad version")
    raw = base64.b64decode(npz_b64)
    _zip_guard(raw)
    h = _check(np.load(io.BytesIO(raw), allow_pickle=False))
    if h["gate"].get("pass") is not True:
        raise PermissionError("gate did not pass: a head goes live only after it beats the baseline on blind tests")
    os.makedirs(os.path.join(config.HEADS_DIR, name), exist_ok=True)
    dst = os.path.join(config.HEADS_DIR, name, ver + ".npz")
    if os.path.exists(dst):
        raise ValueError("version %s of %s already exists" % (ver, name))
    with open(dst + ".tmp", "wb") as f:
        f.write(raw)
    os.replace(dst + ".tmp", dst)
    prev = None
    if os.path.exists(_ptr(name)):
        prev = json.load(open(_ptr(name))).get("ver")
    _write_ptr(name, ver, hashlib.sha256(raw).hexdigest(), prev)
    return {"name": name, "ver": ver, "prev": prev, "classes": h["classes"], "gate": h["gate"]}


def rollback(name):
    ptr = json.load(open(_ptr(name)))
    prev = ptr.get("prev")
    if not isinstance(prev, str) or not _VER.fullmatch(prev) or not os.path.exists(os.path.join(config.HEADS_DIR, name, prev + ".npz")):
        raise ValueError("no previous version of %s to roll back to" % name)
    raw = open(os.path.join(config.HEADS_DIR, name, prev + ".npz"), "rb").read()
    _write_ptr(name, prev, hashlib.sha256(raw).hexdigest(), None)
    return {"name": name, "ver": prev, "rolled_back_from": ptr.get("ver")}
