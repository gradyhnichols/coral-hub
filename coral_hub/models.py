"""Model registry, image preparation (CPU side) and output decoding for every task the hub serves."""
import io
import json
import os
import re
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from . import config

Image.MAX_IMAGE_PIXELS = config.MAX_PIXELS


def _open(src):
    """Open an image from bytes or a path, refusing anything over CORAL_MAX_PIXELS before it is decoded."""
    try:
        im = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    except Image.DecompressionBombError as e:
        raise ValueError("image too large") from e
    if im.size[0] * im.size[1] > config.MAX_PIXELS:
        raise ValueError("image too large: %d x %d pixels (limit %d)" % (im.size[0], im.size[1], config.MAX_PIXELS))
    return im


def _raw(src):
    """("rgb", [h, w], bytes) to an h x w x 3 uint8 array: two positive sizes within CORAL_MAX_PIXELS that match the bytes."""
    shape = src[1]
    if not (isinstance(shape, (list, tuple)) and len(shape) == 2):
        raise ValueError("shape must be [h, w]")
    h, w = int(shape[0]), int(shape[1])
    if h < 1 or w < 1 or h * w > config.MAX_PIXELS:
        raise ValueError("bad shape [%d, %d] (each side at least 1, at most %d pixels)" % (h, w, config.MAX_PIXELS))
    return np.frombuffer(src[2], dtype=np.uint8).reshape(h, w, 3), (w, h)


TASK_RULES = [
    (r"ssd|mobiledet|efficientdet|detect|yolo", "detect"),
    (r"movenet|posenet|pose", "pose"),
    (r"deeplab|segment", "segment"),
    (r"embedding_extractor|embed", "embed"),
    (r"l2norm", "classify"),
    (r".", "classify"),
]
LABEL_RULES = [
    (r"inat_bird", "inat_bird_labels.txt"),
    (r"inat_plant", "inat_plant_labels.txt"),
    (r"inat_insect", "inat_insect_labels.txt"),
    (r"_face_", "face_labels.txt"),
    (r"coco|ssd|mobiledet|efficientdet", "coco_labels.txt"),
    (r"mobilenet|efficientnet|inception", "imagenet_labels.txt"),
]
KEYPOINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
             "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
             "left_knee", "right_knee", "left_ankle", "right_ankle"]


def read_labels(path):
    labels = {}
    if not path or not os.path.exists(path):
        return labels
    for i, line in enumerate(open(path, encoding="utf-8")):
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(\d+)\s+(.+)$", line)
        if m:
            labels[int(m.group(1))] = m.group(2).strip()
        else:
            labels[i] = line
    return labels


class ModelSpec:
    """One compiled model. The executor fills interp/input details when it first loads the model."""

    def __init__(self, name, file, task, labels=None, notes=""):
        self.name, self.file, self.task, self.labels_file, self.notes = name, file, task, labels, notes
        self.labels = read_labels(os.path.join(config.MODELS_DIR, labels)) if labels else {}
        self.interp = None
        self.inp = None      # input tensor details
        self.outs = None     # output tensor details
        self.h = self.w = None
        self.load_ms = None
        self.letterbox = task == "detect_yolo"   # YOLO models were trained on letterboxed (aspect-kept) inputs
        self.anchors = self.strides = None       # YOLO anchor grid, built on first decode
        self.prep = None                         # v0.1.3 'clip': short-side bicubic + centre crop + CLIP mean/std (ReLU-CLIP)

    def describe(self):
        d = {"name": self.name, "task": self.task, "file": self.file, "labels": len(self.labels),
             "loaded": self.interp is not None, "notes": self.notes,
             "size_kb": os.path.getsize(os.path.join(config.MODELS_DIR, self.file)) // 1024}
        if self.h:
            d["input"] = [self.h, self.w]
            d["input_dtype"] = str(np.dtype(self.inp["dtype"]))
            d["outputs"] = [[int(s) for s in o["shape"]] for o in self.outs]
        if self.load_ms is not None:
            d["load_ms"] = round(self.load_ms, 1)
        return d


def discover():
    manifest = json.load(open(config.MANIFEST)) if os.path.exists(config.MANIFEST) else {}
    specs = {}
    for f in sorted(os.listdir(config.MODELS_DIR)):
        if not f.endswith("_edgetpu.tflite"):
            continue
        name = re.sub(r"(_(quant|postprocess|ptq|qat))*_edgetpu\.tflite$", "", f).replace("_quant_", "_")
        m = manifest.get(name, {})
        if m.get("disabled"):
            continue
        task = m.get("task") or next(t for rx, t in TASK_RULES if re.search(rx, f))
        labels = m.get("labels") if "labels" in m else next((l for rx, l in LABEL_RULES if re.search(rx, f)), None)
        if task in ("pose", "segment", "embed") and "labels" not in m:
            labels = None
        specs[name] = ModelSpec(name, f, task, labels, m.get("notes", ""))
        specs[name].prep = m.get("prep")
    return specs


# ---------------------------------------------------------------- CPU side: image in, tensor out
def load_image(src, size):
    """src: bytes or a path. Returns (uint8 array h x w x 3 at the model size, (orig_w, orig_h)).
    JPEGs decode at a reduced scale first (DCT scaling via draft): a 12 MP phone photo needed for a
    320 px model decodes several times faster, which keeps the TPU fed with little CPU (power)."""
    if isinstance(src, tuple) and src[0] == "rgb":      # raw pixels from a caller that already decoded the frame
        a, (w, h) = _raw(src)
        if (w, h) == tuple(size):
            return a, (w, h)
        return np.asarray(Image.fromarray(a).resize(size, Image.BILINEAR), dtype=np.uint8), (w, h)
    im = _open(src)
    w0, h0 = im.size
    try:
        orient = im.getexif().get(0x0112, 1)
    except Exception:
        orient = 1
    if orient in (5, 6, 7, 8):
        w0, h0 = h0, w0
    if im.format == "JPEG":
        im.draft("RGB", tuple(size))   # v0.1.1: decode at the smallest DCT scale still >= the model size (was 2x)
    im = ImageOps.exif_transpose(im).convert("RGB").resize(size, Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8), (w0, h0)


def load_rgb(src):
    """Full-resolution RGB uint8 with EXIF orientation applied (for tiled detection). Returns (array, (w, h))."""
    if isinstance(src, tuple) and src[0] == "rgb":
        return _raw(src)
    im = _open(src)
    im = ImageOps.exif_transpose(im).convert("RGB")
    return np.asarray(im, dtype=np.uint8), im.size


def letterbox_rgb(a, size, pad=114):
    """Resize keeping the aspect ratio into a size[0] x size[1] canvas, top-left aligned, grey padding.
    Returns (canvas, scale): a model pixel = scale x a source pixel."""
    h0, w0 = a.shape[:2]
    s = min(size[0] / w0, size[1] / h0)
    nw, nh = max(1, int(round(w0 * s))), max(1, int(round(h0 * s)))
    out = np.full((size[1], size[0], 3), pad, np.uint8)
    out[:nh, :nw] = np.asarray(Image.fromarray(np.ascontiguousarray(a)).resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    return out, s


def load_letterbox(src, size):
    """Like load_image, but aspect-kept (for YOLO). Returns (canvas, (orig_w, orig_h), scale)."""
    if isinstance(src, tuple) and src[0] == "rgb":
        a, orig = load_rgb(src)
        c, s = letterbox_rgb(a, size)
        return c, orig, s
    im = _open(src)
    w0, h0 = im.size
    try:
        orient = im.getexif().get(0x0112, 1)
    except Exception:
        orient = 1
    if orient in (5, 6, 7, 8):
        w0, h0 = h0, w0
    if im.format == "JPEG":
        im.draft("RGB", tuple(size))
    a = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    c, _ = letterbox_rgb(a, size)
    return c, (w0, h0), min(size[0] / w0, size[1] / h0)


def resize_rgb(a, size):
    return np.asarray(Image.fromarray(np.ascontiguousarray(a)).resize(tuple(size), Image.BILINEAR), dtype=np.uint8)


CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def load_clip(src, s):
    """v0.1.3 CLIP-style input (ReLU-CLIP's preprocessing.json): shortest side to s, bicubic, long side TRUNCATED like
    torchvision Resize; centre crop with the offset ROUNDED like CenterCrop. Big JPEGs decode at a reduced DCT scale
    first, never below 2s on the short side. Returns (uint8 s x s x 3, (orig_w, orig_h))."""
    if isinstance(src, tuple) and src[0] == "rgb":
        a, orig = load_rgb(src)
        im = Image.fromarray(np.ascontiguousarray(a))
    else:
        im = _open(src)
        w0, h0 = im.size
        try:
            orient = im.getexif().get(0x0112, 1)
        except Exception:
            orient = 1
        orig = (h0, w0) if orient in (5, 6, 7, 8) else (w0, h0)
        if im.format == "JPEG":
            im.draft("RGB", (2 * s, 2 * s))
        im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    nw, nh = (s, int(s * h / w)) if w <= h else (int(s * w / h), s)
    im = im.resize((nw, nh), Image.BICUBIC)
    left, top = int(round((nw - s) / 2.0)), int(round((nh - s) / 2.0))
    return np.asarray(im.crop((left, top, left + s, top + s)), dtype=np.uint8), orig


_TEXTSETS: dict[str, Any] = {}


def textset(name):
    """Zero-shot label sets for CLIP-space embedders: <models>/text/<name>.npz holding 'embs' (or 'text_emb') and
    'labels' as plain arrays (no pickles). Rows are L2-normalised on load (some sets ship unnormalised)."""
    if name not in _TEXTSETS:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name or ""):
            raise ValueError("bad textset name")
        z = np.load(os.path.join(config.MODELS_DIR, "text", name + ".npz"), allow_pickle=False)
        t = z["embs" if "embs" in z.files else "text_emb"].astype(np.float32)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
        _TEXTSETS[name] = (t, [str(x) for x in z["labels"]])
    return _TEXTSETS[name]


def zero_shot(vec, name, top_k=5, scale=100.0):
    """Cosine of an L2-normalised CLIP-space vector against a textset; p = softmax at CLIP's logit scale."""
    t, labels = textset(name)
    sims = t @ np.asarray(vec, np.float32)
    p = np.exp(scale * (sims - sims.max()))
    p /= p.sum()
    return [{"label": labels[i], "cos": round(float(sims[i]), 4), "p": round(float(p[i]), 4)} for i in np.argsort(-sims)[:top_k]]


def tile_regions(W, H, cols, rows, overlap=0.2):
    """A cols x rows grid of crops that overlap by `overlap` of a tile, covering the whole frame."""
    if cols <= 1 and rows <= 1:
        return []
    tw, th = W / (cols - (cols - 1) * overlap), H / (rows - (rows - 1) * overlap)
    out = []
    for r in range(rows):
        for c in range(cols):
            x0, y0 = int(round(c * tw * (1 - overlap))), int(round(r * th * (1 - overlap)))
            out.append((x0, y0, min(W, int(round(x0 + tw))), min(H, int(round(y0 + th)))))
    return out


def box_iou(a, b):
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def merge_boxes(objs, iou=0.5):
    """Duplicates from overlapping crops: per label, a box overlapping a higher-scoring one by IoU >= iou is dropped."""
    keep = []
    for o in sorted(objs, key=lambda o: -o["score"]):
        if all(o["label"] != k["label"] or box_iou(o["box"], k["box"]) < iou for k in keep):
            keep.append(o)
    return keep


def to_input(spec, arr):
    """Put a uint8 RGB image into the dtype and value range the compiled model expects."""
    dt = spec.inp["dtype"]
    scale, zero = spec.inp["quantization"]
    if spec.prep == "clip":                        # float CLIP normalisation, then the model's own input quantisation
        x = (arr.astype(np.float32) / 255.0 - CLIP_MEAN) / CLIP_STD
        lo, hi = (-128, 127) if dt == np.int8 else (0, 255)
        return np.clip(np.round(x / scale + zero), lo, hi).astype(dt)[np.newaxis, ...]
    x = arr
    # Google's classifiers were trained on [-1, 1]; when the input quantization is not exactly that
    # mapping, re-normalize (same rule as pycoral's classify example, mean = std = 128).
    if (spec.task in ("classify", "embed") and dt == np.uint8 and scale
            and not (abs(scale * 128 - 1) < 1e-5 and abs(128 - zero) < 1e-5)):
        x = np.clip((arr.astype(np.float32) - 128) / (128 * scale) + zero, 0, 255).astype(np.uint8)
    if dt == np.int8:
        x = (arr.astype(np.int16) - 128).astype(np.int8)
    return x[np.newaxis, ...]


# ---------------------------------------------------------------- outputs to answers
def dequant(arr, q):
    scale, zero = q
    if scale and arr.dtype in (np.uint8, np.int8, np.int16, np.int32):
        return (arr.astype(np.float32) - zero) * scale
    return arr.astype(np.float32)


def _yolo_anchors(spec):
    if spec.anchors is None:
        anchors, strides = [], []
        for st in (8, 16, 32):
            gy, gx = np.meshgrid(np.arange(spec.h // st, dtype=np.float32), np.arange(spec.w // st, dtype=np.float32), indexing="ij")
            anchors.append(np.stack((gx.ravel(), gy.ravel()), 1) + 0.5)
            strides.append(np.full((gx.size, 1), st, np.float32))
        spec.anchors, spec.strides = np.concatenate(anchors), np.concatenate(strides)
    return spec.anchors, spec.strides


def nms_np(boxes, scores, iou=0.45):
    order, keep = np.argsort(-scores), []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        r = order[1:]
        xx1, yy1 = np.maximum(boxes[i, 0], boxes[r, 0]), np.maximum(boxes[i, 1], boxes[r, 1])
        xx2, yy2 = np.minimum(boxes[i, 2], boxes[r, 2]), np.minimum(boxes[i, 3], boxes[r, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        order = r[inter / (area(boxes[i]) + area(boxes[r]) - inter + 1e-9) < iou]
    return keep


def decode_yolo(spec, outputs, orig, threshold=0.3, scale=None, iou=0.45, max_det=100):
    """YOLOv9 Edge TPU models (Frigate 0.17 'yologeneric' layout; the decoding follows the MIT-licensed plugin of dbro/frigate-detector-edgetpu-yolo9, Copyright (c) 2025 Dan Brown, see THIRD_PARTY_NOTICES; the weights themselves are GPL-3.0): two
    (1, N, C) outputs, class logits (C = classes) and boxes as DFL bins (C = 64 = 4 sides x 16) or ltrb distances
    (C = 4). Sigmoid, box decode and NMS run here on the CPU; candidates below the threshold are dropped while still
    quantised, so the CPU only decodes the few that matter."""
    det = spec.outs
    bi = next((i for ch in (64, 4) for i, d in enumerate(det) if len(d["shape"]) == 3 and d["shape"][2] == ch), None)
    ci = next(i for i, d in enumerate(det) if i != bi and len(d["shape"]) == 3 and d["shape"][2] > 1)
    sq = outputs[ci][0]
    s_scale, s_zero = det[ci]["quantization"]
    threshold = min(max(threshold, 1e-6), 1 - 1e-6)      # keep the inverse sigmoid finite for 0 and 1
    lmin = float(np.log(threshold / (1 - threshold)))
    if s_scale:
        mask = sq.max(1) >= (lmin / s_scale + s_zero)
        logits = (sq[mask].astype(np.float32) - s_zero) * s_scale
    else:
        logits = sq.astype(np.float32)
        mask = logits.max(1) >= lmin
        logits = logits[mask]
    if not mask.any():
        return {"objects": []}
    cls = logits.argmax(1)
    score = 1.0 / (1.0 + np.exp(-logits[np.arange(len(cls)), cls]))
    b_scale, b_zero = det[bi]["quantization"]
    bx = outputs[bi][0][mask].astype(np.float32)
    if b_scale:
        bx = (bx - b_zero) * b_scale
    if bx.shape[1] == 4:
        dist = np.maximum(bx, 0.0)
    else:
        d = bx.reshape(-1, 4, 16)
        d = np.exp(d - d.max(2, keepdims=True))
        dist = (d / d.sum(2, keepdims=True)) @ np.arange(16, dtype=np.float32)
    anchors, strides = _yolo_anchors(spec)
    a, st = anchors[mask], strides[mask]
    boxes = np.concatenate(((a - dist[:, :2]) * st, (a + dist[:, 2:]) * st), 1)    # model input pixels
    w0, h0 = orig
    if scale:
        boxes /= scale
    else:
        boxes[:, [0, 2]] *= w0 / spec.w
        boxes[:, [1, 3]] *= h0 / spec.h
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w0)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h0)
    objs = []
    for c in np.unique(cls):
        idx = np.nonzero(cls == c)[0]
        for k in nms_np(boxes[idx], score[idx], iou):
            i = idx[k]
            x1, y1, x2, y2 = (float(v) for v in boxes[i])
            objs.append({"label": spec.labels.get(int(c), str(int(c))), "id": int(c), "score": round(float(score[i]), 4),
                         "box": [round(x1), round(y1), round(x2), round(y2)],
                         "box_norm": [round(x1 / w0, 4), round(y1 / h0, 4), round(x2 / w0, 4), round(y2 / h0, 4)]})
    objs.sort(key=lambda o: -o["score"])
    return {"objects": objs[:max_det]}


def decode(spec, outputs, orig, top_k=5, threshold=0.3, scale=None):
    task = spec.task
    if task == "detect_yolo":
        return decode_yolo(spec, outputs, orig, threshold, scale)
    if task == "classify":
        p = dequant(outputs[0][0], spec.outs[0]["quantization"]).ravel()
        idx = np.argsort(-p)[:top_k]
        return {"labels": [{"id": int(i), "label": spec.labels.get(int(i), str(int(i))), "score": round(float(p[i]), 4)}
                           for i in idx if p[i] >= min(threshold, 0.05)]}
    if task == "detect":
        arrs = [dequant(o[0], d["quantization"]) for o, d in zip(outputs, spec.outs, strict=False)]
        boxes = next(a for a in arrs if a.ndim == 2 and a.shape[-1] == 4)
        count_arr = next((a for a in arrs if a.size == 1), None)
        rest = [a for a in arrs if a is not boxes and a is not count_arr]
        a, b = rest[0], rest[1]
        # Which [N] array is the class ids? Ids are whole numbers; scores are fractions in [0, 1]. Output order
        # differs between TF1 and TF2 exports, so decide by the values, not the position.
        is_int = lambda x: bool(np.allclose(x, np.round(x)))
        if (is_int(b) and not is_int(a)) or (is_int(a) and is_int(b) and a.max() <= 1 < b.max()):
            a, b = b, a
        classes, scores = a, b
        n = int(count_arr.ravel()[0]) if count_arr is not None else len(scores)
        w0, h0 = orig
        objs = []
        for i in range(min(n, len(scores))):
            s = float(scores[i])
            if s < threshold:
                continue
            y1, x1, y2, x2 = [float(v) for v in np.clip(boxes[i], 0, 1)]
            c = int(round(float(classes[i])))
            objs.append({"label": spec.labels.get(c, str(c)), "id": c, "score": round(s, 4),
                         "box": [round(x1 * w0), round(y1 * h0), round(x2 * w0), round(y2 * h0)],
                         "box_norm": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]})
        return {"objects": objs}
    if task == "pose":
        k = dequant(outputs[0], spec.outs[0]["quantization"]).reshape(-1, 3)
        return {"keypoints": [{"name": KEYPOINTS[i] if i < len(KEYPOINTS) else str(i), "y": round(float(y), 4),
                               "x": round(float(x), 4), "score": round(float(s), 4)} for i, (y, x, s) in enumerate(k)]}
    if task == "segment":
        m = outputs[0][0]
        if m.ndim == 3:
            m = np.argmax(m, axis=-1)
        ids, counts = np.unique(m, return_counts=True)
        tot = counts.sum()
        return {"classes": [{"id": int(i), "label": spec.labels.get(int(i), str(int(i))), "share": round(float(c) / tot, 4)}
                            for i, c in sorted(zip(ids, counts, strict=False), key=lambda t: -t[1])][:top_k]}
    if task == "embed":
        v = dequant(outputs[0][0], spec.outs[0]["quantization"]).ravel()
        v = v / (np.linalg.norm(v) or 1.0)
        return {"dims": int(v.size), "vector": [round(float(a), 5) for a in v]}
    return {"raw_shapes": [list(o.shape) for o in outputs]}
