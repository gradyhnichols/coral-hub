"""Output decoding on synthetic tensors: YOLOv9 (DFL and ltrb boxes), SSD post-processed detectors, classifiers, CLIP zero-shot."""
import numpy as np
import pytest

from conftest import stub_spec
from coral_hub import models

N = 84      # anchors of a 64x64 input: 8*8 (stride 8) + 4*4 (stride 16) + 2*2 (stride 32)


def yolo_outputs(box_channels, cell, cls, dist, nclass=3, quant=False):
    """Two (1, N, C) tensors in the Frigate 'yologeneric' layout with one confident anchor: stride-8 cell (row, col)."""
    logits = np.full((1, N, nclass), -10.0, np.float32)
    idx = cell[0] * 8 + cell[1]
    logits[0, idx, cls] = 6.0                                    # sigmoid(6) = 0.9975
    if box_channels == 64:                                       # DFL: 4 sides x 16 bins, peaked at the wanted distance
        boxes = np.zeros((1, N, 64), np.float32)
        for side, d in enumerate(dist):
            boxes[0, idx, side * 16 + d] = 30.0
    else:
        boxes = np.zeros((1, N, 4), np.float32)
        boxes[0, idx] = dist
    return logits, boxes, idx


def yolo_spec(box_channels, quant=None):
    qc, qb = quant or ((0.0, 0), (0.0, 0))
    outs = [{"shape": [1, N, 3], "quantization": qc, "index": 0}, {"shape": [1, N, box_channels], "quantization": qb, "index": 1}]
    return stub_spec("detect_yolo", 64, 64, outs, labels={0: "person", 1: "car", 2: "bus"})


def test_yolo_dfl_box_decoded_to_input_pixels():
    spec = yolo_spec(64)
    logits, boxes, _ = yolo_outputs(64, (3, 3), 1, (2, 2, 2, 2))
    res = models.decode(spec, [logits, boxes], (64, 64), threshold=0.5, scale=1.0)
    (o,) = res["objects"]
    assert o["label"] == "car" and o["id"] == 1 and o["score"] == pytest.approx(0.9975, abs=1e-3)
    assert o["box"] == [12, 12, 44, 44]                          # centre (3.5)*8 = 28, +/- 2 cells * 8 px
    assert o["box_norm"] == [0.1875, 0.1875, 0.6875, 0.6875]


def test_yolo_ltrb_variant_and_letterbox_scale():
    spec = yolo_spec(4)
    logits, boxes, _ = yolo_outputs(4, (3, 3), 0, (1.0, 1.0, 2.0, 2.0))
    # the model saw the frame at scale 0.5 (letterboxed): source pixels are model pixels / 0.5
    res = models.decode(spec, [logits, boxes], (128, 128), threshold=0.5, scale=0.5)
    (o,) = res["objects"]
    assert o["label"] == "person"
    assert o["box"] == [40, 40, 88, 88]                          # model box (20,20)-(44,44) -> /0.5


def test_yolo_stretch_scaling_when_no_letterbox_scale():
    spec = yolo_spec(4)
    logits, boxes, _ = yolo_outputs(4, (3, 3), 2, (1.0, 1.0, 1.0, 1.0))
    res = models.decode(spec, [logits, boxes], (256, 128), threshold=0.5, scale=None)      # orig is (width, height)
    (o,) = res["objects"]
    # x scales by 256/64 = 4, y by 128/64 = 2: model box (20,20,36,36)
    assert o["box"] == [80, 40, 144, 72] and o["label"] == "bus"


def test_yolo_boxes_clip_to_the_frame_and_threshold_filters():
    spec = yolo_spec(4)
    logits, boxes, _ = yolo_outputs(4, (0, 0), 0, (5.0, 5.0, 5.0, 5.0))       # sticks out past the top-left corner
    (o,) = models.decode(spec, [logits, boxes], (64, 64), threshold=0.5, scale=1.0)["objects"]
    assert o["box"][0] == 0 and o["box"][1] == 0
    assert models.decode(spec, [logits, boxes], (64, 64), threshold=0.999, scale=1.0)["objects"] == []


def test_yolo_nms_merges_duplicates_of_the_same_class_only():
    spec = yolo_spec(4)
    logits = np.full((1, N, 3), -10.0, np.float32)
    boxes = np.zeros((1, N, 4), np.float32)
    for idx, cls, sc in ((27, 1, 6.0), (28, 1, 4.0), (29, 2, 5.0)):         # neighbouring cells, nearly identical boxes
        logits[0, idx, cls] = sc
        boxes[0, idx] = (2, 2, 2, 2)
    objs = models.decode(spec, [logits, boxes], (64, 64), threshold=0.5, scale=1.0)["objects"]
    assert sorted((o["label"]) for o in objs) == ["bus", "car"]            # the weaker car is suppressed; the bus survives
    assert objs[0]["score"] >= objs[1]["score"]


def test_yolo_quantised_outputs_match_float():
    qc, qb = (0.1, 10), (0.05, -3)
    spec = yolo_spec(4, quant=(qc, qb))
    logits, boxes, _ = yolo_outputs(4, (3, 3), 1, (2.0, 2.0, 2.0, 2.0))
    ql = np.clip(np.round(logits / qc[0] + qc[1]), 0, 255).astype(np.uint8)
    qbx = np.clip(np.round(boxes / qb[0] + qb[1]), -128, 127).astype(np.int8)
    (o,) = models.decode(spec, [ql, qbx], (64, 64), threshold=0.5, scale=1.0)["objects"]
    assert o["label"] == "car" and o["box"] == [12, 12, 44, 44]


def test_yolo_nothing_above_threshold():
    spec = yolo_spec(64)
    res = models.decode(spec, [np.full((1, N, 3), -10.0, np.float32), np.zeros((1, N, 64), np.float32)], (64, 64), threshold=0.3, scale=1.0)
    assert res == {"objects": []}
    # extreme thresholds must not crash the sigmoid inverse
    quiet = [np.full((1, N, 3), -10.0, np.float32), np.zeros((1, N, 64), np.float32)]
    assert models.decode(spec, quiet, (64, 64), threshold=1.0, scale=1.0) == {"objects": []}
    assert "objects" in models.decode(spec, quiet, (64, 64), threshold=0.0, scale=1.0)     # everything passes; no crash


def ssd_spec(order):
    shapes = {"boxes": [1, 3, 4], "classes": [1, 3], "scores": [1, 3], "count": [1]}
    outs = [{"shape": shapes[k], "quantization": (0.0, 0), "index": i} for i, k in enumerate(order)]
    return stub_spec("detect", 320, 320, outs, labels={0: "person", 1: "bicycle"})


@pytest.mark.parametrize("order", [["boxes", "classes", "scores", "count"], ["boxes", "scores", "classes", "count"]])
def test_ssd_detect_finds_classes_by_value_not_position(order):
    data = {"boxes": np.array([[[0.1, 0.2, 0.5, 0.6], [0, 0, 1, 1], [0.0, 0.0, 0.2, 0.2]]], np.float32),
            "classes": np.array([[0, 2, 1]], np.float32), "scores": np.array([[0.9, 0.4, 0.7]], np.float32),
            "count": np.array([3], np.float32)}
    res = models.decode(ssd_spec(order), [data[k] for k in order], (200, 100), threshold=0.5)
    assert [(o["label"], o["score"]) for o in res["objects"]] == [("person", 0.9), ("bicycle", 0.7)]
    assert res["objects"][0]["box"] == [40, 10, 120, 50]         # normalised [ymin,xmin,ymax,xmax] -> pixels of a 200x100 frame
    assert res["objects"][0]["box_norm"] == [0.2, 0.1, 0.6, 0.5]


def test_classifier_top_k_and_dequantisation():
    outs = [{"shape": [1, 5], "quantization": (1 / 255, 0), "index": 0}]
    spec = stub_spec("classify", 224, 224, outs, labels={2: "cat", 3: "dog"})
    out = np.array([[0, 0, 255, 51, 2]], np.uint8)
    res = models.decode(spec, [out], (10, 10), top_k=2, threshold=0.3)
    assert [(l["label"], l["score"]) for l in res["labels"]] == [("cat", 1.0), ("dog", 0.2)]


def test_embedding_is_l2_normalised():
    outs = [{"shape": [1, 4], "quantization": (0.1, 0), "index": 0}]
    spec = stub_spec("embed", 224, 224, outs)
    res = models.decode(spec, [np.array([[30, 40, 0, 0]], np.int8)], (10, 10))
    assert res["dims"] == 4 and res["vector"] == [0.6, 0.8, 0.0, 0.0]


def test_pose_and_segmentation_decode():
    pose = stub_spec("pose", 192, 192, [{"shape": [1, 1, 17, 3], "quantization": (0.0, 0), "index": 0}])
    kp = np.zeros((1, 1, 17, 3), np.float32)
    kp[0, 0, 0] = (0.25, 0.5, 0.9)
    res = models.decode(pose, [kp], (10, 10))
    assert res["keypoints"][0] == {"name": "nose", "y": 0.25, "x": 0.5, "score": 0.9} and len(res["keypoints"]) == 17
    seg = stub_spec("segment", 4, 4, [{"shape": [1, 4, 4], "quantization": (0.0, 0), "index": 0}], labels={0: "background", 15: "person"})
    m = np.zeros((1, 4, 4), np.int64)
    m[0, :2] = 15
    res = models.decode(seg, [m], (4, 4))
    assert res["classes"][0]["share"] == 0.5 and {c["label"] for c in res["classes"]} == {"background", "person"}


# ---------------------------------------------------------------- CLIP-space zero-shot (textsets)
def write_textset(models_dir, name, embs, labels, key="embs"):
    (models_dir / "text").mkdir(exist_ok=True)
    np.savez(models_dir / "text" / (name + ".npz"), **{key: np.array(embs, np.float32), "labels": np.array(labels)})


def test_zero_shot_ranks_labels_and_softmaxes(models_dir):
    write_textset(models_dir, "t", [[1, 0, 0, 0], [0, 1, 0, 0], [7, 7, 0, 0]], ["a", "b", "c"])   # last row unnormalised
    out = models.zero_shot([1, 0, 0, 0], "t", top_k=2)
    assert [r["label"] for r in out] == ["a", "c"]
    assert out[0]["cos"] == pytest.approx(1.0, abs=1e-3) and out[1]["cos"] == pytest.approx(0.7071, abs=1e-3)
    assert out[0]["p"] > 0.99 and 0 <= out[1]["p"] < 0.01       # logit scale 100 makes the top label dominate


def test_textset_accepts_text_emb_key(models_dir):
    write_textset(models_dir, "demo", [[0, 1]], ["only"], key="text_emb")
    assert models.zero_shot([0, 1], "demo")[0]["label"] == "only"


def test_textset_rejects_bad_names_and_pickles(models_dir):
    with pytest.raises(ValueError):
        models.textset("../escape")
    with pytest.raises(ValueError):
        models.textset("")
    (models_dir / "text").mkdir()
    np.savez(models_dir / "text" / "pk.npz", embs=np.eye(2, dtype=np.float32), labels=np.array([{"x": 1}, {"y": 2}], dtype=object))
    with pytest.raises(ValueError):                              # object arrays need pickle, which is refused
        models.textset("pk")
