"""Trained heads (v0.1.4): put (gate enforced), apply, list, rollback, and their use through Hub.infer and the HTTP API."""
import base64
import io
import json

import numpy as np
import pytest

from coral_hub import heads as H

CLASSES = ["day", "night", "twilight"]


def npz(W, b, classes, gate, multi=0, model="reluclip_efflite4_vitl14", T=1.0, as_b64=True):
    buf = io.BytesIO()
    np.savez(buf, W=np.asarray(W, np.float32), b=np.asarray(b, np.float32), T=np.float32(T), classes=np.array(classes),
             multi=np.int8(multi), model=np.array(model), gate=np.array(json.dumps(gate)))
    return base64.b64encode(buf.getvalue()).decode() if as_b64 else buf.getvalue()


@pytest.fixture
def W():
    return np.random.default_rng(0).normal(size=(768, 3)).astype(np.float32)


def toward(W, k):
    return W[:, k] / np.linalg.norm(W[:, k])


def test_gate_must_pass_before_a_head_goes_live(heads_dir, W):
    for gate in ({"pass": False}, {}, {"pass": "yes"}):
        with pytest.raises(PermissionError):
            H.put("light", "v1", npz(W, [0, 0, 0], CLASSES, gate))
    assert not (heads_dir / "light.json").exists()
    r = H.put("light", "v1", npz(W, [0, 0, 0], CLASSES, {"pass": True, "n_blind": 120, "acc": 0.9}))
    assert r["ver"] == "v1" and r["prev"] is None and r["classes"] == CLASSES


def test_apply_picks_the_class_the_vector_points_at(heads_dir, W):
    H.put("light", "v1", npz(W, [0, 0, 0], CLASSES, {"pass": True}))
    r = H.apply(toward(W, 1), "light", "reluclip_efflite4_vitl14", top_k=2)
    assert r["label"] == "night" and r["ver"] == "v1" and len(r["probs"]) == 2 and abs(sum(r["probs"].values()) - 1) < 0.5


def test_new_version_then_rollback_one_level(heads_dir, W):
    x = toward(W, 1)
    H.put("light", "v1", npz(W, [0, 0, 0], CLASSES, {"pass": True}))
    assert H.put("light", "v2", npz(-W, [0, 0, 0], CLASSES, {"pass": True}))["prev"] == "v1"
    assert H.apply(x, "light")["ver"] == "v2" and H.apply(x, "light")["label"] != "night"
    assert H.rollback("light") == {"name": "light", "ver": "v1", "rolled_back_from": "v2"}
    assert H.apply(x, "light")["ver"] == "v1" and H.apply(x, "light")["label"] == "night"
    with pytest.raises(ValueError, match="no previous"):
        H.rollback("light")                                  # only one level of history is kept


def test_duplicate_version_is_refused(heads_dir, W):
    H.put("light", "v1", npz(W, [0, 0, 0], CLASSES, {"pass": True}))
    with pytest.raises(ValueError, match="already exists"):
        H.put("light", "v1", npz(W, [0, 0, 0], CLASSES, {"pass": True}))


def test_model_and_dimension_mismatch(heads_dir, W):
    H.put("light", "v1", npz(W, [0, 0, 0], CLASSES, {"pass": True}))
    with pytest.raises(ValueError, match="trained on"):
        H.apply(toward(W, 1), "light", "some_other_model")
    with pytest.raises(ValueError, match="768-d"):
        H.apply(np.ones(10), "light")


def test_multi_label_head_uses_independent_sigmoids(heads_dir, W):
    H.put("cam", "v1", npz(W, [0, 0, 0], ["blur", "dark", "frozen"], {"pass": True}, multi=1))
    m = H.apply(toward(W, 0), "cam", top_k=3)
    assert len(m["probs"]) == 3 and all(0 < p <= 1 for p in m["probs"].values())
    assert m["probs"]["blur"] > 0.99 and abs(sum(m["probs"].values()) - 1) > 0.01      # not a softmax: sums to about 2


def test_temperature_softens_probabilities(heads_dir, W):
    H.put("a", "v1", npz(W, [0, 0, 0], CLASSES, {"pass": True}, T=1.0))
    H.put("b", "v1", npz(W, [0, 0, 0], CLASSES, {"pass": True}, T=20.0))
    assert H.apply(toward(W, 1), "b")["p"] < H.apply(toward(W, 1), "a")["p"]


def test_bad_names_versions_and_files_are_rejected(heads_dir, W):
    good = npz(W, [0, 0, 0], CLASSES, {"pass": True})
    for name in ("../x", "a/b", "", "x" * 65):
        with pytest.raises(ValueError):
            H.apply(np.ones(768), name)
    with pytest.raises(ValueError, match="bad version"):
        H.put("light", "../v1", good)
    with pytest.raises(ValueError, match="bad head shape"):
        H.put("light", "v1", npz(W, [0, 0], CLASSES, {"pass": True}))               # b has 2 entries for 3 classes
    with pytest.raises(Exception):                                                     # not an npz at all
        H.put("light", "v1", base64.b64encode(b"not a zip").decode())


def test_pickled_arrays_are_refused(heads_dir):
    buf = io.BytesIO()
    np.savez(buf, W=np.zeros((2, 2), np.float32), b=np.zeros(2, np.float32), classes=np.array([{"a": 1}, {"b": 2}], dtype=object),
             gate=np.array(json.dumps({"pass": True})))
    with pytest.raises(ValueError):
        H.put("evil", "v1", base64.b64encode(buf.getvalue()).decode())


def test_list_all_shows_versions_gate_and_broken_heads(heads_dir, W):
    assert H.list_all() == []
    H.put("light", "v1", npz(W, [0, 0, 0], CLASSES, {"pass": True, "n_blind": 120, "acc": 0.9, "secret": "x"}))
    (heads_dir / "broken.json").write_text(json.dumps({"ver": "v9"}))
    out = {h["name"]: h for h in H.list_all()}
    assert out["light"]["ver"] == "v1" and out["light"]["dim"] == 768 and out["light"]["gate"] == {"pass": True, "n_blind": 120, "acc": 0.9}
    assert "error" in out["broken"]
