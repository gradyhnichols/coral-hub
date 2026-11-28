"""CPU-side image preparation: JPEG draft decoding, EXIF, letterbox and stretch fit, tiles, CLIP preprocessing, input quantisation."""
import io

import numpy as np
import pytest
from PIL import Image

from conftest import jpeg_bytes, stub_spec
from coral_hub import models


def test_letterbox_math_wide_image():
    a = np.full((100, 200, 3), 50, np.uint8)
    out, s = models.letterbox_rgb(a, (64, 64))
    assert out.shape == (64, 64, 3)
    assert s == pytest.approx(0.32)                      # min(64/200, 64/100)
    assert (out[:32] == 50).all()                        # content fills the top 32 rows (round(100 * 0.32))
    assert (out[32:] == 114).all()                       # grey padding below, top-left aligned
    assert out[0, 63, 0] == 50                           # the full width is used


def test_letterbox_math_tall_image_pads_right():
    out, s = models.letterbox_rgb(np.full((200, 100, 3), 7, np.uint8), (64, 64))
    assert s == pytest.approx(0.32)
    assert (out[:, :32] == 7).all() and (out[:, 32:] == 114).all()


def test_letterbox_scale_maps_model_pixels_back_to_source():
    _, s = models.letterbox_rgb(np.zeros((1080, 1920, 3), np.uint8), (512, 512))
    assert 256 / s == pytest.approx(960.0)               # model pixel 256 on a 1920 px wide frame is source pixel 960


def test_load_image_stretches_and_reports_original_size():
    arr, orig = models.load_image(jpeg_bytes((400, 200)), (64, 48))
    assert arr.shape == (48, 64, 3) and arr.dtype == np.uint8
    assert orig == (400, 200)


def test_jpeg_uses_draft_scaling(monkeypatch):
    calls = []
    from PIL import JpegImagePlugin
    real = JpegImagePlugin.JpegImageFile.draft

    def spy(self, mode, size):
        calls.append((mode, size))
        return real(self, mode, size)
    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "draft", spy)
    arr, orig = models.load_image(jpeg_bytes((4000, 3000)), (320, 320))
    assert calls == [("RGB", (320, 320))]
    assert arr.shape == (320, 320, 3) and orig == (4000, 3000)


def test_png_is_not_drafted():
    buf = io.BytesIO()
    Image.new("RGB", (50, 40), (1, 2, 3)).save(buf, "PNG")
    arr, orig = models.load_image(buf.getvalue(), (16, 16))
    assert orig == (50, 40) and tuple(arr[0, 0]) == (1, 2, 3)


def test_exif_rotation_swaps_reported_size():
    arr, orig = models.load_image(jpeg_bytes((400, 200), exif_orientation=6), (64, 64))
    assert orig == (200, 400)                            # rotated portrait: width and height swap
    assert arr.shape == (64, 64, 3)


def test_raw_rgb_input_skips_decoding():
    px = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    arr, orig = models.load_image(("rgb", [2, 3], px.tobytes()), (3, 2))
    assert orig == (3, 2) and (arr == px).all()          # already the model size: passed through untouched
    arr2, orig2 = models.load_image(("rgb", [2, 3], px.tobytes()), (6, 4))
    assert orig2 == (3, 2) and arr2.shape == (4, 6, 3)


def test_load_letterbox_returns_canvas_and_scale():
    c, orig, s = models.load_letterbox(jpeg_bytes((200, 100)), (64, 64))
    assert c.shape == (64, 64, 3) and orig == (200, 100) and s == pytest.approx(0.32)
    assert tuple(c[10, 10]) != (114, 114, 114) and tuple(c[50, 10]) == (114, 114, 114)


def test_tile_regions_cover_the_frame_with_overlap():
    W, H = 1920, 1080
    t = models.tile_regions(W, H, 2, 2, 0.2)
    assert len(t) == 4
    assert min(x0 for x0, *_ in t) == 0 and min(y0 for _, y0, *_ in t) == 0
    assert max(x1 for _, _, x1, _ in t) == W and max(y1 for *_, y1 in t) == H
    (_, _, ax1, _), (b, *_) = t[0], t[1]
    assert b < ax1                                       # neighbours overlap
    assert models.tile_regions(W, H, 1, 1) == []


def test_merge_boxes_drops_overlapping_duplicates_per_label():
    objs = [{"label": "car", "score": 0.9, "box": [0, 0, 100, 100]},
            {"label": "car", "score": 0.6, "box": [5, 5, 100, 100]},      # duplicate from an overlapping tile
            {"label": "person", "score": 0.5, "box": [0, 0, 100, 100]},   # other label: kept
            {"label": "car", "score": 0.4, "box": [300, 300, 400, 400]}]  # far away: kept
    keep = models.merge_boxes(objs)
    assert [(o["label"], o["score"]) for o in keep] == [("car", 0.9), ("person", 0.5), ("car", 0.4)]


def test_clip_preprocessing_shortest_side_then_centre_crop():
    # left half red, right half blue, 300x200: shortest side 200 -> 224 (scale 1.12), crop the centre 224 of 336
    im = Image.new("RGB", (300, 200), (255, 0, 0))
    im.paste((0, 0, 255), (150, 0, 300, 200))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    arr, orig = models.load_clip(buf.getvalue(), 224)
    assert arr.shape == (224, 224, 3) and orig == (300, 200)
    assert arr[100, 5, 0] > 200 and arr[100, 218, 2] > 200   # red on the left edge, blue on the right edge


def test_to_input_clip_normalises_then_quantises():
    spec = stub_spec("embed", 2, 2, [])
    spec.prep = "clip"
    spec.inp = {"index": 0, "dtype": np.int8, "shape": [1, 2, 2, 3], "quantization": (0.05, 0)}
    x = models.to_input(spec, np.full((2, 2, 3), 255, np.uint8))
    assert x.shape == (1, 2, 2, 3) and x.dtype == np.int8
    want = np.round(((1.0 - models.CLIP_MEAN) / models.CLIP_STD) / 0.05).astype(np.int8)
    assert (x[0, 0, 0] == want).all()


def test_to_input_plain_uint8_and_int8():
    spec = stub_spec("detect", 2, 2, [])                     # uint8 input: passed through
    a = np.full((2, 2, 3), 200, np.uint8)
    assert (models.to_input(spec, a) == a[None]).all()
    spec.inp = {"index": 0, "dtype": np.int8, "shape": [1, 2, 2, 3], "quantization": (1.0, 0)}
    assert models.to_input(spec, a)[0, 0, 0, 0] == 72        # 200 - 128, shifted into int8


def test_to_input_renormalises_classifiers_with_odd_quantisation():
    spec = stub_spec("classify", 2, 2, [])
    spec.inp = {"index": 0, "dtype": np.uint8, "shape": [1, 2, 2, 3], "quantization": (0.0078125 * 2, 128)}
    x = models.to_input(spec, np.full((2, 2, 3), 128, np.uint8))
    assert x[0, 0, 0, 0] == 128                              # (128-128)/(128*scale) + zero


def test_read_labels_accepts_both_formats(tmp_path):
    p = tmp_path / "l.txt"
    p.write_text("0 background\n1 aeroplane\n\n", encoding="utf-8")
    assert models.read_labels(str(p)) == {0: "background", 1: "aeroplane"}
    p.write_text("tench\ngoldfish\n", encoding="utf-8")
    assert models.read_labels(str(p)) == {0: "tench", 1: "goldfish"}
    assert models.read_labels(str(tmp_path / "missing.txt")) == {}
