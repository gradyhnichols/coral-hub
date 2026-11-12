# Compiling models for the Edge TPU

coral-hub only runs models that are already compiled for the Edge TPU (`*_edgetpu.tflite`). Almost everything in
`scripts/get-models.sh` is a prebuilt download. Two models are **not**: ReLU-CLIP's small students

| model name in coral-hub | what it is | authors' figures (their `matrix.csv` and `latency_measured.csv` in the Hugging Face repo) | source graph |
|---|---|---|---|
| `reluclip_efflite0_vitl14` | EfficientNet-Lite0 student of CLIP ViT-L/14, 5.02 MiB | 61.5% ImageNet zero-shot top-1 (int8), 5.4 ms on a USB Coral | `sweep-int8/vitl14__efflite0_int8.tflite` |
| `reluclip_mbv2_vitl14` | MobileNetV2 student of CLIP ViT-L/14, 3.57 MiB | 58.5% (int8), 4.25 ms | `sweep-int8/vitl14__mbv2_int8.tflite` |

The ReLU-CLIP repository ([jiaheguo521/relu-clip](https://huggingface.co/jiaheguo521/relu-clip), MIT, Guo & Kloda 2026) ships
these as plain int8 TFLite graphs only; coral-hub's maintainer compiled them with `edgetpu_compiler` 16.0 (60 of 60 operations
mapped to the Edge TPU for efflite0, 69 of 69 for mbv2) and measured them (see the README). They are zero-shot
embedders in the same CLIP ViT-L/14 space as the efflite4 student, so the same text sets work.

## 1. Get the compiler

`edgetpu_compiler` is a closed-source binary for **Linux x86-64** (it also runs under WSL2 or in an x86-64 container).
Google's apt repository that used to serve it (`packages.cloud.google.com`, package `edgetpu-compiler`) is gone (its
pool files now return 404), and Google's own GitHub copy of the binary
([google-coral/edgetpu](https://github.com/google-coral/edgetpu) `compiler/x86_64`, last changed in July 2020) is version 14.1.
Version **16.0** is still available from:

- the Internet Archive's capture (2026-02-11) of Google's pool file
  `https://packages.cloud.google.com/apt/pool/coral-edgetpu-stable/edgetpu-compiler_16.0_amd64_3ccd3b6ea6298eaaae6aa045764b3184.deb`
  (7,913,104 bytes; MD5 `3ccd3b6ea6298eaaae6aa045764b3184`, the hash in the file name; sha256
  `17ff2e45c76006125b52402a078c9d4db1190316b756cde38eabfe49aa20229c`). Check both hashes before installing it, and
- [github.com/mbrooksx/edgetpu-compilers](https://github.com/mbrooksx/edgetpu-compilers) (folder `16.0`, commit `f8ed2404`),
  which holds the files extracted from that package; coral-hub's maintainer compared them with the contents of the `.deb`
  above and found them byte-identical.

Use 16.0: the models above were compiled and tested with it, and the README numbers assume it. Check with
`edgetpu_compiler --version`. From the GitHub copy, keep the `16.0/` folder together (the `edgetpu_compiler` script runs
the binary and libraries in `edgetpu_compiler_bin/` next to it) and add that folder to `PATH`; a symlink to the script
alone does not work. The compiler is Google's proprietary software; you are responsible for its terms.

## 2. Download the int8 graphs and compile

The script does both steps, with sha256 checks on the graphs:

```bash
# --reluclip installs the zero-shot text sets; put the compiler's folder (here /opt/edgetpu-compiler/16.0) on PATH
sudo env PATH="/opt/coral/venv/bin:/opt/edgetpu-compiler/16.0:$PATH" bash scripts/get-models.sh --reluclip --reluclip-small
```

Without `edgetpu_compiler` on `PATH` it stops after downloading the verified graphs into `<models>/int8-graphs/`.
By hand it is:

```bash
edgetpu_compiler -s -o out vitl14__efflite0_int8.tflite
cp out/vitl14__efflite0_int8_edgetpu.tflite /opt/coral/models/reluclip_efflite0_vitl14_edgetpu.tflite
edgetpu_compiler -s -o out vitl14__mbv2_int8.tflite
cp out/vitl14__mbv2_int8_edgetpu.tflite /opt/coral/models/reluclip_mbv2_vitl14_edgetpu.tflite
```

`-s` prints the summary: the line "Number of operations that will run on Edge TPU" should equal the total (60 and 69). Any
operation that does not map runs on the CPU and slows the model; if you see a gap you have a different compiler version or a
different graph. The compiled files are not hash-pinned (the output depends on the compiler build); the script prints their
sha256 so you can record it.

## 3. Use them

The entries are already in the repo's `models.json` (task `embed`, `prep` `clip`). Restart the hub, then
`coral models | grep reluclip` and:

```bash
curl -s --unix-socket /run/coral/hub.sock -X POST http://coral/v1/infer -F model=reluclip_efflite0_vitl14 \
     -F textset=imagenet1k_vitl14 -F top_k=3 -F image=@cat.jpg
```

Models that fit the 8 MB on-chip cache (both of these do) run at the speed of the chip; see the README's limits section.

## Compiling your own models

Quantise to full-integer int8 TFLite first (post-training quantisation with a representative dataset, or QAT); the Edge TPU
does not run float graphs. Then `edgetpu_compiler -s model.tflite` and drop the `*_edgetpu.tflite` into the models
directory (the file name decides the model name: a trailing `_quant`, `_ptq`, `_qat`, `_postprocess` and `_edgetpu.tflite` are
stripped). Add a `models.json` entry for the task if the file name does not make it obvious (`classify`, `detect`,
`detect_yolo`, `pose`, `segment`, `embed`). See Google's compiler documentation at coral.ai/docs/edgetpu/compiler for operator support.
