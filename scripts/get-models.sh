#!/bin/bash
# get-models.sh: download Edge TPU models, label files and (optionally) test images from their ORIGINAL sources and
# verify every file against a pinned sha256. No model weights live in this repository.
#
#   scripts/get-models.sh [--dir DIR] [--google] [--yolo] [--reluclip] [--reluclip-small] [--testimg] [--all]
#
#   --dir DIR    where models go (default $CORAL_MODELS or /opt/coral/models); test images go to $CORAL_TESTIMG
#                (default /opt/coral/testimg)
#   --google     the Google Coral models and labels                          Apache-2.0
#   --yolo       two YOLOv9-s Edge TPU builds + 17-class COCO labels          weights GPL-3.0 (see below)
#   --reluclip   ReLU-CLIP image tower + two zero-shot text sets             MIT
#   --reluclip-small  the int8 graphs of ReLU-CLIP's two small students (EfficientNet-Lite0, MobileNetV2), then COMPILES
#                them with edgetpu_compiler if it is on PATH (no prebuilt Edge TPU files exist for these; see docs/COMPILING.md). MIT
#   --testimg    the small test pictures used by tests/smoke.py               Apache-2.0 (google-coral/test_data)
#   --all        everything above except --reluclip-small (needs the compiler). With no option at all: --google --yolo --reluclip.
#
# LICENSES (you are responsible for complying with them; this list is a pointer, not legal advice)
#   Google Coral models, labels, test images: https://github.com/google-coral/test_data  (Apache-2.0)
#   ReLU-CLIP, Guo & Kloda 2026: https://huggingface.co/jiaheguo521/relu-clip  (MIT)
#   YOLOv9 Edge TPU builds: https://github.com/dbro/frigate-detector-edgetpu-yolo9  The weights derive from YOLOv9 and are
#     GPL-3.0. They are only downloaded to YOUR machine here and are not part of coral-hub, but if you distribute them,
#     or a product that bundles them, the GPL's terms apply to that distribution. Read the project's license notes first.
#     Only the v1.0 (320) and v1.5 (512) releases have been tested with coral-hub's YOLO decoder; the v2.x layout is untested.
set -euo pipefail

DIR=${CORAL_MODELS:-/opt/coral/models}
IMGDIR=${CORAL_TESTIMG:-/opt/coral/testimg}
HERE=$(cd "$(dirname "$0")/.." && pwd)
G=0; Y=0; R=0; T=0; RS=0
while [ $# -gt 0 ]; do
  case $1 in
    --dir) DIR=$2; shift;;
    --google) G=1;; --yolo) Y=1;; --reluclip) R=1;; --reluclip-small) RS=1;; --testimg) T=1;;
    --all) G=1; Y=1; R=1; T=1;;
    -h|--help) sed -n '2,22p' "$0"; exit 0;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac; shift
done
[ $((G+Y+R+T+RS)) = 0 ] && { G=1; Y=1; R=1; }
mkdir -p "$DIR" "$DIR/text"

# fetch SHA256 URL DEST-PATH : skip if the file is already there with the right hash; else download, verify, move into place.
fetch() {
  local sha=$1 url=$2 dest=$3
  if [ -s "$dest" ] && [ "$(sha256sum "$dest" | cut -d' ' -f1)" = "$sha" ]; then echo "ok (have)  $(basename "$dest")"; return; fi
  local tmp; tmp=$(mktemp)
  curl -fsSL --retry 3 -o "$tmp" "$url"
  local got; got=$(sha256sum "$tmp" | cut -d' ' -f1)
  if [ "$got" != "$sha" ]; then rm -f "$tmp"; echo "SHA256 MISMATCH for $url: expected $sha, got $got" >&2; exit 1; fi
  chmod 644 "$tmp"; mv "$tmp" "$dest"; echo "ok (fetched) $(basename "$dest")"
}

if [ $G = 1 ]; then
  B=https://raw.githubusercontent.com/google-coral/test_data/master
  while read -r sha f; do fetch "$sha" "$B/$f" "$DIR/$f"; done <<'EOF'
b69e508ef2a670e06b80bd3e5559a827d5cd8d557c95d5e332cbf1d31d434a2e ssdlite_mobiledet_coco_qat_postprocess_edgetpu.tflite
b94e2d58222c32f31062c7604e10488e2aba9259ab77462039476a3ba4597fef ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite
4b17288c7988973274c63e10c914748363e7795ba715c6d8d7db1a2b909744a5 efficientdet_lite0_320_ptq_edgetpu.tflite
635dd33cf5be42c74996fd582b5dbb73ca5f448e607d8203d66bde1685fdd493 efficientdet_lite1_384_ptq_edgetpu.tflite
420a28a60cf7f9dfd24774aad361ece142a8acc326063c77abf3fdff07cf60cf efficientdet_lite2_448_ptq_edgetpu.tflite
4f98f09872404d9e28744d3ff694d8427a968ddb467a9aec0ac861bd9f3dba14 efficientdet_lite3_512_ptq_edgetpu.tflite
4d899a809ac1d7032880392ef09ee1a891205ecaae2cde288fd3fe7f7dda966e deeplabv3_mnv2_pascal_quant_edgetpu.tflite
25c88b77586f65c5c80d868c0555fb194f2b38c0b55aa491f4a93b7d7da58e78 movenet_single_pose_lightning_ptq_edgetpu.tflite
3991bfff9039e260a35a86c16130dd866d7b811785dcc1a6050902afd7737fb1 movenet_single_pose_thunder_ptq_edgetpu.tflite
5b468dfe63ce4d79056bb19b953529e25df0a8d841b204c626576a1b8bd36afe mobilenet_v2_1.0_224_inat_bird_quant_edgetpu.tflite
39859e51851c6c1b808cf579faade95ee295be22613e7ae109fdfd19b0263274 mobilenet_v2_1.0_224_inat_plant_quant_edgetpu.tflite
fc7431f442c6ce3866374b6c7c78375c48f8c460bae72c20433ef22563c487e2 mobilenet_v2_1.0_224_inat_insect_quant_edgetpu.tflite
04cd0ff13b78315a5e261482b2b5c1aafba2402a3024e0fd40cb27d1d9ca7be4 mobilenet_v1_1.0_224_l2norm_quant_edgetpu.tflite
4315ee115507aab28c78809c0f384e5296527dd6a5dd53a1751b3eb9c91db6aa mobilenet_v2_1.0_224_quant_edgetpu.tflite
64e1abc43406dc87cd4e35ced5cea15a04b46e6fec51a48d513722c32b636928 efficientnet-edgetpu-S_quant_edgetpu.tflite
8495afb79e4d1540d3eb573a03c37d57bdbfa8b496037e4e4ca0c63c985c3b1d efficientnet-edgetpu-M_quant_edgetpu.tflite
77105963eb9cfa0e485b2e0ec11b36dd1b9f7422091afb88237af6e77bbee885 efficientnet-edgetpu-L_quant_edgetpu.tflite
37c817a9a919050e6b012e32a94386d756ee9105cfcccdac4bbba18047a7f6d6 inception_v4_299_quant_edgetpu.tflite
aaadbd662cb167f8fda1aa2d04f35e27890e15f52069ba2f0ce0606e546fc7d2 ssd_mobilenet_v2_face_quant_postprocess_edgetpu.tflite
56d453080ba30adf9cd593f2eb08d0551fe5ce8de16d05a99da97c4a1715f179 efficientnet-edgetpu-S_quant_embedding_extractor_edgetpu.tflite
33a249155302975d7e28f72a5250903cdf7f7afb7bd1ceec3d2cd8ca9ce6a609 mobilenet_v1_1.0_224_quant_embedding_extractor_edgetpu.tflite
c113678c5fd5810c91ce8443f05c1ab99ceed8997add37f64c4bd354c2fb4f26 tf2_mobilenet_v3_edgetpu_1.0_224_ptq_edgetpu.tflite
dc183f003fc753c4c43fae6fdf7f387559449573f13fa32e517fb7453fd380f1 coco_labels.txt
b8aaeb5630c62626a7d124a05c0e14230a7ffdd2136a31d0190a4fb71c1d82f1 imagenet_labels.txt
a16108dfe3f8daff015b87a97ab6a17e717b9b1bccd719f6d8f747746d7b9277 inat_bird_labels.txt
53b78d1ac5808be1648520472db5d17a75a809e3bc51121887a68d9779fac257 inat_plant_labels.txt
e5e03664a8a70eafc3308268eb8cd6aa28652912735bfdd45e436ae9617155bc inat_insect_labels.txt
98d57c25a2bed283c090bc2508078faff041262880bec9b6b744e6372d4a5f09 face_labels.txt
EOF
  fetch 7337a2b06728385fb3e1106416c67bfddf69628598b1f2f0db6a63cd63fb6b1e "$B/pascal_voc_segmentation_labels.txt" "$DIR/pascal_labels.txt"
fi

if [ $Y = 1 ]; then
  RL=https://github.com/dbro/frigate-detector-edgetpu-yolo9/releases/download
  fetch 49a38e77439b475d0d259a6d9fe7ea32fcaa58de3748499dd120aceebad9c591 "$RL/v1.0/yolov9-s-relu6-best_320_int8_edgetpu.tflite" "$DIR/yolov9_s_relu6_320_edgetpu.tflite"
  fetch f634f60259101556825fd69662f96282e74364b507f83e6382cc34d5d0e6170e "$RL/v1.5/yolov9-s-relu6-tpumax_512_int8_edgetpu.tflite" "$DIR/yolov9_s_relu6_512_edgetpu.tflite"
  fetch 94758f79386e9122776f8fdca3583184d0ad7c94c7c87f661ae513fec45dd8d6 https://raw.githubusercontent.com/dbro/frigate-detector-edgetpu-yolo9/main/labels-coco17.txt "$DIR/labels-coco17.txt"
fi

if [ $R = 1 ]; then
  H=https://huggingface.co/jiaheguo521/relu-clip/resolve/412856b95fab645523b2fa5176b7ffcadd865f78
  fetch 2ac00df6ef6a53a531eed8a6853a29279234847907ac72bff79ac6ee568d31a7 "$H/efflite4-vitl14/student_int8_edgetpu.tflite" "$DIR/reluclip_efflite4_vitl14_edgetpu.tflite"
  W=$(mktemp -d)
  fetch 36b1f12e295db3a2993c387291da96e3a8c82698dcb50f88df5d7ab191eed65d "$H/text/imagenet1k_text_emb_vitl14.npz" "$W/imagenet1k_text_emb_vitl14.npz"
  fetch 721a80c24600128fdde2fa1ec476bcd64405ce34793e98118e2e71317dfe2f4b "$H/text/demo_prompt_emb_vitl14.npz" "$W/demo_prompt_emb_vitl14.npz"
  # The authors' text sets store labels as pickled object arrays; coral-hub loads textsets with allow_pickle=False, so
  # re-save them as plain arrays. (The pickle is only opened after the sha256 check above.)
  "${CORAL_PYTHON:-python3}" "$HERE/scripts/make_textset.py" "$W/imagenet1k_text_emb_vitl14.npz" "$DIR/text/imagenet1k_vitl14.npz"
  "${CORAL_PYTHON:-python3}" "$HERE/scripts/make_textset.py" "$W/demo_prompt_emb_vitl14.npz" "$DIR/text/demo_vitl14.npz"
  rm -rf "$W"
fi

if [ $RS = 1 ]; then
  H=https://huggingface.co/jiaheguo521/relu-clip/resolve/412856b95fab645523b2fa5176b7ffcadd865f78
  W=$(mktemp -d)
  fetch e59b3069f52c9e803404cee6ba028630adf2473250051306a710e1cbd067e57d "$H/sweep-int8/vitl14__efflite0_int8.tflite" "$W/vitl14__efflite0_int8.tflite"
  fetch 7f1836ffe330dba0af1f6c4d55050644cd3c099ce38f3dd3110532d8c3932b92 "$H/sweep-int8/vitl14__mbv2_int8.tflite" "$W/vitl14__mbv2_int8.tflite"
  if command -v edgetpu_compiler >/dev/null 2>&1; then
    edgetpu_compiler --version | head -1
    for pair in efflite0:reluclip_efflite0_vitl14 mbv2:reluclip_mbv2_vitl14; do
      s=${pair%%:*}; out=${pair##*:}
      ( cd "$W" && edgetpu_compiler -s -o "$W/out" "vitl14__${s}_int8.tflite" ) | grep -E 'operations|Edge TPU' || true
      [ -s "$W/out/vitl14__${s}_int8_edgetpu.tflite" ] || { echo "compile of $s failed" >&2; exit 1; }
      install -m 644 "$W/out/vitl14__${s}_int8_edgetpu.tflite" "$DIR/${out}_edgetpu.tflite"
      echo "compiled ${out}_edgetpu.tflite sha256 $(sha256sum "$DIR/${out}_edgetpu.tflite" | cut -d' ' -f1)"
    done
  else
    mkdir -p "$DIR/int8-graphs"; cp "$W"/vitl14__*_int8.tflite "$DIR/int8-graphs/"
    echo "edgetpu_compiler not found: the verified int8 graphs are in $DIR/int8-graphs/. Install the compiler (docs/COMPILING.md) and rerun with --reluclip-small." >&2
  fi
  # these two embedders share the CLIP text sets of the efflite4 student: make sure they exist
  [ -e "$DIR/text/imagenet1k_vitl14.npz" ] || echo "note: run --reluclip once to install the zero-shot text sets"
  rm -rf "$W"
fi

if [ $T = 1 ]; then
  mkdir -p "$IMGDIR"
  B=https://raw.githubusercontent.com/google-coral/test_data/master
  while read -r sha f; do fetch "$sha" "$B/$f" "$IMGDIR/$f"; done <<'EOF'
c43444bf3b1b1e3080551ca194bd231da4b67f20fc91454502915a6b806b614f grace_hopper.bmp
a8fba9e7e29439fa414c13129aad661f2289ff891231920a7c33641b076f1833 parrot.jpg
3d71034f8a910bc71c744d3191b652c6c09e9e9c703e4dcd97f1c5ef7adbfe82 pets.jpg
87410f52f79cc256c3949b48a3548632c07c8e9943468ef8caa6250f6643be8e kite_and_cold.jpg
270e2bb9a1dce26a042baea93dbc4118d2f9b243c822ae5687ced52715048c56 face.jpg
3fd22d6ed352b8e721d9982e38ed655f8429e168bb53ad205c6f3cdfa848e994 bird.bmp
34f235786382686111728287fd26d4c24dd8c25de8233469d6eeb301888ce0a9 cat.bmp
EOF
fi

# The manifest: task overrides, labels and notes per model. Do not overwrite one you edited.
[ -e "$DIR/models.json" ] || { install -m 644 "$HERE/models.json" "$DIR/models.json"; echo "installed models.json"; }
echo "done: $(ls "$DIR"/*_edgetpu.tflite 2>/dev/null | wc -l) models in $DIR"
