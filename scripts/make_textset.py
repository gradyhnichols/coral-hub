"""Convert a ReLU-CLIP text-embedding .npz (labels stored as a pickled object array) into the pickle-free format that
coral-hub loads: 'embs' (float32, L2-normalised rows) and 'labels' (a plain unicode array).

    python3 make_textset.py SRC.npz DST.npz

Only run this on a file whose sha256 you have checked (scripts/get-models.sh does): reading the source needs
allow_pickle=True, and unpickling an untrusted file can run code."""
import sys

import numpy as np

src, dst = sys.argv[1], sys.argv[2]
z = np.load(src, allow_pickle=True)
key = "embs" if "embs" in z.files else "text_emb"
t = z[key].astype(np.float32)
t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
labels = np.array([str(x) for x in z["labels"]])
np.savez(dst, embs=t, labels=labels)
chk = np.load(dst, allow_pickle=False)
print(dst, chk["embs"].shape, list(chk["labels"][:3]))
