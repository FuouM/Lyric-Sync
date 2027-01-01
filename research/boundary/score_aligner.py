# Scores aligner files as lyricsync runs them (hubert-base/encoder.onnx + <flavor>/heads.onnx) on GTSinger validation recordings, against the annotated
# phones: the right phone on sung frames, the vowels alone, and phone starts found within 20 ms (F1 of the edge peaks over 0.35).
# usage: python research/boundary/score_aligner.py <GTSinger root> <data set dir> <files per language> <models dir>...
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_aligner import SAME  # noqa: E402
from train_boundary import is_val  # noqa: E402

root, data, count, *models = sys.argv[1:]
vocab = json.load(open("packages/lyricsync/models/hubert-base/vocab.json", encoding="utf-8"))["vocab"]
alias = {vocab[a]: vocab[b] for a, b in SAME.items()}
vowels = [v for k, v in vocab.items() if "/" in k and k.split("/")[1][0] in "aeiou"]
labels = json.load(open(os.path.join(data, "phones.json"), encoding="utf-8"))
index = [e for e in json.load(open(os.path.join(data, "index.json"), encoding="utf-8")) if is_val(e["song"])]
pick = np.random.default_rng(0)
chosen = [e for lang in ("en", "ja") for e in pick.permutation([e for e in index if e["lang"] == lang])[: int(count)]]
print("| models | language | right phone % | right vowel % | phone starts F1 |\n|---|---|---|---|---|")
for spec in models:
    folder, _, flavor = spec.partition("@")
    encoder, heads = (ort.InferenceSession(os.path.join(folder, f), providers=["CPUExecutionProvider"]) for f in ("hubert-base/encoder.onnx", (flavor or "hubert-base") + "/heads.onnx"))
    names = [o.name for o in encoder.get_outputs()]
    feeds = [i.name for i in heads.get_inputs()]
    for lang in ("en", "ja"):
        right, vowel, hit, made, want = np.zeros(2), np.zeros(2), 0, 0, 0
        for e in chosen:
            if e["lang"] != lang:
                continue
            x, sr = sf.read(os.path.join(root, e["id"] + ".wav"), dtype="float32", always_2d=True)
            g = np.gcd(sr, 44100)
            x = resample_poly(x.mean(1), 44100 // g, sr // g).astype(np.float32)
            made_by = dict(zip(names, encoder.run(names, {"waveform": x[None]})))
            out = dict(zip([o.name for o in heads.get_outputs()], heads.run(None, {k: made_by[k] for k in feeds})))
            logits = out["ph_frame_logits"][0].copy()
            for a, b in alias.items():  # the labels do not tell these apart: either answer counts
                logits[b] = np.maximum(logits[b], logits[a])
                logits[a] = -1e9
            T = logits.shape[1]
            at = np.array([(a, b) for a, b, _ in labels[e["id"]]])
            phone = np.array([vocab[p] for _, _, p in labels[e["id"]]])
            k = np.clip(np.searchsorted(at[:, 0], (np.arange(T) + 0.5) / 100, side="right") - 1, 0, None)
            truth = phone[k]
            got = logits.argmax(0)
            sung = truth != 0
            on = sung & np.isin(truth, vowels)
            right += [(got == truth)[sung].sum(), sung.sum()]
            vowel += [(got == truth)[on].sum(), on.sum()]
            p = 1 / (1 + np.exp(-out["ph_edge_logits"][0]))
            peaks = np.flatnonzero((p[1:-1] >= 0.35) & (p[1:-1] >= p[:-2]) & (p[1:-1] > p[2:])) + 1
            starts = at[1:, 0][phone[1:] != phone[:-1]] * 100
            if len(peaks) and len(starts):
                d = np.abs(peaks[:, None] - starts[None])
                hit += (d.min(0) <= 2).sum() + (d.min(1) <= 2).sum()
            made, want = made + len(peaks), want + len(starts)
        print("| %s | %s | %.1f | %.1f | %.1f |" % (spec, lang, 100 * right[0] / right[1], 100 * vowel[0] / vowel[1], 100 * hit / (made + want)), flush=True)
