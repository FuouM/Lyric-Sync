# What TinyASR's Japanese model hears in sung vocals, with csukuangfj's ready ONNX export (for testing only: that package is GPL). Greedy search on
# pieces of at most 24 s cut at the quietest moment. Prints the text and writes <out.json>: { song: { heard, words: [[token, seconds]], truth } }.
# usage: python research/eval/draft_japanese.py <training manifest> <out.json> [<songs>]
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from scipy.signal import resample_poly

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "boundary"))
from tinyasr import Fbank  # noqa: E402

SR = 16000
manifest, out = sys.argv[1:3]
count = int(sys.argv[3]) if len(sys.argv) > 3 else 99
root = snapshot_download("csukuangfj/sherpa-onnx-tiny-asr-zapformer-ja-int8")
tokens = {int(r.split()[-1]): " ".join(r.split()[:-1]) for r in open(os.path.join(root, "tokens.txt"), encoding="utf-8") if r.strip()}
opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
enc, dec, join = (ort.InferenceSession(os.path.join(root, f + ".int8.onnx"), opts, providers=["CPUExecutionProvider"]) for f in ("encoder", "decoder", "joiner"))
context = int(dec.get_modelmeta().custom_metadata_map.get("context_size", 2))
fbank = Fbank()
names = [i.name for i in enc.get_inputs()]


def pieces(x):
    hop = SR // 50
    level = np.sqrt(np.convolve(np.add.reduceat(x * x, np.arange(0, len(x), hop)) / hop, np.ones(5) / 5, "same"))
    at, floor = 0, level.max() * 0.01
    while at < len(level):
        end = len(level)
        if end - at > 24 * 50:
            end = at + 14 * 50 + int(np.argmin(level[at + 14 * 50: at + 24 * 50]))
        if level[at:end].max() > floor:
            yield at * hop, min(len(x), end * hop)
        at = end


def hear(x):
    found = []
    x = x / (np.abs(x).max() + 1e-6) * 0.9
    for a, b in pieces(x):
        feats = fbank(torch.from_numpy(x[a:b][None])).numpy()
        h, _ = enc.run(None, dict(zip(names, (feats, np.array([feats.shape[1]], dtype=np.int64)))))
        step = (b - a) / SR / h.shape[1]
        hyp = [-1] * (context - 1) + [0]
        d = dec.run(None, {dec.get_inputs()[0].name: np.array([hyp[-context:]], dtype=np.int64)})[0]
        # A token-and-duration transducer: the last outputs say how many frames to move on (0 to 4).
        t, stuck = 0, 0
        while t < h.shape[1]:
            scores = join.run(None, dict(zip([i.name for i in join.get_inputs()], (h[:, t], d))))[0][0]
            y, move = int(scores[:len(tokens)].argmax()), int(scores[len(tokens):].argmax())
            if y != 0:
                hyp.append(y)
                found.append((tokens[y], a / SR + t * step))
                d = dec.run(None, {dec.get_inputs()[0].name: np.array([hyp[-context:]], dtype=np.int64)})[0]
            stuck = stuck + 1 if move == 0 else 0
            t += max(move, 1 if y == 0 or stuck > 4 else 0)
    return found


res = {}
base = os.path.dirname(os.path.abspath(manifest))
for s in json.load(open(manifest, encoding="utf-8"))["songs"]:
    ws = os.path.join(base, s["workspace"])
    cfg = json.load(open(os.path.join(ws, "lyricsync.json"), encoding="utf-8"))
    if cfg["language"] != "ja" or len(res) >= count:
        continue
    x, sr = sf.read(os.path.join(ws, cfg["vocal"]), dtype="float32", always_2d=True)
    g = np.gcd(sr, SR)
    words = hear(resample_poly(x.mean(1), SR // g, sr // g).astype(np.float32))
    heard = "".join(w for w, _ in words).replace("\u2581", " ").strip()
    truth = " / ".join(l["text"] for l in json.load(open(os.path.join(ws, "lyrics.def.json"), encoding="utf-8"))["lines"])
    res[s["id"]] = {"heard": heard, "words": words, "truth": truth}
    print("== %s (%.0f s)\n  heard: %s\n  truth: %s" % (s["id"], len(x) / sr, heard[:420], truth[:420]), flush=True)
json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False)
