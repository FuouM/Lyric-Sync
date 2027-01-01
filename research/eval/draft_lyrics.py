# Lyrics drafted from a whole vocal stem with TinyASR's English pack, as the New Song wizard would: no lyrics and no times given.
# The song is cut into pieces of at most 24 s at its quietest moments; a pause between words starts a new line, a long one a new stanza.
# Scores the words of whole songs against their lyrics (word error rate over the song, extra words included) and prints one draft.
# usage: python research/eval/draft_lyrics.py <training manifest> [--show <song id>]
import json
import os
import re
import sys

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy.signal import resample_poly

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "boundary"))
from tinyasr import ROOT, SR, TinyEncoder  # noqa: E402

PACK = "en-es-it-pt"
PIECE, SEARCH = 24.0, 10.0  # longest piece; the cut is the quietest moment of its last SEARCH seconds
LINE_GAP, STANZA_GAP = 0.55, 4.0


class Drafter:
    def __init__(self):
        self.net = TinyEncoder(PACK).cuda()
        path = os.path.join(ROOT, "ckpt", PACK)
        cfg = json.load(open(os.path.join(path, "config.json"), encoding="utf-8"))["runtime_config"]
        self.tokens = json.load(open(os.path.join(path, "tokens.json"), encoding="utf-8"))
        self.w = {k: v.cuda() for k, v in load_file(os.path.join(path, "model.safetensors")).items() if k.startswith(("decoder.", "joiner."))}
        self.size = cfg["shared"] + cfg["lang_size"]  # English is the first language block

    def predict(self, hist):
        y = torch.tensor(hist, device="cuda")
        e = self.w["decoder.embedding.weight"][y.clamp(min=0)] * (y >= 0)[:, None]
        d = F.relu(F.conv1d(e.T[None], self.w["decoder.conv.weight"], groups=e.shape[1] // 4))[0, :, 0]
        return F.linear(d, self.w["joiner.decoder_proj.weight"], self.w["joiner.decoder_proj.bias"])

    @torch.no_grad()
    def piece(self, x):
        """[(token, seconds)] of one piece."""
        x = torch.from_numpy(x / (np.abs(x).max() + 1e-6) * 0.9).cuda()[None]
        enc = F.linear(self.net.stacks(x)[1][:, 0], self.w["joiner.encoder_proj.weight"], self.w["joiner.encoder_proj.bias"])
        out, bias = self.w["joiner.output_linear.weight"][: self.size], self.w["joiner.output_linear.bias"][: self.size]
        hist, dec, made = [-1, 0], self.predict([-1, 0]), []
        for t in range(len(enc)):
            for _ in range(5):
                k = int(F.linear(torch.tanh(enc[t] + dec), out, bias).argmax())
                if k == 0:
                    break
                made.append((self.tokens[k], t / 25))
                hist = [hist[1], k]
                dec = self.predict(hist)
        return made

    def words(self, x):
        """[(word, seconds)] of a song at 16 kHz."""
        hop = SR // 50
        level = np.sqrt(np.convolve(x * x, np.ones(hop * 5) / (hop * 5), "same")[::hop])
        floor = level.max() * 10 ** (-40 / 20)
        at, made = 0.0, []
        end = len(x) / SR
        while at < end:
            stop = end
            if end - at > PIECE:
                a, b = int((at + PIECE - SEARCH) * 50), int((at + PIECE) * 50)
                stop = (a + int(level[a:b].argmin())) / 50
            if level[int(at * 50): int(stop * 50)].max(initial=0) > floor:
                for token, t in self.piece(x[int(at * SR): int(stop * SR)]):
                    if token.startswith("\u2581") or not made:
                        made.append([token.lstrip("\u2581"), at + t])
                    else:
                        made[-1][0] += token
            at = stop
        return [(w, t) for w, t in made if re.search(r"\w", w)]


def lines_of(words):
    """Draft text: lines broken at pauses, blank lines at long ones."""
    out, line, last = [], [], None
    for w, t in words:
        if last is not None and t - last > LINE_GAP + 0.06 * len(line[-1] if line else "") or (line and re.search(r"[.?!]$", line[-1])):
            out.append(" ".join(line))
            line = []
            if t - last > STANZA_GAP:
                out.append("")
        line.append(w)
        last = t
    return out + [" ".join(line)]


def plain(text):
    return re.sub(r"[^a-z ]", "", text.lower().replace("-", " ").replace("\u2019", "'")).split()


def edits(a, b):
    """(words of a missed or replaced, words of b extra)"""
    n, m = len(a), len(b)
    d = np.zeros((n + 1, m + 1), int)
    d[:, 0], d[0] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    i, j, wrong, extra = n, m, 0, 0
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            wrong += a[i - 1] != b[j - 1]
            i, j = i - 1, j - 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            wrong, i = wrong + 1, i - 1
        else:
            extra, j = extra + 1, j - 1
    return wrong, extra


manifest = sys.argv[1]
show = sys.argv[sys.argv.index("--show") + 1] if "--show" in sys.argv else None
drafter, rows = Drafter(), []
for s in json.load(open(manifest, encoding="utf-8"))["songs"]:
    ws = os.path.join(os.path.dirname(manifest), s["workspace"])
    if json.load(open(os.path.join(ws, "lyricsync.json"), encoding="utf-8"))["language"] != "en":
        continue
    vocal = os.path.join(ws, json.load(open(os.path.join(ws, "lyricsync.json"), encoding="utf-8"))["vocal"])
    x, sr = sf.read(vocal, dtype="float32", always_2d=True)
    g = np.gcd(sr, SR)
    words = drafter.words(resample_poly(x.mean(1), SR // g, sr // g).astype(np.float32))
    truth = json.load(open(os.path.join(ws, "lyrics.def.json"), encoding="utf-8"))["lines"]
    want = plain(" ".join(w["w"] for l in truth for w in l["words"]))
    wrong, extra = edits(want, plain(" ".join(w for w, _ in words)))
    draft = lines_of(words)
    rows.append((s["id"], len(want), wrong, extra, len(truth), sum(l != "" for l in draft)))
    if s["id"] == show:
        print("\n".join(draft[:34]), "\n")
total = np.array([r[1:] for r in rows])
rate = sorted(100 * (r[2] + r[3]) / r[1] for r in rows)
print("%d songs, %d words: %.1f%% wrong or missed, %.1f%% extra; word error rate per song: best %.0f%%, median %.0f%%, worst %.0f%%; lines drafted / in the lyrics: %d / %d" % (
    len(rows), total[:, 0].sum(), 100 * total[:, 1].sum() / total[:, 0].sum(), 100 * total[:, 2].sum() / total[:, 0].sum(), rate[0], rate[len(rate) // 2], rate[-1], total[:, 4].sum(), total[:, 3].sum()))
if len(rows) < 8:
    for r in rows:
        print("  %s: %d words, %d wrong or missed, %d extra" % r[:4])
