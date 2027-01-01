# TinyASR (huggingface.co/TelegramMessenger/TinyASR, Apache-2.0) on sung vocals, next to the encoder lyricsync ships (chinese-hubert-base):
#   asr    greedy transcription of every labelled stretch of the MUSDB18 test vocals: word error rate against the lyrics
#   probe  the same small network on top of each frozen encoder, 5 folds over songs: word starts (F1) and the vowel sung in a word's first
#          syllable (<musdb root>/vowels.json: {song: [[start, end, vowel]]}; the aligner's own phone posteriors are too flat on singing to label with)
# <code> holds train/zipformer_v9a/*.py of the repository, <ckpt> is checkpoints/float32/en-es-it-pt with model.safetensors and tokens.json.
# k2 and icefall are not needed: the three functions the inference code takes from them are defined here.
# usage: python research/boundary/probe_tinyasr.py asr|probe <musdb root> <code> <ckpt>
import contextlib
import glob
import json
import os
import re
import sys
import time
import types

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from safetensors.torch import load_file
from scipy.signal import resample_poly

mode, root, code, ckpt = sys.argv[1:5]
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), code]
k2 = types.ModuleType("k2")
k2.swoosh_l_forward = k2.swoosh_l = lambda x: F.softplus(x - 4.0) - 0.08 * x - 0.035
k2.swoosh_r_forward = k2.swoosh_r = lambda x: F.softplus(x - 1.0) - 0.08 * x - 0.313261687
utils = types.ModuleType("icefall.utils")
utils.torch_autocast = lambda *a, **k: contextlib.nullcontext()
sys.modules.update({"k2": k2, "icefall": types.ModuleType("icefall"), "icefall.utils": utils})
from subsampling import Conv2dSubsampling  # noqa: E402
from zipformer import Zipformer2  # noqa: E402

DEV = torch.device("cuda")
SR = 16000


class TinyASR(nn.Module):
    def __init__(self, path):
        super().__init__()
        cfg = json.load(open(os.path.join(path, "config.json"), encoding="utf-8"))["runtime_config"]
        n = cfg["n_stacks"]
        per = {k: tuple(cfg["%s.%d" % (k, i)] for i in range(n)) for k in (
            "num_encoder_layers", "downsampling_factor", "feedforward_dim", "num_heads", "encoder_dim", "query_head_dim", "value_head_dim", "pos_head_dim", "cnn_module_kernel")}
        self.encoder_embed = Conv2dSubsampling(80, per["encoder_dim"][0])
        self.encoder = Zipformer2(**per, encoder_unmasked_dim=per["encoder_dim"], pos_dim=cfg["pos_dim"], causal=True, chunk_size=(-1,), left_context_frames=(-1,))
        state = load_file(os.path.join(path, "model.safetensors"))
        own = {k: v for k, v in state.items() if k.startswith(("encoder.", "encoder_embed."))}
        missing, extra = self.load_state_dict(own, strict=False)
        assert not missing and not extra, (missing[:5], extra[:5])
        self.rest = {k: v.to(DEV) for k, v in state.items() if k not in own}
        self.shared, self.lang_size = cfg["shared"], cfg["lang_size"]
        self.dims = per["encoder_dim"]
        self.size = sum(v.numel() for v in own.values())
        self.taps = []
        for stack in self.encoder.encoders:
            stack.register_forward_hook(lambda m, i, o: self.taps.append(o))
        self.eval().requires_grad_(False).to(DEV)

    def forward(self, wav):
        """(S,) -> the output of every stack at 50 fps [(T, dim)], the 25 fps output (T / 2, 512)."""
        mel = torchaudio.compliance.kaldi.fbank(wav[None], num_mel_bins=80, high_freq=-400.0, dither=0.0, snip_edges=False, energy_floor=0.0, sample_frequency=SR)
        # The front end shortens the input by 7 frames; 3 repeated ones before and 4 after keep frame k of 50 fps near k / 50 s.
        mel = torch.cat([mel[:1].expand(3, -1), mel, mel[-1:].expand(4, -1)])[None]
        x, lens = self.encoder_embed(mel, torch.tensor([mel.shape[1]], device=DEV))
        x = x + self.rest["lang_embed.weight"][0]
        self.taps.clear()
        out, _ = self.encoder(x.transpose(0, 1), lens, None)
        return [t[:, 0] for t in self.taps], out[:, 0]

    def greedy(self, out, tokens):
        r = self.rest
        enc = F.linear(out, r["joiner.encoder_proj.weight"], r["joiner.encoder_proj.bias"])
        ids, lo, hi = [], self.shared, self.shared + self.lang_size  # English is the first language block
        hist, dec = [-1, 0], None
        allowed = torch.full((r["joiner.output_linear.bias"].numel(),), -1e9, device=DEV)
        allowed[:hi] = 0
        for t in range(len(enc)):
            for _ in range(5):
                if dec is None:
                    y = torch.tensor(hist, device=DEV)
                    e = r["decoder.embedding.weight"][y.clamp(min=0)] * (y >= 0)[:, None]
                    d = F.relu(F.conv1d(e.T[None], r["decoder.conv.weight"], groups=e.shape[1] // 4))[0, :, 0]
                    dec = F.linear(d, r["joiner.decoder_proj.weight"], r["joiner.decoder_proj.bias"])
                k = int((F.linear(torch.tanh(enc[t] + dec), r["joiner.output_linear.weight"], r["joiner.output_linear.bias"]) + allowed).argmax())
                if k == 0:
                    break
                ids.append(k)
                hist, dec = [hist[1], k], None
        return "".join(tokens[i] for i in ids).replace("\u2581", " ")


def load_audio(song):
    x, sr = sf.read(os.path.join(root, "songs", song, "vocal.wav"), dtype="float32", always_2d=True)
    g = np.gcd(sr, SR)
    return torch.from_numpy(resample_poly(x.mean(1), SR // g, sr // g).astype(np.float32)).to(DEV)


def words_of(text):
    return re.sub(r"[^a-z' ]", " ", text.lower().replace("\u2019", "'")).replace("'", "").split()


def edit_distance(a, b):
    d = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return int(d[-1])


songs = json.load(open(os.path.join(root, "songs.json"), encoding="utf-8"))
tiny = TinyASR(ckpt)
print("TinyASR encoder: %.1f M weights, stacks %s" % (tiny.size / 1e6, tiny.dims))
offset = json.load(open(os.path.join(root, "phone_offsets.json")))["*"]


@torch.no_grad()
def asr():
    raw = json.load(open(os.path.join(ckpt, "tokens.json"), encoding="utf-8"))
    raw = raw.get("tokens", raw) if isinstance(raw, dict) else raw
    tokens = raw if isinstance(raw, list) else [t for t, _ in sorted(raw.items(), key=lambda kv: kv[1])]
    rows, spent, heard = [], 0.0, 0.0
    for song in songs:
        x = load_audio(song)
        lines = json.load(open(os.path.join(root, "songs", song, "ws", "lyrics.def.json"), encoding="utf-8"))["lines"]
        truth = sorted(json.load(open(os.path.join(root, "songs", song, "truth.json"))), key=lambda w: w[2])
        # Labelled words in stretches of up to 20 s, cut at the widest gap once a stretch is over 8 s.
        stretch, all_ = [], []
        for w in truth:
            if stretch and (w[2] - stretch[-1][2] > 3 or w[2] - stretch[0][2] > 20 or (w[2] - stretch[0][2] > 8 and w[2] - stretch[-1][2] > 0.8)):
                all_.append(stretch)
                stretch = []
            stretch.append(w)
        all_.append(stretch)
        wrong = total = 0
        for s in all_:
            a, b = s[0][2] + offset - 0.5, s[-1][2] + offset + 1.2
            clip = x[max(0, int(a * SR)): int(b * SR)]
            t0 = time.time()
            got = tiny.greedy(tiny(clip)[1], tokens)
            spent += time.time() - t0
            heard += len(clip) / SR
            want = words_of(" ".join(lines[l]["words"][w]["w"] for l, w, _ in s))
            wrong += edit_distance(want, words_of(got))
            total += len(want)
            if len(rows) < 4 and s is all_[min(1, len(all_) - 1)]:
                print("  lyrics:", " ".join(want)[:150], "\n  heard: ", got.strip()[:150])
        rows.append((song, wrong, total))
    wer = sorted(100 * w / t for _, w, t in rows)
    print("word error rate %.1f%% over %d words; per song: best %.0f%%, median %.0f%%, worst %.0f%%; %d of %d songs under 30%%; %.0f s of audio in %.0f s" % (
        100 * sum(r[1] for r in rows) / sum(r[2] for r in rows), sum(r[2] for r in rows), wer[0], wer[len(wer) // 2], wer[-1], sum(w < 30 for w in wer), len(wer), heard, spent))


class Probe(nn.Module):
    def __init__(self, dims, phones, d=256):
        super().__init__()
        self.inp = nn.ModuleList([nn.Linear(k, d) for k in dims])
        self.net = nn.ModuleList([nn.Conv1d(d, d, 5, padding=2) for _ in range(2)])
        self.start, self.phone = nn.Linear(d, 1), nn.Linear(d, phones)

    def forward(self, xs):
        x = sum(f(F.layer_norm(s.float(), s.shape[-1:])) for f, s in zip(self.inp, xs)).transpose(1, 2)
        for c in self.net:
            x = x + F.gelu(c(F.dropout(x, 0.1, self.training)))
        x = x.transpose(1, 2)
        return self.start(x)[..., 0], self.phone(x)


def f1(scores, truths, tol):
    best = 0.0
    for th in np.linspace(0.05, 0.7, 27):
        hit = made = want = 0
        for p, t in zip(scores, truths):
            at = np.flatnonzero((p > th) & (p >= np.r_[0, p[:-1]]) & (p > np.r_[p[1:], 0]))
            # Sub-frame peak position by a parabola.
            i = at[(at > 0) & (at < len(p) - 1)]
            y0, y1, y2 = p[i - 1], p[i], p[i + 1]
            peaks = (i + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-9)) / 50
            used = np.zeros(len(peaks), bool)
            for w in t:
                near = np.flatnonzero(~used & (np.abs(peaks - w) <= tol))
                if len(near):
                    used[near[np.argmin(np.abs(peaks[near] - w))]] = True
            hit, made, want = hit + used.sum(), made + len(peaks), want + len(t)
        best = max(best, 200 * hit / max(1, made + want))
    return best


def probe():
    from student_model import Teacher
    hubert = Teacher("cnhubert").to(DEV)
    vowels = json.load(open(os.path.join(root, "vowels.json")))
    names = sorted({v for s in vowels.values() for _, _, v in s})
    data = []
    for song in songs:
        x = load_audio(song)
        T = len(x) // 320
        label = torch.full((T,), -100)
        for a, b, v in vowels[song]:
            label[round(a * 50): round(b * 50) + 1] = names.index(v)
        a, b = [], []
        with torch.no_grad():
            for s in range(0, T, 1000):  # 20 s windows with 3 s on both sides
                lo, hi = max(0, s - 150), min(T, s + 1150)
                wav = x[lo * 320: hi * 320]
                keep = slice(s - lo, min(T, s + 1000) - lo)
                for into, states in ((a, hubert.states(wav[None])[[4, 7, 9, 12], 0]), (b, tiny(wav)[0])):
                    into.append([F.interpolate(h.T[None].float(), size=hi - lo, mode="linear")[0].T[keep].half().cpu() if len(h) != hi - lo else h[keep].half().cpu() for h in states])
        starts = np.array([w[2] + offset for w in json.load(open(os.path.join(root, "songs", song, "truth.json")))])
        heat = np.exp(-0.5 * ((np.arange(T)[:, None] / 50 - starts[None]) / 0.02) ** 2).max(1).astype(np.float32)
        data.append(dict(cnhubert=[torch.cat(p) for p in zip(*a)], tinyasr=[torch.cat(p) for p in zip(*b)], label=label, heat=torch.from_numpy(heat), starts=starts))
    phones = len(names)
    print("features ready")
    for name in ("cnhubert", "tinyasr"):
        scores, same, total = [None] * len(data), 0, 0
        for fold in range(5):
            torch.manual_seed(fold)
            rng = np.random.default_rng(fold)
            train = [d for i, d in enumerate(data) if i % 5 != fold]
            net = Probe([s.shape[1] for s in data[0][name]], phones).to(DEV)
            opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=1500)
            p = np.array([len(d["label"]) for d in train], dtype=float)
            for _ in range(1500):
                pick = [(train[i], rng.integers(0, len(train[i]["label"]) - 400)) for i in rng.choice(len(train), 16, p=p / p.sum())]
                xs = [torch.stack([d[name][k][s: s + 400] for d, s in pick]).to(DEV) for k in range(len(data[0][name]))]
                heat, label = (torch.stack([d[key][s: s + 400] for d, s in pick]).to(DEV) for key in ("heat", "label"))
                start, phone = net(xs)
                loss = 5 * F.binary_cross_entropy_with_logits(start, heat) + 0.3 * F.cross_entropy(phone.flatten(0, 1), label.flatten())
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
            net.eval()
            for i, d in enumerate(data):
                if i % 5 != fold:
                    continue
                with torch.no_grad():
                    start, phone = net([s[None].to(DEV) for s in d[name]])
                scores[i] = torch.sigmoid(start[0]).cpu().numpy()
                sung = d["label"] >= 0
                same += int((phone[0].argmax(1).cpu() == d["label"])[sung].sum())
                total += int(sung.sum())
        truths = [d["starts"] for d in data]
        print("| %s | word starts F1 within 20 ms %.1f, within 50 ms %.1f | right vowel (of %d) %.1f%% of frames |" % (name, f1(scores, truths, 0.02), f1(scores, truths, 0.05), phones, 100 * same / total))


asr() if mode == "asr" else probe()
