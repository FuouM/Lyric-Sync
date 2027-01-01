# Trains the forced aligner's head on a frozen encoder: per 10 ms frame the phone (the vocabulary of HubertFA's base model, so lyricsync's decoder
# reads it unchanged), the phone edges, and breaths. Labels are the sung phones themselves: GTSinger's annotation (every phone's start and end)
# and, for Ritsu, the syllables of the data set (a mora is its consonant up to `vowel`, then its vowel).
# Crops, augmentation, backing tracks and the validation songs are those of train_student.py / train_boundary.py.
# A phone that the vocabulary lacks is an error. The dictionary's schwa, flap and second r, which the labels write as ah, t and r, share the
# outputs of those phones (SAME).
# usage: python research/boundary/train_aligner.py labels <GTSinger root> <data set dir>     once: writes <data set dir>/phones.json
#        python research/boundary/train_aligner.py --out .cache/long/aligner --encoder frozen:tinyasr [--data ...] [--stems .cache/musdb_train_ds]
#        [--steps 3000] [--seed 0]
import argparse
import json
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(__file__))
from boundary_model import SR, VoicedLogMel  # noqa: E402
from build_dataset import en_phone, ja_phone  # noqa: E402
from student_model import ConvNeXtBlock, Teacher  # noqa: E402
from train_boundary import AUG_PARTS, augment, is_val  # noqa: E402
from train_student import bleed  # noqa: E402

HOP = 160
SAME = {"en/ax": "en/ah", "en/dx": "en/t", "en/_r": "en/r"}
SILENCE = {"<SP>": "SP", "SP": "SP", "": "SP", "<AP>": "AP", "AP": "AP"}


def vocabulary_name(lang, phone):
    """A phone in the data sets' spelling -> its key in the vocabulary, where a geminate's closure belongs to no language."""
    return "cl" if phone == "cl" else lang + "/" + phone


def gtsinger_phones(root, entry):
    """[(start, end, phone)] of one recording."""
    out = []
    for w in json.load(open(os.path.join(root, entry["id"] + ".json"), encoding="utf-8")):
        for p, a, b in zip(w["ph"], w["ph_start"], w["ph_end"], strict=True):
            out.append((a, b, SILENCE[p] if p in SILENCE else vocabulary_name(entry["lang"], en_phone(p) if entry["lang"] == "en" else ja_phone(p))))
    return out


def mora_phones(entry):
    """[(start, end, phone)] from a data set's syllables; what lies between the runs is silence."""
    out, at = [], 0.0
    for run in entry["runs"]:
        for s in run:
            if s["start"] > at + 1e-6:
                out.append((at, s["start"], "SP"))
            *front, last = s["phones"]
            edges = np.linspace(s["start"], s["vowel"], len(front) + 1)
            out += [(a, b, vocabulary_name(entry["lang"], p)) for a, b, p in zip(edges[:-1], edges[1:], front)]
            out.append((s["vowel"], s["end"], vocabulary_name(entry["lang"], last)))
            at = s["end"]
    out.append((at, entry["length"] / SR, "SP"))
    return out


class AlignerHead(nn.Module):
    """Encoder features at 50 fps and the log-mel -> (B, T, phones), (B, T) edges, (B, T, 3) none / breath / other at 100 fps."""

    def __init__(self, dim, vocab, size, d=256):
        super().__init__()
        source = torch.arange(size)
        for alias, phone in SAME.items():
            source[vocab[alias]] = vocab[phone]
        self.register_buffer("source", source)
        self.inp = nn.Linear(dim + 80, d)
        self.blocks = nn.Sequential(*(ConvNeXtBlock(d, dil) for dil in (1, 2, 4)))
        self.norm = nn.LayerNorm(d)
        self.phone, self.edge, self.breath = nn.Linear(d, size), nn.Linear(d, 1), nn.Linear(d, 3)

    def forward(self, h, mel):
        h = F.interpolate(h.float().transpose(1, 2), size=mel.shape[1], mode="linear", align_corners=False).transpose(1, 2)
        x = self.norm(self.blocks(self.inp(torch.cat([h, mel], -1))))
        return self.phone(x), self.edge(x)[..., 0], self.breath(x)


class Aligner(nn.Module):
    def __init__(self, encoder, vocab, size):
        super().__init__()
        self.teacher = Teacher(encoder.split(":")[1])
        self.mix = nn.Parameter(torch.zeros(self.teacher.layers))
        self.logmel = VoicedLogMel()
        self.head = AlignerHead(self.teacher.dim, vocab, size)

    def forward(self, wav):
        h = (torch.softmax(self.mix, 0)[:, None, None, None] * self.teacher(wav)).sum(0)
        return self.head(h, self.logmel(wav)[:, : wav.shape[1] // HOP])


class Songs:
    def __init__(self, spec, vocab):
        self.files, shares, self.entries = [], [], []
        self.vocab = vocab
        for k, part in enumerate(spec.split(",")):
            path, _, share = part.partition("@")
            self.files.append(os.path.join(path, "audio.int16"))
            shares.append(float(share) if share else None)
            index = json.load(open(os.path.join(path, "index.json"), encoding="utf-8"))
            labels = None if index[0]["id"].startswith("ritsu/") else json.load(open(os.path.join(path, "phones.json"), encoding="utf-8"))
            for e in index:
                phones = mora_phones(e) if labels is None else labels[e["id"]]
                self.entries.append({"src": k, "offset": e["offset"], "length": e["length"], "val": is_val(e["song"]), "lang": e["lang"],
                                     "phones": np.array([vocab[p] for _, _, p in phones]), "breath": np.array([p == "AP" for _, _, p in phones]), "at": np.array([(a, b) for a, b, _ in phones])})
        self.train = [e for e in self.entries if not e["val"]]
        self.val = [e for e in self.entries if e["val"]]
        length = np.array([e["length"] for e in self.train], float)
        src = np.array([e["src"] for e in self.train])
        fixed = sum(s for s in shares if s is not None)
        free = sum(length[src == k].sum() for k, s in enumerate(shares) if s is None)
        for k, s in enumerate(shares):
            on = src == k
            length[on] *= (s if s is not None else (1 - fixed) * length[on].sum() / free) / length[on].sum()
        self.p = length / length.sum()

    def labels(self, e, start, T):
        """Phone (-100 where nothing is labelled), edge (1 at a phone's start, 0 two frames away) and breath targets of T frames from sample `start`."""
        t0 = start / SR
        phone = np.full(T, -100, dtype=np.int64)
        centre = t0 + (np.arange(T) + 0.5) / 100
        k = np.searchsorted(e["at"][:, 0], centre, side="right") - 1
        inside = (k >= 0) & (centre < e["at"][np.maximum(k, 0), 1])
        phone[inside] = e["phones"][k[inside]]
        changes = e["at"][1:, 0][e["phones"][1:] != e["phones"][:-1]]
        d = np.abs((changes[None] - t0) * 100 - np.arange(T)[:, None]).min(1) if len(changes) else np.full(T, 9.0)
        breath = np.where(inside, e["breath"][k].astype(int), -100)
        return phone, np.clip(1 - d / 2, 0, 1).astype(np.float32), breath


class Feed:
    def __init__(self, songs, args, stems, threads=3):
        self.q, self.stop = queue.Queue(maxsize=12), False
        S = int(args.crop * SR)

        def work(seed):
            rng = np.random.default_rng(seed)
            audio = [np.memmap(f, dtype=np.int16, mode="r") for f in songs.files]
            back = np.memmap(os.path.join(args.stems, "backing.int16"), dtype=np.int16, mode="r")

            def crop():
                e = songs.train[rng.choice(len(songs.train), p=songs.p)]
                start = 0 if e["length"] <= S else int(rng.integers(0, e["length"] - S)) // HOP * HOP
                x = np.zeros(S, np.float32)
                n = min(S, e["length"])
                x[:n] = audio[e["src"]][e["offset"] + start: e["offset"] + start + n] / 32768.0
                return e, start, x

            while not self.stop:
                rows = []
                for _ in range(args.batch):
                    e, start, x = crop()
                    at = int(rng.integers(0, len(back) - S))
                    rows.append((x, crop()[2], back[at: at + S] / np.float32(32768.0), *songs.labels(e, start, S // HOP)))
                batch = [torch.from_numpy(np.stack(c)).pin_memory() for c in zip(*rows)]
                while not self.stop:
                    try:
                        self.q.put(batch, timeout=0.5)
                        break
                    except queue.Full:
                        continue

        for k in range(threads):
            threading.Thread(target=work, args=(1000 * args.seed + k,), daemon=True).start()


@torch.no_grad()
def evaluate(model, songs, vowels):
    """On the validation songs, clean: phone accuracy on sung frames, of the vowels alone, and phone starts found within 20 ms (F1 at 0.35, lyricsync's threshold)."""
    model.eval()
    audio = [np.memmap(f, dtype=np.int16, mode="r") for f in songs.files]
    right, vowel, hit, made, want = np.zeros(2), np.zeros(2), 0, 0, 0
    loss = []
    silent = [songs.vocab["SP"]]
    for e in songs.val:
        x = audio[e["src"]][e["offset"]: e["offset"] + e["length"]].astype(np.float32)
        x = torch.from_numpy(x / (np.abs(x).max() + 1e-6) * 0.9).cuda()[None]
        phone, edge, _ = model(x)
        T = phone.shape[1]
        label, target, _ = songs.labels(e, 0, T)
        loss.append(F.cross_entropy(phone[0], torch.from_numpy(label).cuda(), ignore_index=-100).item())
        got = phone[0].argmax(1).cpu().numpy()
        sung = (label != -100) & ~np.isin(label, silent)
        on = sung & np.isin(label, vowels)
        right += [(got == label)[sung].sum(), sung.sum()]
        vowel += [(got == label)[on].sum(), on.sum()]
        p = torch.sigmoid(edge[0]).cpu().numpy()
        peaks = np.flatnonzero((p[1:-1] >= 0.35) & (p[1:-1] >= p[:-2]) & (p[1:-1] > p[2:])) + 1
        truth = e["at"][1:, 0][e["phones"][1:] != e["phones"][:-1]] * 100
        d = np.abs(peaks[:, None] - truth[None]) if len(truth) else np.full((len(peaks), 1), 99)
        hit += ((d.min(0) <= 2).sum() if len(peaks) and len(truth) else 0) + (d.min(1) <= 2).sum() if len(peaks) else 0
        made, want = made + len(peaks), want + len(truth)
    model.train()
    return {"loss": float(np.mean(loss)), "phone": 100 * right[0] / right[1], "vowel": 100 * vowel[0] / vowel[1], "edge_f1": 100 * hit / (made + want)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--data", default=".cache/gtsinger_ds_full,.cache/ritsu_ds@0.2")
    ap.add_argument("--stems", default=".cache/musdb_train_ds")
    ap.add_argument("--vocab", default="packages/lyricsync/models/hubert-base/vocab.json")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--crop", type=float, default=5.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "config.json"), "w"), indent=1)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    spec = json.load(open(args.vocab, encoding="utf-8"))
    vocab = spec["vocab"]
    songs = Songs(args.data, vocab)
    vowels = [v for k, v in vocab.items() if "/" in k and k.split("/")[1][0] in "aeiou"]
    model = Aligner(args.encoder, vocab, spec["vocab_size"]).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    mean = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, args.lr, weight_decay=0.01, fused=True)
    cycle = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps + 1, pct_start=0.1)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(args.seed)
    feed = Feed(songs, args, args.stems)
    board = SummaryWriter(args.out, flush_secs=5)
    print("%d training and %d validation recordings, %.2f M weights" % (len(songs.train), len(songs.val), sum(p.numel() for p in params) / 1e6), flush=True)
    best, t0 = None, time.time()
    for step in range(1, args.steps + 1):
        wav, other, back, phone, edge, breath = (x.cuda(non_blocking=True) for x in feed.q.get(timeout=120))
        wav = augment(bleed(wav, back, gen), other, gen, AUG_PARTS)
        with torch.autocast("cuda", dtype=torch.float16):
            p, e, b = model(wav)
        losses = [F.cross_entropy(p.float().flatten(0, 1), phone.long().flatten(), ignore_index=-100),
                  F.binary_cross_entropy_with_logits(e.float(), edge.float(), pos_weight=torch.tensor(3.0, device="cuda")),
                  F.cross_entropy(b.float().flatten(0, 1), breath.long().flatten(), ignore_index=-100)]
        loss = losses[0] + 2 * losses[1] + 0.3 * losses[2]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        cycle.step()
        with torch.no_grad():
            torch._foreach_lerp_(mean, params, 1 - min(0.999, step / (step + 9)))
        if step % 50 == 0:
            for n, v in zip(("phone", "edge", "breath"), losses):
                board.add_scalar("train/" + n, v.item(), step)
        if step % args.eval_every:
            continue
        for q, m in zip(params, mean):
            q.data, m.data = m.data, q.data
        res = evaluate(model, songs, vowels)
        star = best is None or res["edge_f1"] + res["phone"] > best["edge_f1"] + best["phone"]
        if star:
            best = {"step": step, **res}
            torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("teacher.")}, os.path.join(args.out, "best.pt"))
            json.dump(best, open(os.path.join(args.out, "best.json"), "w"))
        for q, m in zip(params, mean):
            q.data, m.data = m.data, q.data
        for k, v in res.items():
            board.add_scalar("val/" + k, v, step)
        print("%5d loss %.3f phone %.1f%% vowel %.1f%% edges F1 %.1f%s | %.1f min" % (step, res["loss"], res["phone"], res["vowel"], res["edge_f1"], "*" if star else "", (time.time() - t0) / 60), flush=True)
    feed.stop = True
    board.close()
    print("DONE", args.out, best, flush=True)


def write_labels(root, data):
    index = json.load(open(os.path.join(data, "index.json"), encoding="utf-8"))
    with ThreadPoolExecutor(16) as pool:
        rows = list(pool.map(lambda e: gtsinger_phones(root, e), index))
    json.dump({e["id"]: r for e, r in zip(index, rows)}, open(os.path.join(data, "phones.json"), "w", encoding="utf-8"))
    print(len(rows), "recordings,", sum(map(len, rows)), "phones")


if __name__ == "__main__":
    write_labels(*sys.argv[2:4]) if sys.argv[1] == "labels" else main()
