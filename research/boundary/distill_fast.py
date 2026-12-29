# Quick comparison of teachers for the small student: a fixed pool of crops is drawn once, each teacher runs over it once (clean audio), and
# every student trains on that pool with fresh augmentation, the same number of steps and the same one-cycle learning rate. Each run keeps its
# checkpoint with the lowest validation loss. A run is "plain" or teachers joined by "+", each optionally @<weight> (default 1) or @decay
# (from 1 to 0 over the first 60% of the steps):
#   hubert, mert   three of the encoder's layers, through trained linear layers
#   similar        how alike nearby frames are (cosine, up to 300 ms apart) in the same HuBERT layers; no projection
#   timing         the window distributions of the boundary model --prod, at temperature --distill-t
#   frames         that model's 100 fps frame embeddings; the student starts from its phone-context weights, so both share one query space
# "mask" in a run is no teacher: it turns on SpecAugment.
# Live curves: tensorboard --logdir <dir> (timing loss, copy loss, gradient norm, step time, validation).
# usage: python research/boundary/distill_fast.py --data <dirs> --out <dir> [--prod <run dir>] [--batches 200] [--steps 1200] [--runs plain,timing,hubert@decay,plain]
import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(__file__))
from student_model import StudentBoundary, Teacher, TimingTeacher, student_state  # noqa: E402
from train_boundary import AUG_PARTS, Data, ValCache, augment, make_batch, window_logits, window_loss  # noqa: E402
from train_student import FeatureCopy, evaluate, timing_kl  # noqa: E402

PROD = ("timing", "frames")
TEXT = ("phone_emb.", "pos_emb", "kind_emb.", "lang_emb.", "query.")


def parse(run):
    """-> {teacher: weight, or "decay"}"""
    parts = [] if run == "plain" else [t.partition("@") for t in run.split("+")]
    return {n: w if w == "decay" else float(w or 1) for n, _, w in parts}


def similar_loss(taps, targets, clean, reach=15):
    sound = clean[:, : targets.shape[2] * 320].unflatten(1, (-1, 320)).abs().amax(-1) > 0
    total = 0.0
    for tap, target in zip(taps, targets):
        x, y = F.normalize(tap.float(), dim=-1), F.normalize(target, dim=-1)
        for d in range(1, reach + 1):
            both = sound[:, d:] & sound[:, :-d]
            total = total + F.mse_loss((x[:, d:] * x[:, :-d]).sum(-1)[both], (y[:, d:] * y[:, :-d]).sum(-1)[both])
    return total / (reach * len(taps))

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--batches", type=int, default=200)
ap.add_argument("--steps", type=int, default=1200)
ap.add_argument("--val-max", type=int, default=0)
ap.add_argument("--encoder", default="conformer")
ap.add_argument("--head", choices=["gru", "conv"], default="conv")
ap.add_argument("--runs", default="plain,plain,hubert,mert,hubert+mert")
ap.add_argument("--prod", help="run dir of a trained boundary model, for timing and frames")
ap.add_argument("--distill-t", type=float, default=2.0)
args = ap.parse_args()
cfg = {"encoder": args.encoder, "head": args.head, "target": "vowel", "context": True}
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
runs = args.runs.split(",")
t0 = time.time()
data = Data(cfg, args.data, 1.0, args.val_max)
val = ValCache(data, dev)
rng, wav_of = np.random.default_rng(0), data.reader()
pool = [make_batch(data, wav_of, rng, 24, 5.0) for _ in range(args.batches)]
audio = [(torch.from_numpy(w).half().to(dev), torch.from_numpy(o).half().to(dev), it) for w, o, it in pool]
print("%d train / %d val segments, %d questions, %d crops, %.0f s" % (len(data.train), len(data.val), val.n_items, 24 * len(pool), time.time() - t0), flush=True)
feats, shapes = {}, {}
used = {"hubert" if t == "similar" else t for r in runs for t in parse(r)} - {"mask"}
prod = None
for name in sorted({"hubert" if t in PROD else t for t in used}):
    t1 = time.time()
    teacher = Teacher(name).to(dev)
    shapes[name] = SimpleNamespace(taps=teacher.taps, dim=teacher.dim)
    if name == "hubert" and used & set(PROD):
        prod = TimingTeacher(args.prod, teacher.dim).to(dev)
    feats[name], prod_frames = [], []
    for w, _, _ in audio:
        w = w.float()
        states = teacher.states(w)
        if name in used:
            feats[name].append(Teacher.at_50(states[list(teacher.taps)], w.shape[1] // 320).half().cpu())
        if name == "hubert" and prod:
            prod_frames.append(prod.frames(w, states))
    if prod_frames:
        feats["prod"] = prod_frames
        spread = torch.cat([f.flatten(0, 1) for f in prod_frames[:20]]).std(0)
    print("%s ran once over the pool: %.0f s" % (name, time.time() - t1), flush=True)
    del teacher
    torch.cuda.empty_cache()
for k, run in enumerate(runs):
    seed = runs[:k].count(run)
    weights = parse(run)
    mask = weights.pop("mask", 0) > 0
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    out = os.path.join(args.out, run.replace("+", "_") + str(seed))
    os.makedirs(out, exist_ok=True)
    board = SummaryWriter(out, flush_secs=5)
    model = StudentBoundary(args.encoder, args.head).to(dev)
    model.mask_mel = mask
    if "frames" in weights:
        model.load_state_dict({k: v for k, v in prod.model.state_dict().items() if k.startswith(TEXT)}, strict=False)
    heads = nn.ModuleDict({n: FeatureCopy(shapes[n]) for n in weights if n in shapes}).to(dev)
    params = [p for p in [*model.parameters(), *heads.parameters()] if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=args.steps + 1, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda")
    order = np.random.default_rng(seed)
    t1, queue, best = time.time(), [], None
    for step in range(args.steps):
        queue = queue or list(order.permutation(len(audio)))
        b = queue.pop()
        clean, other, items = audio[b]
        with torch.autocast("cuda", dtype=torch.float16):
            fr = model.frames(augment(clean.float(), other.float(), gen, AUG_PARTS))
        fr = fr.float()
        timing, logits = window_loss(model, fr, items)
        loss = timing
        copy = {}
        for n, w in weights.items():
            if w == "decay":
                w = 0.5 + 0.5 * math.cos(math.pi * min(1.0, step / (0.6 * args.steps)))
            if w == 0:
                continue
            if n == "timing":
                copy[n] = timing_kl(logits, window_logits(prod.model, feats["prod"][b], items), args.distill_t)
            elif n == "similar":
                copy[n] = similar_loss(model.taps, feats["hubert"][b].to(dev).float(), clean)
            elif n == "frames":
                sound = clean.unflatten(1, (-1, 160)).abs().amax(-1) > 0
                copy[n] = F.smooth_l1_loss((fr / spread)[sound], (feats["prod"][b] / spread)[sound])
            else:
                copy[n] = heads[n](model.taps, feats[n][b].to(dev).float(), clean)
            loss = loss + w * copy[n]
        model.taps = None
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        # Loose enough that a teacher's gradient does not shrink the timing gradient.
        norm = torch.nn.utils.clip_grad_norm_(params, 5.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if (step + 1) % 20 == 0:
            board.add_scalar("train/timing_loss", timing.item(), step + 1)
            for n, v in copy.items():
                board.add_scalar("train/copy_" + n, v.item(), step + 1)
            board.add_scalar("train/grad_norm", norm.item(), step + 1)
            board.add_scalar("train/lr", sched.get_last_lr()[0], step + 1)
            board.add_scalar("train/seconds", time.time() - t1, step + 1)
        if (step + 1) % 200 == 0:
            res = evaluate(model, val)
            if best is None or res["nll"] < best["nll"]:
                best = {**res, "step": step + 1}
                torch.save(student_state(model), os.path.join(out, "best.pt"))
            for key in ("nll", "mean_ms", "le25"):
                board.add_scalar("val/" + key, res[key], step + 1)
            print("%-12s %5d train %.3f val %.4f mean %.1f | %.0f s" % (run + str(seed), step + 1, timing.item(), res["nll"], res["mean_ms"], time.time() - t1), flush=True)
    board.close()
    json.dump({**cfg, "args": {**vars(args), "run": run, "seed": seed}}, open(os.path.join(out, "config.json"), "w"), indent=1)
    json.dump(best, open(os.path.join(out, "best.json"), "w"))
    print("RESULT %-12s seed %d step %d nll %.4f mean %.1f le25 %.3f le50 %.3f | %.0f s" % (run, seed, best["step"], best["nll"],
          best["mean_ms"], best["le25"], best["le50"], time.time() - t1), flush=True)
