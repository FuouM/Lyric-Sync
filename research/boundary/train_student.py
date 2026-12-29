# Trains the small boundary models of student_model.py on the crops, augmentation, loss and validation questions of train_boundary.py.
#   --teacher <run dir> --frames <name>  copy a trained boundary model whose frames teacher_frames.py stored beside every data set: its window
#       distributions (KL at --distill-t) and its frame embeddings. The student takes over the teacher's phone-context weights. They stay
#       fixed for the first half, while the frame weight is 1; then they train at a tenth of the rate and the frame weight falls to 0.2.
#   --stems <dir>  unlabelled singing with its backing track (fetch_musdb.py): --stem-crops of it join every batch for the frame copying,
#       and backing tracks bleed into half of all crops at -25..-10 dB.
# The teacher heard the clean recording, the student hears the augmented crop. One-cycle learning rate over --steps, a tenth of it for a
# pretrained encoder. Validation and checkpoints use the running average of the weights (0.999); best.pt has the lowest validation loss,
# last.pt is the end of the run. --init starts from a checkpoint; --emd adds the mean distance (frames) between predicted and true
# distributions, which unlike the cross entropy grows with how far off a miss is.
# usage: python research/boundary/train_student.py --out .cache/student/a0 --data .cache/gtsinger_ds_full,.cache/ritsu_ds@0.2
#        --teacher .cache/shipped --frames shipped --stems .cache/musdb_train_ds
import argparse
import json
import os
import queue
import sys
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(__file__))
from boundary_model import EN_PHONES, JA_PHONES, PHONE_ID, SR, BoundaryModel, VoicedLogMel  # noqa: E402
from student_model import WIDTH, StudentBoundary, student_state  # noqa: E402
from train_boundary import AUG_PARTS, Data, ValCache, augment, make_batch, window_logits, window_loss  # noqa: E402

VOWELS = {PHONE_ID["en/" + p] for p in EN_PHONES if p[0] in "aeiou"} | {PHONE_ID["ja/" + p] for p in JA_PHONES if p in list("aiueo")}
TEXT = ("phone_emb.", "pos_emb", "kind_emb.", "lang_emb.", "query.")
HOP = 160


@torch.no_grad()
def evaluate(model, val):
    """Validation cross entropy and argmax errors (ms): all boundaries, per language, and same vowel on a new note (the last phone on the left
    and the first on the right are the same vowel)."""
    model.eval()
    errs, nll, lang, again = [], 0.0, [], []
    for audio, items, lg in val.batches:
        with torch.autocast("cuda", dtype=torch.float16):
            fr = model.frames(audio.float()).float()
        loss, logits = window_loss(model, fr, items)
        nll += loss.item() * len(items)
        errs.append(np.abs(logits.argmax(1).float().cpu().numpy() - np.array([it[1] for it in items])) * 10.0)
        lang += [l for l, _ in lg]
        again += [it[4][1] == it[4][2] and it[4][1] in VOWELS for it in items]
    model.train()
    e, lang, again = np.concatenate(errs), np.array(lang), np.array(again)
    res = {"n": len(e), "nll": nll / len(e), "mean_ms": e.mean(), "median_ms": np.median(e), "le25": (e <= 25).mean(), "le50": (e <= 50).mean(),
           "again_n": int(again.sum())}
    for name, mask in (("en", lang == "en"), ("ja", lang == "ja"), ("again", again)):
        if mask.any():
            res[name + "_mean_ms"], res[name + "_le25"] = e[mask].mean(), (e[mask] <= 25).mean()
    return {k: round(float(v), 5) for k, v in res.items()}


class FeatureCopy(nn.Module):
    """Distance between the student's taps and a teacher's layers, over the frames that hold audio (short crops are padded with silence)."""

    def __init__(self, teacher):
        super().__init__()
        self.heads = nn.ModuleList(nn.Linear(WIDTH, teacher.dim) for _ in teacher.taps)

    def forward(self, taps, targets, clean):
        """targets: the teacher's output at its taps; clean: the crops (B, S) it heard."""
        sound = clean[:, : targets[0].shape[1] * 320].unflatten(1, (-1, 320)).abs().amax(-1) > 0
        total = 0.0
        for head, tap, target in zip(self.heads, taps, targets):
            y, target = head(tap.float()[sound]), target[sound]
            total = total + F.l1_loss(y, target) - F.logsigmoid(F.cosine_similarity(y, target, dim=-1)).mean()
        return total / len(taps)


def timing_kl(logits, want, temp):
    """KL(teacher || student) of the window distributions at a temperature, scaled by its square to keep the gradient's size."""
    want = F.log_softmax(want / temp, 1)
    return temp ** 2 * (want.exp() * (want - F.log_softmax(logits / temp, 1))).sum(1).mean()


def mean_distance(logits, items):
    """Earth mover's distance between each window's softmax and its true time, in frames."""
    at = torch.arange(logits.shape[1], device=logits.device)[None]
    truth = torch.tensor([it[1] for it in items], device=logits.device)[:, None]
    return (F.softmax(logits, 1).cumsum(1) - (at >= truth).float()).abs().sum(1).mean()


def swap(params, averages):
    for p, a in zip(params, averages):
        p.data, a.data = a.data, p.data


def load_teacher(run):
    """The phone-context side of a trained boundary model; its audio side is in the stored frames."""
    state = torch.load(os.path.join(run, "best.pt"), map_location="cpu")
    model = BoundaryModel(None, cached_dim=768)
    model.load_state_dict({k: v for k, v in state.items() if k != "layer_w"})
    return model.eval().requires_grad_(False)


class Frames:
    """Teacher frames stored beside one data set."""

    def __init__(self, path, name):
        self.first = json.load(open(os.path.join(path, name + ".json")))
        self.rows = np.memmap(os.path.join(path, name + ".f16"), dtype=np.float16, mode="r").reshape(-1, 65)

    def crop(self, e, start, T):
        n = min(T, e["length"] // HOP - start // HOP)
        out = np.zeros((T, 65), dtype=np.float16)
        at = self.first[str(e["offset"])] + start // HOP
        out[:n] = self.rows[at: at + n]
        return out


class Stems:
    """Unlabelled vocals and their backing tracks. Crops start in seconds where the voice is within 30 dB of the song's loudest second."""

    def __init__(self, path):
        self.vocal, self.backing = (np.memmap(os.path.join(path, f), dtype=np.int16, mode="r") for f in ("audio.int16", "backing.int16"))
        self.starts = []
        for e in json.load(open(os.path.join(path, "index.json"), encoding="utf-8")):
            n = e["length"] // SR
            x = self.vocal[e["offset"]: e["offset"] + n * SR].reshape(n, SR).astype(np.float32)
            loud = np.sqrt((x * x).mean(1))
            self.starts += [(e, int(s) * SR) for s in np.flatnonzero(loud > loud.max() * 10 ** (-30 / 20)) if s < n - 6]

    def draw(self, rng, crop):
        """-> (entry, start, vocals, backing)"""
        e, second = self.starts[rng.integers(len(self.starts))]
        start = second + int(rng.integers(0, 100)) * HOP
        at = e["offset"] + start
        return e, start, self.vocal[at: at + crop].astype(np.float32) / 32768.0, self.backing[at: at + crop].astype(np.float32) / 32768.0


class Feed:
    """Batches from background threads, pinned: (vocals, second voices, backing tracks, teacher frames or None, questions). Stem crops come last."""

    def __init__(self, args, data, frames, stems, stem_frames, threads=3):
        self.q, self.stop = queue.Queue(maxsize=12), threading.Event()
        crop = int(args.crop * SR)
        T = crop // HOP

        def work(seed):
            rng, wav_of = np.random.default_rng(seed), data.reader()
            while not self.stop.is_set():
                crops = []
                wav, other, items = make_batch(data, wav_of, rng, args.batch, args.crop, crops)
                want = [frames[e["src"]].crop(e, s, T) for e, s in crops] if frames else []
                back = np.zeros_like(wav)
                if stems:
                    back = np.stack([stems.draw(rng, crop)[3] for _ in range(args.batch)])
                    drawn = [stems.draw(rng, crop) for _ in range(args.stem_crops)]
                    wav = np.concatenate([wav, *(d[2][None] for d in drawn)])
                    back = np.concatenate([back, *(d[3][None] for d in drawn)])
                    other = np.concatenate([other, other[: len(drawn)]])
                    want += [stem_frames.crop(e, s, T) for e, s, _, _ in drawn]
                batch = [torch.from_numpy(x).pin_memory() for x in (wav, other, back)] + [torch.from_numpy(np.stack(want)).pin_memory() if want else None, items]
                while not self.stop.is_set():
                    try:
                        self.q.put(batch, timeout=0.5)
                        break
                    except queue.Full:
                        continue

        for k in range(threads):
            threading.Thread(target=work, args=(1000 * args.seed + k,), daemon=True).start()

    def next(self):
        return self.q.get(timeout=60)


def bleed(wav, back, gen):
    """Half of the crops get their backing track at -25..-10 dB of the voice."""
    level = 10 ** (-(10 + 15 * torch.rand(len(wav), 1, device=wav.device, generator=gen)) / 20)
    on = torch.rand(len(wav), 1, device=wav.device, generator=gen) < 0.5
    rms = [x.pow(2).mean(1, keepdim=True).sqrt() for x in (wav, back)]
    return wav + on * level * rms[0] / (rms[1] + 1e-4) * back


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--encoder", default="conformer")
    ap.add_argument("--head", choices=["gru", "conv"], default="conv")
    ap.add_argument("--teacher")
    ap.add_argument("--frames", help="name the teacher's frames were stored under")
    ap.add_argument("--distill-t", type=float, default=2.0)
    ap.add_argument("--init")
    ap.add_argument("--emd", type=float, default=0.0)
    ap.add_argument("--stems")
    ap.add_argument("--stem-crops", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--crop", type=float, default=5.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--val-max", type=int, default=0)
    args = ap.parse_args()
    if bool(args.teacher) != bool(args.frames) or (args.stems and not args.teacher):
        ap.error("--teacher and --frames go together, and --stems needs them")
    os.makedirs(args.out, exist_ok=True)
    cfg = {"encoder": args.encoder, "head": args.head, "level": "voiced", "target": "vowel", "context": True}
    json.dump({**cfg, "args": vars(args)}, open(os.path.join(args.out, "config.json"), "w"), indent=1)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev)
    gen.manual_seed(args.seed)

    data = Data(cfg, args.data, 1.0, args.val_max)
    val = ValCache(data, dev)
    model = StudentBoundary(args.encoder, args.head)
    model.logmel = VoicedLogMel()
    model.to(dev)
    teacher, frames, stems, stem_frames = None, [], None, None
    if args.teacher:
        teacher = load_teacher(args.teacher).to(dev)
        model.load_state_dict({k: v for k, v in teacher.state_dict().items() if k.startswith(TEXT)}, strict=False)
        frames = [Frames(os.path.dirname(p), args.frames) for p in data.paths]
        spread = torch.from_numpy(frames[0].rows[:200000].astype(np.float32).std(0)).to(dev)
    if args.init:
        missing, unexpected = model.load_state_dict(torch.load(args.init, map_location=dev), strict=False)
        assert not unexpected and all(k.startswith("teachers.") for k in missing), (missing, unexpected)
    if args.stems:
        stems, stem_frames = Stems(args.stems), Frames(args.stems, args.frames)
    text = [p for n, p in model.named_parameters() if n.startswith(TEXT)]
    grown = [p for n, p in model.named_parameters() if n.startswith("encoder.net.")]
    audio = [p for n, p in model.named_parameters() if not n.startswith((*TEXT, "encoder.net.")) and p.requires_grad]
    params = audio + text + grown
    averages = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW([{"params": audio}, {"params": text}, {"params": grown}], lr=args.lr, weight_decay=0.01, fused=True)
    cycle = torch.optim.lr_scheduler.OneCycleLR(opt, [args.lr, args.lr, 0.1 * args.lr], total_steps=args.steps + 1, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")
    feed = Feed(args, data, frames, stems, stem_frames)
    board = SummaryWriter(args.out, flush_secs=5)
    print("%d train / %d val segments, %d questions; %.2fM parameters; %d stem starts" % (
        len(data.train), len(data.val), val.n_items, sum(p.numel() for p in params) / 1e6, len(stems.starts) if stems else 0), flush=True)

    best, sums, t0 = None, torch.zeros(3, device=dev), time.time()
    try:
        for step in range(1, args.steps + 1):
            clean, other, back, want, items = feed.next()
            clean = clean.to(dev, non_blocking=True)
            wav = bleed(clean, back.to(dev, non_blocking=True), gen) if stems else clean
            wav = augment(wav, other.to(dev, non_blocking=True), gen, AUG_PARTS)
            with torch.autocast("cuda", dtype=torch.float16):
                fr = model.frames(wav)
            model.taps = None
            fr = fr.float()
            loss, logits = window_loss(model, fr, items)
            parts = [loss.detach()]
            if args.emd:
                loss = loss + args.emd * mean_distance(logits, items)
            done = step / args.steps
            if teacher:
                want = want.to(dev, non_blocking=True).float()
                kl = timing_kl(logits, window_logits(teacher, want, items), args.distill_t)
                sound = clean.unflatten(1, (-1, HOP)).abs().amax(-1) > 0
                near = F.smooth_l1_loss((fr / spread)[sound], (want / spread)[sound])
                parts += [kl.detach(), near.detach()]
                loss = loss + kl + (1.0 if done <= 0.5 else 1.0 - 1.6 * (done - 0.5)) * near
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            if teacher:
                opt.param_groups[1]["lr"] = 0.0 if done <= 0.5 else 0.1 * opt.param_groups[0]["lr"]
            scaler.step(opt)
            scaler.update()
            cycle.step()
            with torch.no_grad():
                torch._foreach_lerp_(averages, params, 1 - min(0.999, step / (step + 9)))
            sums[: len(parts)] += torch.stack(parts)
            if step % 50 == 0:
                for name, v in zip(("timing_loss", "copy_timing", "copy_frames"), (sums / 50).tolist()[: len(parts)]):
                    board.add_scalar("train/" + name, v, step)
                sums.zero_()
            if step % args.eval_every:
                continue
            swap(params, averages)
            res = {"step": step, **evaluate(model, val), "minutes": round((time.time() - t0) / 60, 1)}
            for key in ("nll", "mean_ms", "le25"):
                board.add_scalar("val/" + key, res[key], step)
            star = best is None or res["nll"] < best["nll"]
            if star:
                best = res
                torch.save(student_state(model), os.path.join(args.out, "best.pt"))
                json.dump(res, open(os.path.join(args.out, "best.json"), "w"))
            if step == args.steps:
                torch.save(student_state(model), os.path.join(args.out, "last.pt"))
            swap(params, averages)
            print("%5d nll %.4f%s mean %.1f le25 %.3f | %.1f min" % (step, res["nll"], "*" if star else " ", res["mean_ms"], res["le25"], res["minutes"]), flush=True)
    finally:
        feed.stop.set()
    board.close()
    print("DONE %s best %.4f at %d, %.1f min" % (args.out, best["nll"], best["step"], (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
