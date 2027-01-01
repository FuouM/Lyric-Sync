# research/encoder/distill_encoder.py
# Trains a small replacement for the shared speech encoder (models/hubert-base/encoder.onnx, 94M parameters) by copying it. The three heads stay as
# they are: the student learns what they read, and part of its loss is measured behind them. Needs sung vocals only, no lyrics, notes or labels.
#   check    the PyTorch copies of the heads against onnxruntime
#   cache    the encoder's outputs on a folder of vocals (about 0.6 GB per hour)
#   train    the student
#   eval     a checkpoint or any encoder.onnx against the cached encoder, behind the real heads
#   export   a checkpoint to an encoder.onnx with the same inputs and outputs
# See README.md in this folder.
import argparse
import functools
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from student import SR, build, frames_of  # noqa: E402

AUDIO_SR = 44100
CHUNK, OVERLAP = 30 * AUDIO_SR, 2 * AUDIO_SR  # as the app runs the encoder (src/evidence/hubert.ts)
EXTS = {'.wav', '.flac', '.ogg', '.mp3'}
MODELS = Path(__file__).resolve().parents[2] / 'packages/lyricsync/models'
HEADS = {'base': 'hubert-base/heads.onnx', 'combined': 'hubert-combined/heads.onnx', 'boundary': 'boundary/head.onnx'}


# ---- audio and the big encoder

@functools.lru_cache(maxsize=1)
def resampled(path, sr):
    import soundfile as sf
    import torchaudio
    x = sf.read(path, dtype='float32', always_2d=True)[0].mean(1)
    return torchaudio.functional.resample(torch.from_numpy(x), sr, AUDIO_SR).numpy()


def read_audio(pieces):
    """pieces: [path, start, samples] at 44.1 kHz, joined with 0.3 s of silence."""
    import soundfile as sf
    out = []
    for path, start, n in pieces:
        sr = sf.info(path).samplerate
        if sr == AUDIO_SR:
            x = sf.read(path, start=start, frames=n, dtype='float32', always_2d=True)[0].mean(1)
        else:
            x = resampled(path, sr)[start: start + n]
        out += [x, np.zeros(int(0.3 * AUDIO_SR), np.float32)]
    return np.concatenate(out[:-1])


def session(model, device):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    providers = (['CUDAExecutionProvider'] if device == 'cuda' else []) + ['CPUExecutionProvider']
    s = ort.InferenceSession(model if isinstance(model, bytes) else str(model), so, providers=providers)
    if device == 'cuda' and 'CUDAExecutionProvider' not in s.get_providers():
        print('warning: onnxruntime has no CUDA here, the encoder runs on the CPU')
    return s


def cut_points(graph):
    """Names in the encoder graph: the 16 kHz vocal, HuBERT's input (the same with a channel axis), its last layer at 50 fps, the aligner's indices."""
    gather = [n for n in graph.node if n.op_type == 'GatherElements']
    first = [n for n in graph.node if n.op_type == 'Conv' and 'feature_extractor.conv_layers.0.conv' in n.input[1]]
    if len(gather) != 1 or len(first) != 1:
        raise SystemExit('this encoder.onnx is not built like the one the script was written for (see cut_points)')
    wave3 = first[0].input[0]
    wave = next(n for n in graph.node if wave3 in n.output).input[0]
    return wave, wave3, gather[0].input[0], gather[0].input[1]


def teacher_session(path, device):
    import onnx
    m = onnx.load(str(path))
    names = cut_points(m.graph)
    for name, t in zip(names, (1, 1, 1, 7)):
        m.graph.output.append(onnx.helper.make_tensor_value_info(name, t, None))
    return session(m.SerializeToString(), device), names


def group_files(root):
    """Long files in 30 s chunks as the app cuts them; short ones (phrase datasets) joined with others of the same folder up to 30 s."""
    import soundfile as sf
    jobs = []
    folders = {}
    for p in sorted(Path(root).rglob('*')):
        if p.suffix.lower() in EXTS:
            folders.setdefault(p.parent, []).append(p)
    for folder, files in folders.items():
        pool, size = [], 0
        for p in files:
            i = sf.info(str(p))
            n = int(i.frames * AUDIO_SR / i.samplerate)
            rel = p.relative_to(root)
            if n >= CHUNK * 2 // 3:
                name = str(rel.parent) if len(rel.parts) > 1 else rel.stem
                pos = 0
                while True:
                    jobs.append((name, [[str(p), max(0, min(pos, n - CHUNK)), min(n, CHUNK)]]))
                    if pos + CHUNK >= n:
                        break
                    pos += CHUNK - OVERLAP
                continue
            if pool and size + n > CHUNK:
                jobs.append((str(rel.parent), pool))
                pool, size = [], 0
            pool.append([str(p), 0, n])
            size += n + int(0.3 * AUDIO_SR)
        if pool:
            jobs.append((str(folder.relative_to(root)), pool))
    return jobs


def cmd_cache(a):
    out = Path(a.out)
    (out / 'chunks').mkdir(parents=True, exist_ok=True)
    jobs = group_files(a.vocals)
    if a.hours:
        random.Random(0).shuffle(jobs)
        jobs = jobs[: max(1, int(a.hours * 3600 * AUDIO_SR / CHUNK))]
    if not jobs:
        raise SystemExit(f'no audio under {a.vocals}')
    s, (wave, _, last, idx) = teacher_session(a.encoder, a.device)
    index, secs, t0 = [], 0.0, time.time()
    for k, (song, pieces) in enumerate(jobs):
        key = hashlib.sha1(json.dumps([[str(Path(p).relative_to(a.vocals)), b, n] for p, b, n in pieces]).encode()).hexdigest()[:16]
        d = out / 'chunks' / key
        if not (d / 'meta.json').exists():
            x = read_audio(pieces)
            if len(x) < AUDIO_SR:
                continue
            units, boundary, curves, w, ix = s.run([last, 'encoder/boundary', 'encoder/curves', wave, idx], {'waveform': x[None]})
            w = w.reshape(-1)
            if units.shape[1] != frames_of(len(w)):
                raise SystemExit(f'unexpected frame count: {units.shape[1]} for {len(w)} samples')
            peak = float(np.abs(w).max()) + 1e-9
            rms = np.sqrt(np.square(w[: len(w) // 320 * 320].reshape(-1, 320)).mean(1))
            active = rms > max(1e-3, rms.max() * 0.03)
            d.mkdir(exist_ok=True)
            np.save(d / 'wave.npy', np.round(w / peak * 32767).astype(np.int16))
            np.save(d / 'units.npy', units[0].astype(np.float16))
            np.save(d / 'boundary.npy', boundary[0].astype(np.float16))
            np.save(d / 'curves.npy', curves[0].astype(np.float32))
            np.save(d / 'idx.npy', ix[0, :, 0].astype(np.int32))
            np.save(d / 'active.npy', active)
            meta = {'key': key, 'song': song, 'pieces': pieces, 'peak': peak, 'samples': len(w), 'frames': int(units.shape[1]), 'active': float(active.mean())}
            (d / 'meta.json').write_text(json.dumps(meta))  # last: a chunk without it is done again
        meta = json.loads((d / 'meta.json').read_text())
        index.append(meta)
        secs += meta['samples'] / SR
        if k % 50 == 0 or k == len(jobs) - 1:
            print(f'{k + 1}/{len(jobs)} chunks, {secs / 3600:.2f} h of vocals, {time.time() - t0:.0f} s', flush=True)
    # mean and spread of every channel over sung frames, for the loss
    acc = {n: [np.zeros(768), np.zeros(768), 0] for n in ('units', 'boundary')}
    for m in random.Random(0).sample(index, min(len(index), 400)):
        d = out / 'chunks' / m['key']
        act = np.load(d / 'active.npy')[: m['frames']]
        for n, v in acc.items():
            x = np.load(d / f'{n}.npy')[: len(act)][act].astype(np.float64)
            v[0] += x.sum(0)
            v[1] += np.square(x).sum(0)
            v[2] += len(x)
    stats = {}
    for n, (s1, s2, c) in acc.items():
        if c < 2:
            raise SystemExit('the vocals look silent')
        stats[n + '_mean'] = (s1 / c).astype(np.float32)
        stats[n + '_std'] = np.sqrt(np.maximum(s2 / c - (s1 / c) ** 2, 1e-8)).astype(np.float32)
    np.savez(out / 'stats.npz', **stats)
    (out / 'index.json').write_text(json.dumps(index))
    print(f'{len(index)} chunks, {len({m["song"] for m in index})} songs, {secs / 3600:.2f} h in {out}')


# ---- data

def load_index(caches):
    index = []
    for c in caches.split(','):
        for m in json.loads((Path(c) / 'index.json').read_text()):
            index.append({**m, 'dir': str(Path(c) / 'chunks' / m['key'])})
    return index


def split(index, share, match):
    """Whole songs (folders) held out, chosen by the hash of their name so that adding songs does not reshuffle the rest."""
    songs = sorted({m['song'] for m in index}, key=lambda s: hashlib.sha1(s.encode()).hexdigest())
    val = {s for s in songs if any(k in s for k in match.split(','))} if match else set(songs[: max(1, round(len(songs) * share))])
    if not val or len(val) == len(songs):
        raise SystemExit(f'{len(songs)} songs, {len(val)} held out: need at least one of each')
    return [m for m in index if m['song'] not in val], [m for m in index if m['song'] in val]


def load_chunk(m, start=0, frames=None):
    """A stretch of a chunk from 50 fps frame `start`: the 16 kHz vocal, the encoder's outputs, curves and the 100 fps indices of that stretch."""
    frames = frames or m['frames'] - start
    d = Path(m['dir'])
    r = lambda n: np.load(d / f'{n}.npy', mmap_mode='r')
    n16 = m['samples'] - start * 320 if start + frames >= m['frames'] else frames * 320 + 80
    wave = np.array(r('wave')[start * 320: start * 320 + n16], np.float32) * (m['peak'] / 32767)
    idx, curves = r('idx'), r('curves')
    t = slice(2 * start, len(idx) if start + frames >= m['frames'] else 2 * (start + frames))
    return {'wave': wave, 'gain': np.float32(0.9 / (m['peak'] + 1e-6)), 'units': np.array(r('units')[start: start + frames], np.float32),
            'boundary': np.array(r('boundary')[start: start + frames], np.float32), 'curves': np.array(curves[:, t]),
            'idx': np.clip(np.array(idx[t], np.int64) - start, 0, frames - 1)}


class Crops(torch.utils.data.IterableDataset):
    def __init__(self, index, seconds, seed, bleed=None):
        self.frames = int(seconds * 50)
        self.index = [m for m in index if m['frames'] > self.frames + 1]
        if not self.index:
            raise SystemExit(f'no chunk is longer than --crop {seconds}')
        self.seed = seed
        self.bleed = [str(p) for p in sorted(Path(bleed).rglob('*')) if p.suffix.lower() in EXTS] if bleed else []

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed * 1009 + (w.id if w else 0))
        while True:
            for _ in range(4):  # mostly singing, some silence
                m = rng.choice(self.index)
                s = rng.randrange(m['frames'] - self.frames)
                if np.load(Path(m['dir']) / 'active.npy', mmap_mode='r')[s: s + self.frames].mean() > 0.3:
                    break
            x = load_chunk(m, s, self.frames)
            x['noisy'] = self.augment(x['wave'], rng)
            yield x

    def augment(self, w, rng):
        """What the student hears; what it has to say stays the clean vocal's."""
        w = w.copy()
        level = np.sqrt(np.square(w).mean()) + 1e-5
        if self.bleed and rng.random() < 0.5:
            import soundfile as sf
            import torchaudio
            p = rng.choice(self.bleed)
            i = sf.info(p)
            n = int(len(w) * i.samplerate / SR) + 1
            b = sf.read(p, start=rng.randrange(max(1, i.frames - n)), frames=n, dtype='float32', always_2d=True)[0].mean(1)
            b = torchaudio.functional.resample(torch.from_numpy(b), i.samplerate, SR).numpy()[: len(w)]
            w[: len(b)] += b * level / (np.sqrt(np.square(b).mean()) + 1e-5) * 10 ** (-rng.uniform(10, 35) / 20)
        if rng.random() < 0.5:
            g = np.random.default_rng(rng.getrandbits(32))
            w += g.standard_normal(len(w), np.float32) * level * 10 ** (-rng.uniform(20, 50) / 20)
        return (w * 10 ** (rng.uniform(-9, 6) / 20)).astype(np.float32)


def span_mask(B, T, share, device):
    """Random spans of up to 10 frames hidden from the student, about `share` of all frames."""
    if share <= 0:
        return None
    m = torch.zeros(B, T, dtype=torch.bool)
    for b in range(B):
        while m[b].float().mean() < share:
            s = random.randrange(T)
            m[b, s: s + random.randint(1, 10)] = True
    return m.to(device)


# ---- the heads, and what is compared behind them

def load_heads(models, target, device):
    from onnx_torch import OnnxHead
    names = ['boundary'] if target == 'boundary' else ['base', 'combined', 'boundary']
    return {n: OnnxHead(str(Path(models) / HEADS[n])).eval().to(device) for n in names}


def run_heads(heads, units, boundary, x):
    """Outputs of the heads in fp32, batched: {'phones', 'edge', 'phones2', 'edge2', 'cvnt', 'bound', 'embed'}"""
    out = {}
    if 'base' in heads:
        up = units.float().gather(1, x['idx'][..., None].expand(-1, -1, units.shape[-1])).transpose(1, 2)
        for n, k in (('base', ''), ('combined', '2')):
            r = dict(zip(heads[n].outputs, heads[n](up, x['curves'])))
            out['phones' + k], out['edge' + k] = r['ph_frame_logits'], r['ph_edge_logits']
            if 'cvnt_logits' in r:
                out['cvnt' + k] = r['cvnt_logits']
    f = heads['boundary'](boundary.float(), x['wave'] * x['gain'][:, None])[0]
    out['bound'], out['embed'] = f[..., -1], f[..., :-1]
    return out


def head_loss(s, t):
    loss = {}
    for k in t:
        if k.startswith(('phones', 'cvnt')):
            p = t[k].softmax(1)
            loss[k] = (p * (t[k].log_softmax(1) - s[k].log_softmax(1))).sum(1).mean()
        elif k == 'embed':
            loss[k] = F.mse_loss(s[k], t[k]) / t[k].var().clamp(min=1e-4)
        else:
            q = t[k].sigmoid()
            loss[k] = (F.binary_cross_entropy_with_logits(s[k], q) - F.binary_cross_entropy_with_logits(t[k], q)) * 4
    return loss


def feature_loss(p, t, mean, std):
    p, t = (p.float() - mean) / std, (t - mean) / std
    d = (p[:, 1:] - p[:, :-1]) - (t[:, 1:] - t[:, :-1])
    return F.smooth_l1_loss(p, t) + 0.5 * (1 - F.cosine_similarity(p, t, dim=-1)).mean() + 0.5 * F.smooth_l1_loss(d, torch.zeros_like(d))


def peaks(x, floor=0.0):
    return np.flatnonzero((x[1:-1] >= x[:-2]) & (x[1:-1] > x[2:]) & (x[1:-1] > floor)) + 1


def f1(ref, got, tol):
    hit = lambda a, b: sum(len(b) > 0 and np.abs(b - i).min() <= tol for i in a)
    return hit(ref, got), len(ref), hit(got, ref), len(got)


class Score:
    """Agreement with the big encoder behind the real heads, summed over chunks. 100 fps frames, so 1 frame is 10 ms."""

    def __init__(self):
        self.c = {}

    def add(self, s, t, active):
        act = np.repeat(active, 2)
        for k in t:
            a, b = t[k][0].float().cpu().numpy(), s[k][0].float().cpu().numpy()
            if k.startswith('phones'):
                n = min(a.shape[-1], len(act))
                self.up(k, [(a[:, :n].argmax(0) == b[:, :n].argmax(0))[act[:n]].sum(), act[:n].sum()])
            elif k.startswith('edge') or k == 'bound':
                self.up(k, f1(peaks(a), peaks(b), 1 if k == 'bound' else 2))
            elif k == 'embed':
                cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
                self.up(k, [cos.sum(), len(cos)])

    def up(self, k, v):
        self.c[k] = self.c.get(k, 0) + np.array(v, float)

    def result(self):
        r = {}
        for k, v in self.c.items():
            if len(v) == 2:
                r[k] = v[0] / max(v[1], 1)
            else:
                rec, pre = v[0] / max(v[1], 1), v[2] / max(v[3], 1)
                r[k] = 2 * rec * pre / max(rec + pre, 1e-9)
        r['score'] = float(np.mean([r[k] for k in r if k != 'cvnt']))
        return {k: round(float(v), 4) for k, v in r.items()}


NAMES = {'phones': 'phone label same (base)', 'phones2': 'phone label same (combined)', 'edge': 'phone edges within 20 ms, F1 (base)',
         'edge2': 'phone edges within 20 ms, F1 (combined)', 'bound': 'boundary peaks within 10 ms, F1', 'embed': 'boundary embedding cosine', 'score': 'mean of the above'}


@torch.no_grad()
def evaluate(run, index, heads, device):
    """run(meta, batch) -> (units or None, boundary), (1, T, 768) each, on whole chunks as the app cuts them."""
    score = Score()
    for m in index:
        x = {k: torch.as_tensor(v, device=device)[None] for k, v in load_chunk(m).items()}
        u, b = run(m, x)
        score.add(run_heads(heads, u, b, x), run_heads(heads, x['units'], x['boundary'], x), np.load(Path(m['dir']) / 'active.npy'))
    return score.result()


def pick(index, n):
    return index if not n or len(index) <= n else [index[i] for i in np.linspace(0, len(index) - 1, n).astype(int)]


def student_runner(model):
    def run(m, x):
        return model(x['wave'])
    return run


# ---- training

def init_outputs(model, stats):
    """Output layers of a mel student start at the targets' mean and spread, so that training is about what varies."""
    with torch.no_grad():
        for n, layer in (('units', model.to_units), ('boundary', model.to_boundary)):
            layer.weight.mul_(stats[n + '_std'].cpu()[:, None])
            layer.bias.copy_(stats[n + '_mean'].cpu())


def save(path, obj):
    torch.save(obj, str(path) + '.tmp')
    os.replace(str(path) + '.tmp', path)


def cmd_train(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device
    index = load_index(a.cache)
    train, val = split(index, a.val_share, a.val_match)
    val = pick(val, a.val_chunks)
    stats = {k: torch.from_numpy(v).to(dev) for k, v in np.load(Path(a.cache.split(',')[0]) / 'stats.npz').items()}
    config = {'student': a.student, 'size': a.size, 'keep': [int(k) for k in a.keep.split(',')], 'target': a.target}
    last = out / 'last.pt'
    ck = torch.load(last, map_location='cpu', weights_only=True) if last.exists() else None
    if ck and ck['config'] != config:
        raise SystemExit(f'{last} is a run with {ck["config"]}: choose another --out')
    torch.manual_seed(a.seed)
    random.seed(a.seed + (ck['step'] if ck else 0))
    model = build(config)
    if not ck:
        if a.init:
            model.load_state_dict(torch.load(a.init, map_location='cpu', weights_only=True)['model'])
        elif a.student == 'layers':
            if not a.hubert:
                raise SystemExit('--student layers starts from chinese-hubert-base: give its pytorch_model.bin with --hubert')
            model.load_hubert(a.hubert)
        else:
            init_outputs(model, stats)
    model.to(dev)
    decay = [p for p in model.parameters() if p.dim() > 1]
    plain = [p for p in model.parameters() if p.dim() <= 1]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.01}, {'params': plain, 'weight_decay': 0.0}], lr=a.lr, betas=(0.9, 0.98))
    ema = build(config).to(dev).eval()
    ema.load_state_dict(model.state_dict())
    step, best = 0, -1.0
    if ck:
        model.load_state_dict(ck['train'])
        ema.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        step, best = ck['step'], ck['best']
    heads = load_heads(a.models, a.target, dev)
    for h in heads.values():
        h.requires_grad_(False)
    print(f'{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters; {len(train)} chunks to train on, {len(val)} held out; from step {step}', flush=True)
    data = torch.utils.data.DataLoader(Crops(train, a.crop, a.seed * 7919 + step, a.bleed), batch_size=a.batch, num_workers=a.workers, pin_memory=dev == 'cuda')
    amp = torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda' and not a.fp32)
    sums, t0, it = {}, time.time(), iter(data)
    model.train()
    while step < a.steps:
        lr = a.lr * min(1, (step + 1) / a.warmup) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups:
            g['lr'] = lr
        x = {k: v.to(dev, non_blocking=True) for k, v in next(it).items()}
        with amp:
            u, b = model(x['noisy'], span_mask(len(x['wave']), x['units'].shape[1], a.mask, dev))
        loss = {'f_boundary': feature_loss(b, x['boundary'], stats['boundary_mean'], stats['boundary_std'])}
        if a.target == 'both':
            loss['f_units'] = feature_loss(u, x['units'], stats['units_mean'], stats['units_std'])
        total = sum(loss.values())
        if a.head_weight > 0 and step >= a.head_from:
            with torch.no_grad():
                t = run_heads(heads, x['units'], x['boundary'], x)
            behind = head_loss(run_heads(heads, u, b, x), t)
            total = total + a.head_weight * sum(behind.values())
            loss.update(behind)
        opt.zero_grad(set_to_none=True)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(norm):
            opt.step()
        else:
            print(f'step {step}: gradient not finite, skipped', flush=True)
        step += 1
        with torch.no_grad():
            k = min(a.ema, (1 + step) / (10 + step))
            for p, q in zip(ema.parameters(), model.parameters()):
                p.lerp_(q, 1 - k)
        for n, v in loss.items():
            sums.setdefault(n, []).append(v.detach())
        if step % a.log_every == 0:
            print(f'step {step} lr {lr:.1e} ' + ' '.join(f'{n} {torch.stack(v).mean().item():.3f}' for n, v in sums.items()) + f' | {(time.time() - t0) / a.log_every:.2f} s/step', flush=True)
            sums, t0 = {}, time.time()
        if step % a.eval_every == 0 or step == a.steps:
            r = evaluate(student_runner(ema), val, heads, dev)
            better = r['score'] > best
            best = max(best, r['score'])
            state = {'config': config, 'model': ema.state_dict(), 'step': step, 'result': r}
            save(last, {**state, 'train': model.state_dict(), 'opt': opt.state_dict(), 'best': best})
            if better:
                save(out / 'best.pt', state)
            with open(out / 'log.jsonl', 'a') as f:
                f.write(json.dumps({'step': step, **r}) + '\n')
            print(f'step {step} held-out songs: ' + ' '.join(f'{k} {v:.3f}' for k, v in r.items()) + (' (best)' if better else ''), flush=True)
            t0 = time.time()


def load_student(path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    model = build(ck['config'])
    model.load_state_dict(ck['model'])
    return model.eval(), ck


def cmd_eval(a):
    _, val = split(load_index(a.cache), a.val_share, a.val_match)
    val = pick(val, a.val_chunks)
    if a.model.endswith('.onnx'):
        s, target = session(a.model, a.device), a.target

        def run(m, x):
            u, b = s.run(['encoder/units_aligned', 'encoder/boundary'], {'waveform': read_audio(m['pieces'])[None]})
            # back from 100 to 50 fps: every 50 fps frame is one of the two 100 fps frames around it
            at = np.searchsorted(x['idx'][0].cpu().numpy(), np.arange(b.shape[1]))
            return torch.from_numpy(u[:, :, np.minimum(at, u.shape[2] - 1)]).transpose(1, 2).to(a.device), torch.from_numpy(b).to(a.device)
    else:
        model, ck = load_student(a.model)
        target, run = ck['config']['target'], student_runner(model.to(a.device))
    r = evaluate(run, val, load_heads(a.models, target, a.device), a.device)
    print(f'{a.model}: {len(val)} chunks of {len({m["song"] for m in val})} held-out songs, agreement with the cached encoder')
    for k, v in r.items():
        if k in NAMES:
            print(f'  {NAMES[k]:42} {v * 100 if k != "embed" else v:.3g}')


# ---- export

class TwoOutputs(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, wave):
        return self.m(wave)


def student_onnx(model, opset):
    import io
    import onnx
    f = io.BytesIO()
    torch.onnx.export(TwoOutputs(model).eval(), (torch.randn(1, SR * 3 + 7),), f, input_names=['student/wave'], output_names=['student/units', 'student/boundary'],
                      dynamic_axes={'student/wave': {1: 'n'}, 'student/units': {1: 't'}, 'student/boundary': {1: 't'}}, opset_version=opset, dynamo=False)
    return onnx.load_from_string(f.getvalue())


def unfold_half(graph):
    """Weights stored as float16 behind a Cast, back to float32."""
    from onnx import numpy_helper as nh
    ini = {i.name: i for i in graph.initializer}
    keep = []
    for n in graph.node:
        if n.op_type == 'Cast' and n.input[0] in ini and ini[n.input[0]].data_type == 10:
            graph.initializer.append(nh.from_array(nh.to_array(ini[n.input[0]]).astype(np.float32), n.output[0]))
        else:
            keep.append(n)
    del graph.node[:]
    graph.node.extend(keep)


def prune(graph):
    need, keep = {o.name for o in graph.output}, []
    for n in reversed(graph.node):
        if need & set(n.output):
            keep.append(n)
            need |= set(n.input)
    del graph.node[:]
    graph.node.extend(reversed(keep))
    ini = [i for i in graph.initializer if i.name in need]
    del graph.initializer[:]
    graph.initializer.extend(ini)


def compress(m, weights):
    import onnx
    from onnx import numpy_helper as nh
    if weights == 'int8':
        import logging
        logging.disable(logging.INFO)  # it prints a line per node
        from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
        algo = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, bits=8, op_types_to_quantize=('MatMul',))
        q = MatMulNBitsQuantizer(m, block_size=32, is_symmetric=True, op_types_to_quantize=('MatMul',), algo_config=algo)
        q.process()
        m = q.model.model
    if weights != 'fp32':  # what is left (convolutions) as float16
        casts = []
        for i in list(m.graph.initializer):
            if i.data_type == 1 and int(np.prod(i.dims)) > 1000:
                m.graph.initializer.remove(i)
                m.graph.initializer.append(nh.from_array(nh.to_array(i).astype(np.float16), i.name + '_half'))
                casts.append(onnx.helper.make_node('Cast', [i.name + '_half'], [i.name], to=1))
        nodes = list(m.graph.node)
        del m.graph.node[:]
        m.graph.node.extend(casts + nodes)
    return m


def cmd_export(a):
    import onnx
    model, ck = load_student(a.ckpt)
    target = ck['config']['target']
    m = onnx.load(str(a.encoder))
    wave, _, last, _ = cut_points(m.graph)
    unfold_half(m.graph)
    s = student_onnx(model, next(o.version for o in m.opset_import if o.domain == ''))
    onnx_names = {n for x in s.graph.node for n in [*x.input, *x.output]} | {i.name for i in s.graph.initializer}
    ren = {n: n if n.startswith('student/') else 'student/' + n for n in onnx_names if n}
    ren['student/wave'] = 'student/wave2d'
    replaces = {'student/boundary': 'encoder/boundary'}
    if target == 'both':
        replaces['student/units'] = last
    ren.update(replaces)
    for n in s.graph.node:
        n.name = 'student/' + n.name
        n.input[:] = [ren.get(x, x) for x in n.input]
        n.output[:] = [ren.get(x, x) for x in n.output]
    for i in s.graph.initializer:
        i.name = ren.get(i.name, i.name)
    for n in m.graph.node:  # the replaced outputs leave the old encoder
        n.output[:] = [x + '/replaced' if x in replaces.values() else x for x in n.output]
    # the 16 kHz vocal, flat or not, as (1, samples)
    shape = onnx.numpy_helper.from_array(np.array([1, -1], np.int64), 'student/wave_shape')
    glue = onnx.helper.make_node('Reshape', [wave, shape.name], ['student/wave2d'], name='student/wave2d')
    at = 1 + next(k for k, n in enumerate(m.graph.node) if wave in n.output)
    nodes = list(m.graph.node)
    del m.graph.node[:]
    m.graph.node.extend(nodes[:at] + [glue] + list(s.graph.node) + nodes[at:])
    m.graph.initializer.extend([shape, *s.graph.initializer])
    del m.graph.value_info[:]
    prune(m.graph)
    m = compress(m, a.weights)
    onnx.checker.check_model(m)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(out))
    print(f'{out}: {out.stat().st_size / 1e6:.1f} MB (the encoder it replaces: {Path(a.encoder).stat().st_size / 1e6:.1f} MB)')
    if target == 'boundary':
        print('this checkpoint only learned the boundary head\'s input, so the old encoder is still inside for the two phone heads: for testing, not smaller')
    # the file against the checkpoint, on lengths it was not traced with
    t, (w_name, _, last_name, _) = teacher_session(a.encoder, 'cpu')
    e = session(out, 'cpu')
    for sec in (1.0, 7.33, 30.0):
        x = np.random.default_rng(0).standard_normal((1, int(sec * AUDIO_SR)), np.float32) * 0.05
        x *= np.sin(np.arange(x.shape[1]) / AUDIO_SR * 5) ** 2
        ou, oc, ob = t.run(['encoder/units_aligned', 'encoder/curves', 'encoder/boundary'], {'waveform': x})
        nu, nc, nb = e.run(['encoder/units_aligned', 'encoder/curves', 'encoder/boundary'], {'waveform': x})
        w, idx = t.run([w_name, teacher_index_name(a.encoder)], {'waveform': x})
        with torch.no_grad():
            pu, pb = (v.numpy() for v in model(torch.from_numpy(w.reshape(1, -1))))
        want = pu[:, idx[0, :, 0]].transpose(0, 2, 1) if target == 'both' else ou
        if nu.shape != ou.shape or nb.shape != ob.shape or not np.array_equal(nc, oc):
            raise SystemExit(f'{sec} s: shapes or curves differ from the encoder: {nu.shape} {nb.shape}, {ou.shape} {ob.shape}')
        rel = lambda p, q: float(np.sqrt(np.square(p - q).mean() / np.square(q).mean()))
        du, db = rel(nu, want), rel(nb, pb)
        print(f'  {sec:5.2f} s: shapes as before, difference from the checkpoint {du:.1e} (units) {db:.1e} (boundary)')
        if max(du, db) > (0.05 if a.weights == 'int8' else 0.01):
            raise SystemExit('the exported file does not match the checkpoint')


def teacher_index_name(path):
    import onnx
    return cut_points(onnx.load(str(path), load_external_data=False).graph)[3]


def cmd_check(a):
    s, _ = teacher_session(a.encoder, 'cpu')
    x = np.random.default_rng(0).standard_normal((1, 4 * AUDIO_SR), np.float32) * 0.05
    units, curves, boundary = s.run(['encoder/units_aligned', 'encoder/curves', 'encoder/boundary'], {'waveform': x})
    wave = x[:, : 4 * SR]
    for n, h in load_heads(a.models, 'both', 'cpu').items():
        feed = (boundary, wave) if n == 'boundary' else (units, curves)
        ref = session(Path(a.models) / HEADS[n], 'cpu').run(h.outputs, dict(zip(h.inputs, feed)))
        with torch.no_grad():
            got = h(*map(torch.from_numpy, feed))
        d = max(float(np.abs(r - g.numpy()).max()) for r, g in zip(ref, got))
        print(f'{n}: largest difference from onnxruntime {d:.1e}')
        if d > 1e-2:
            raise SystemExit('the PyTorch copy of this head is off')


def main():
    p = argparse.ArgumentParser(description='Distil the shared speech encoder into a small one. See README.md.')
    sub = p.add_subparsers(dest='cmd', required=True)

    def add(name, run):
        q = sub.add_parser(name)
        q.set_defaults(run=run)
        q.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
        q.add_argument('--models', default=str(MODELS), help='the models folder of a checkout with the shared encoder and heads')
        q.add_argument('--encoder', default=None, help='the big encoder (default: hubert-base/encoder.onnx in --models)')
        return q

    def held_out(q, chunks):
        q.add_argument('--val-share', type=float, default=0.05, help='share of songs held out')
        q.add_argument('--val-match', default='', help='hold out songs whose folder contains one of these instead, comma-separated')
        q.add_argument('--val-chunks', type=int, default=chunks, help='at most this many held-out chunks, 0 for all')

    add('check', cmd_check)
    q = add('cache', cmd_cache)
    q.add_argument('vocals', help='folder of vocals (any sample rate, searched recursively)')
    q.add_argument('out')
    q.add_argument('--hours', type=float, default=0, help='stop after about this much audio, taken at random')
    q = add('train', cmd_train)
    q.add_argument('--cache', required=True, help='cache folder, or several with commas')
    q.add_argument('--out', required=True)
    q.add_argument('--target', choices=['both', 'boundary'], default='both', help='both: replaces the encoder. boundary: only the boundary head\'s input')
    q.add_argument('--student', choices=['conformer', 'multirate', 'layers'], default='conformer')
    q.add_argument('--size', choices=['xs', 's', 'm', 'l'], default='m', help='conformer and multirate: 2, 5, 9 or 23M parameters')
    q.add_argument('--keep', default='0,1,3,5,7,9,11', help='layers: which of the 12 transformer layers stay')
    q.add_argument('--hubert', help='layers: pytorch_model.bin of TencentGameMate/chinese-hubert-base')
    q.add_argument('--init', help='start from the weights of this checkpoint')
    q.add_argument('--steps', type=int, default=60000)
    q.add_argument('--batch', type=int, default=16)
    q.add_argument('--crop', type=float, default=12.0, help='seconds')
    q.add_argument('--lr', type=float, default=None, help='default 5e-4, or 5e-5 for --student layers')
    q.add_argument('--warmup', type=int, default=1000)
    q.add_argument('--mask', type=float, default=0.15, help='share of frames hidden from the student')
    q.add_argument('--bleed', help='folder of instrumentals mixed in quietly, for the student only')
    q.add_argument('--head-weight', type=float, default=0.5, help='weight of the loss behind the heads, 0 for features only')
    q.add_argument('--head-from', type=int, default=2000, help='step from which that loss counts')
    q.add_argument('--ema', type=float, default=0.999)
    q.add_argument('--eval-every', type=int, default=2000)
    q.add_argument('--log-every', type=int, default=100)
    q.add_argument('--workers', type=int, default=4)
    q.add_argument('--seed', type=int, default=0)
    q.add_argument('--fp32', action='store_true', help='no bfloat16')
    held_out(q, 100)
    q = add('eval', cmd_eval)
    q.add_argument('model', help='a checkpoint, or an encoder.onnx (the one being replaced, or any exported one)')
    q.add_argument('--cache', required=True)
    q.add_argument('--target', choices=['both', 'boundary'], default='both', help='for .onnx files')
    held_out(q, 0)
    q = add('export', cmd_export)
    q.add_argument('ckpt')
    q.add_argument('out')
    q.add_argument('--weights', choices=['int8', 'fp16', 'fp32'], default='fp16')
    a = p.parse_args()
    a.encoder = a.encoder or str(Path(a.models) / 'hubert-base/encoder.onnx')
    if a.cmd == 'train' and a.lr is None:
        a.lr = 5e-5 if a.student == 'layers' else 5e-4
    a.run(a)


if __name__ == '__main__':
    main()
