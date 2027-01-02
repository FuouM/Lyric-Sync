# Stitches a small pretrained speech encoder to the aligner and boundary heads. Both stay frozen; only a small connector between them is trained,
# to give what the shared encoder (models/hubert-base/encoder.onnx) would have given. It needs vocals, no lyrics or labels. The result has the
# inputs and outputs of the shared encoder and replaces it. The small encoder (front) is one of
#   models/lyrics-draft/encoder.onnx   TinyASR en-es-it-pt; the result also has its "encoder/words", so one file can serve the lyrics draft too
#   models/lyrics-draft-ja/encoder.onnx   the same with TinyASR ja
#   a folder with openai/whisper-tiny  (config.json, model.safetensors), 8M parameters, multilingual
# The models are part of the evidence fingerprint, so songs are prepared anew after a swap.
# needs: numpy, onnx, onnxruntime, torch, soundfile, scipy; transformers and torchaudio for Whisper
# usage: python stitch_encoder.py <hubert-base/encoder.onnx> <front> <folder of vocals> <out.onnx> [--hours 5] [--steps 1200]
import argparse
import random
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import TensorProto, compose, helper, numpy_helper
from scipy.signal import resample_poly

SR = 44100
CHUNK, HOP = 30 * SR, 28 * SR  # as the app runs the encoder (src/evidence/hubert.ts)
LAST = "encoder//hubert/encoder/layers.11/final_layer_norm/LayerNormalization_output_0"
BOUNDARY = "encoder/boundary"
TAPS = ["/encoder/encoders.0/layers.1/bypass/Add_output_0"] + ["/encoder/encoders.%d/out_combiner/Add_output_0" % i for i in range(1, 6)]  # (T, 1, d), 50 fps
TAPS_JA = ["/encoder/encoders.%d/Add_%d_output_0" % k for k in ((0, 3), (1, 4), (2, 12), (3, 4))]  # its stacks run at 50, 25, 12.5 and 25 fps
RATES_JA = [1, 2, 4, 2]
WAVE16 = "encoder//resampler/resampler/Reshape_4_output_0"  # the shared encoder's own 16 kHz signal (1, samples)
D = 768
CROP = 200  # frames, 4 s


def chunks(folder, hours, seed=0):
    files = sorted(f for f in Path(folder).rglob("*") if f.suffix.lower() in (".wav", ".flac", ".ogg", ".mp3"))
    random.Random(seed).shuffle(files)
    left = hours * 3600 * SR
    for k, f in enumerate(files):
        if left <= 0:
            return
        x, sr = sf.read(f, dtype="float32", always_2d=True)
        x = x.mean(1)
        if sr != SR:
            g = np.gcd(sr, SR)
            x = resample_poly(x, SR // g, sr // g).astype(np.float32)
        left -= len(x)
        for a in range(0, max(1, len(x) - SR), HOP):
            yield k, x[a: a + CHUNK]


class WhisperFront(nn.Module):
    """16 kHz signal (1, samples), up to 30 s -> the input and output of each of Whisper's encoder layers, side by side (1, T, 5 x 384)."""

    def __init__(self, folder):
        super().__init__()
        import torchaudio
        from transformers import WhisperModel
        self.net = WhisperModel.from_pretrained(folder, attn_implementation="eager").encoder.eval().requires_grad_(False)
        window, t = torch.hann_window(400), torch.arange(400)
        angle = 2 * torch.pi * torch.arange(201)[:, None] * t / 400
        self.register_buffer("waves", torch.cat([angle.cos() * window, -angle.sin() * window])[:, None])
        self.register_buffer("mel", torchaudio.functional.melscale_fbanks(201, 0.0, 8000.0, 80, 16000, norm="slaney", mel_scale="slaney").T)

    def forward(self, wave):
        x = F.conv1d(F.pad(wave[:, None], (200, 200), mode="reflect"), self.waves, stride=160)[:, :, :-1]
        re, im = x.split(201, 1)
        m = (self.mel @ (re * re + im * im)).clamp_min(1e-10).log() / 2.302585093
        m = (torch.maximum(m, m.max() - 8) + 4) / 4
        h = F.gelu(self.net.conv2(F.gelu(self.net.conv1(m)))).transpose(1, 2)
        h = h + self.net.embed_positions.weight[: h.shape[1]]
        taps = [h]
        for layer in self.net.layers:
            h = layer(h, None, None)
            h = h[0] if isinstance(h, tuple) else h
            taps.append(h)
        return torch.cat(taps, -1)


def whisper_onnx(folder, out):
    """Exports the front, for the tool and for the result."""
    path = Path(out).with_suffix(".front.onnx")
    torch.onnx.export(WhisperFront(folder).eval(), (torch.randn(1, 80000) * 0.01,), str(path), input_names=["wave16"], output_names=["taps"],
                      dynamic_axes={"wave16": {1: "samples"}, "taps": {1: "t"}}, opset_version=17, dynamo=False)
    return path


def session(path, extra, device):
    m = onnx.load(path)
    m.graph.output.extend(helper.make_tensor_value_info(n, TensorProto.FLOAT, None) for n in extra)
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.log_severity_level = 6, 3
    return ort.InferenceSession(m.SerializeToString(), o, providers=["CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"])


def taps_of(front):
    """The names of a TinyASR front's stacks, and how many 50 fps frames each of their frames lasts."""
    names = {o for n in onnx.load(front).graph.node for o in n.output}
    taps, rates = (TAPS, [1] * len(TAPS)) if TAPS[0] in names else (TAPS_JA, RATES_JA)
    assert set(taps) <= names, front
    return taps, rates


def listen(big, front, vocals, hours, device, front_device):
    """[(song, front's frames, the shared encoder's frames)] of every chunk, on the shared encoder's frames."""
    whisper = front.name.endswith(".front.onnx")
    names, rates = ([], []) if whisper else taps_of(front)
    b, f, out = session(big, [LAST, WAVE16], device), session(front, names, front_device), []
    for k, x in chunks(vocals, hours):
        last, mix, wave = (o[0] for o in b.run([LAST, BOUNDARY, WAVE16], {"waveform": x[None]}))
        if whisper:
            taps = f.run(["taps"], {"wave16": wave[None]})[0][0]
        else:
            stacks = f.run(names, {"waveform": x[None]})
            taps = np.concatenate([o[np.arange(len(stacks[0])) // r, 0] for o, r in zip(stacks, rates)], 1)
        n = len(last)
        taps = np.concatenate([taps, taps[-1:], taps[-1:]])[:n]
        out.append((k, torch.from_numpy(taps.astype(np.float16)), torch.from_numpy(np.concatenate([last, mix[:n]], 1).astype(np.float16))))
    return out


class Block(nn.Module):
    def __init__(self, d, k=9):
        super().__init__()
        self.conv = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.norm = nn.LayerNorm(d)
        self.up, self.down, self.drop = nn.Linear(d, 3 * d), nn.Linear(3 * d, d), nn.Dropout(0.1)

    def forward(self, x):
        y = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return x + self.down(self.drop(F.gelu(self.up(self.norm(y)))))


class Connector(nn.Module):
    """A linear map that is solved for, plus three small convolution blocks that are trained from there."""

    def __init__(self, x, y, d=384):
        super().__init__()
        # x and y stay in float16; sums go over pieces of them
        n, moments = len(x), {}
        for name, z in (("x", x), ("y", y)):
            mean = sum(p.double().sum(0) for p in z.split(8192)) / n
            var = sum((p.double() - mean).square().sum(0) for p in z.split(8192)) / (n - 1)
            moments[name] = (mean.float(), var.sqrt().float() + 1e-4)
            self.register_buffer(name + "_mean", moments[name][0])
            self.register_buffer(name + "_std", moments[name][1])
        self.drop, self.inp = nn.Dropout(0.1), nn.Linear(x.shape[1], d)
        self.blocks = nn.Sequential(*(Block(d) for _ in range(3)))
        self.norm, self.out, self.skip = nn.LayerNorm(d), nn.Linear(d, y.shape[1]), nn.Linear(x.shape[1], y.shape[1])
        gram, cross = 0, 0
        for p, q in zip(x.split(8192), y.split(8192)):
            a, b = (p.float() - self.x_mean) / self.x_std, (q.float() - self.y_mean) / self.y_std
            gram, cross = gram + a.T @ a / n, cross + a.T @ b / n
        with torch.no_grad():
            self.skip.weight.copy_(torch.linalg.solve(gram + 0.1 * gram.diagonal().mean() * torch.eye(len(gram), device=x.device), cross).T)
            self.skip.bias.zero_()
            self.out.weight.mul_(0.01)
            self.out.bias.zero_()

    def scaled(self, x):
        return self.skip(x) + self.out(self.norm(self.blocks(self.inp(self.drop(x)))))

    def forward(self, x):
        return self.scaled((x - self.x_mean) / self.x_std) * self.y_std + self.y_mean


def explained(net, held, dev):
    mean = sum(y.double().sum(0) for *_, y in held) / sum(len(y) for *_, y in held)
    left, whole = torch.zeros(2 * D, dtype=torch.float64), torch.zeros(2 * D, dtype=torch.float64)
    for _, x, y in held:
        y = y.double()
        left += (net(x[None].to(dev).float())[0].cpu().double() - y).square().sum(0)
        whole += (y - mean).square().sum(0)
    return ["%.3f" % (1 - left[s].sum() / whole[s].sum()) for s in (slice(0, D), slice(D, None))]


def train(data, steps, hold, dev):
    every = round(1 / hold) if hold else 0
    held = [c for c in data if every and c[0] % every == every - 1]
    kept = [c for c in data if not (every and c[0] % every == every - 1)]
    data.clear()
    x, y = (torch.empty(sum(len(c[1]) for c in kept), kept[0][i].shape[1], dtype=torch.float16, device=dev) for i in (1, 2))
    at = 0
    while kept:  # one by one, so that the frames are never in memory twice
        _, a, b = kept.pop()
        x[at: at + len(a)], y[at: at + len(a)] = a.to(dev), b.to(dev)
        at += len(a)
    print("training on %.0f min, %.0f min held out" % (len(x) / 3000, sum(len(c[1]) for c in held) / 3000), flush=True)
    net = Connector(x, y).to(dev)
    weight = (net.y_std / net.y_std.mean()).clamp(0.2, 5)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    cycle = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    for step in range(1, steps + 1):
        at = torch.randint(0, len(x) - CROP, (12,)).tolist()
        a, b = (torch.stack([z[i: i + CROP] for i in at]).float() for z in (x, y))
        a, b = (a - net.x_mean) / net.x_std, (b - net.y_mean) / net.y_std
        a = a.masked_fill((torch.rand(12, CROP // 10, 1, device=dev) < 0.1).repeat_interleave(10, 1), 0)
        loss = (((net.scaled(a) - b) * weight) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        cycle.step()
        if step % 200 == 0:
            print("%d loss %.3f %.0f s" % (step, loss.item(), time.time() - t0), flush=True)
        if held and step % 1000 == 0 and step < steps:
            net.eval()
            with torch.no_grad():
                print("  held-out songs: layer 12 %s, boundary mix %s" % tuple(explained(net, held, dev)), flush=True)
            net.train()
    net.eval()
    if held:
        with torch.no_grad():
            print("explained on held-out songs: layer 12 %s, boundary mix %s" % tuple(explained(net, held, dev)))
    return net.cpu()


def prune(m, outputs):
    """Keeps what `outputs` need."""
    need, kept = set(outputs), []
    for n in reversed(m.graph.node):
        if need & set(n.output):
            kept.append(n)
            need |= set(n.input)
    for field, values in (("node", kept[::-1]), ("initializer", [t for t in m.graph.initializer if t.name in need]),
                          ("value_info", [v for v in m.graph.value_info if v.name in need]), ("output", [o for o in m.graph.output if o.name in outputs])):
        values = [type(v).FromString(v.SerializeToString()) for v in values]
        m.graph.ClearField(field)
        getattr(m.graph, field).extend(values)


def shrink(m):
    """MatMul weights in 8 bits, a scale per block of 32, and the other large weights in float16 behind a cast, as the shared encoder has them."""
    from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
    algo = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, bits=8, op_types_to_quantize=('MatMul',))
    q = MatMulNBitsQuantizer(m, block_size=32, is_symmetric=True, op_types_to_quantize=('MatMul',), algo_config=algo)
    q.process()
    m, casts = q.model.model, []
    for t in m.graph.initializer:
        x = numpy_helper.to_array(t)
        if x.dtype == np.float32 and x.size > 4096:
            name = t.name
            t.CopyFrom(numpy_helper.from_array(x.astype(np.float16), name + "_f16"))
            casts.append(helper.make_node("Cast", [name + "_f16"], [name], to=TensorProto.FLOAT))
    for c in reversed(casts):
        m.graph.node.insert(0, c)
    return m


def fuse(big, front, net, out):
    tmp = Path(out).with_suffix(".connector.onnx")
    dim = len(net.x_mean)
    torch.onnx.export(net, (torch.zeros(1, 500, dim),), str(tmp), input_names=["x"], output_names=["y"], dynamic_axes={"x": {1: "t"}, "y": {1: "t"}}, opset_version=17, dynamo=False)
    connector = onnx.load(tmp)
    tmp.unlink()
    connector = shrink(connector)
    whisper = front.name.endswith(".front.onnx")
    connector = compose.add_prefix(connector, "stitch/")
    b = onnx.load(big)
    f = onnx.load(front)
    if whisper:
        f = shrink(f)
    f = compose.add_prefix(f, "front/", rename_inputs=False, rename_outputs=whisper)
    if whisper:
        for n in f.graph.node:
            for i, name in enumerate(n.input):
                if name == "wave16":
                    n.input[i] = WAVE16
    nodes = [n for n in b.graph.node if BOUNDARY not in n.output]
    for n in nodes:
        for i, name in enumerate(n.input):
            if name == LAST:
                n.input[i] = "stitch/last"
    def const(name, v):
        return numpy_helper.from_array(np.array(v, np.int64), "stitch/c_" + name)
    consts = [const("sizes", [D, D]), const("one", [1]), const("tail", [-1]), const("end", [2 ** 62]), const("zero", [0]), const("axis", [1]),
              const("up", [160]), const("down", [441]), const("round", [440]), const("field", [400]), const("hop", [320])]
    c = "stitch/c_"
    N = helper.make_node
    names, rates = ([], []) if whisper else taps_of(front)
    level = []  # the stacks with slower frames, each frame repeated up to 50 fps
    for i, (t, r) in enumerate(zip(names, rates)):
        if r > 1:
            consts.append(const("rate%d" % i, r))
            level += [N("Div", ["stitch/range", c + "rate%d" % i], ["stitch/i%d" % i]), N("Gather", ["front/" + t, "stitch/i%d" % i], ["stitch/tap%d" % i], axis=0)]
    if level:
        consts += [const("first", 0), const("step", 1)]
        level = [N("Shape", ["front/" + names[0]], ["stitch/long1"], start=0, end=1), N("Squeeze", ["stitch/long1"], ["stitch/long0"]),
                 N("Range", [c + "first", "stitch/long0", c + "step"], ["stitch/range"]), *level]
    # taps (T, 1, d) -> (1, T, sum of d), its last frame twice more, cut to the shared encoder's frame count
    joint = [N("Identity", ["front/taps"], ["stitch/all"])] if whisper else [
        *level,
        N("Concat", ["front/" + t if r == 1 else "stitch/tap%d" % i for i, (t, r) in enumerate(zip(names, rates))], ["stitch/taps"], axis=2),
        N("Transpose", ["stitch/taps"], ["stitch/all"], perm=[1, 0, 2]),
    ]
    joint += [
        N("Slice", ["stitch/all", c + "tail", c + "end", c + "axis"], ["stitch/tail"]),
        N("Concat", ["stitch/all", "stitch/tail", "stitch/tail"], ["stitch/long"], axis=1),
        N("Shape", ["waveform"], ["stitch/samples"], start=1, end=2),
        N("Mul", ["stitch/samples", c + "up"], ["stitch/n1"]),
        N("Add", ["stitch/n1", c + "round"], ["stitch/n2"]),
        N("Div", ["stitch/n2", c + "down"], ["stitch/n3"]),  # samples at 16 kHz, rounded up
        N("Sub", ["stitch/n3", c + "field"], ["stitch/n4"]),
        N("Div", ["stitch/n4", c + "hop"], ["stitch/n5"]),
        N("Add", ["stitch/n5", c + "one"], ["stitch/count"]),
        N("Slice", ["stitch/long", c + "zero", "stitch/count", c + "axis"], ["stitch/x"]),
    ]
    split = [N("Split", ["stitch/y", c + "sizes"], ["stitch/last", BOUNDARY], axis=-1)]
    before, need = [], {WAVE16} if whisper else set()
    for n in reversed(nodes):  # what makes the 16 kHz signal comes before the front
        if need & set(n.output):
            before.insert(0, n)
            need |= set(n.input)
    done = {id(n) for n in before}
    all_nodes = [*before, *f.graph.node, *joint, *connector.graph.node, *split, *(n for n in nodes if id(n) not in done)]
    inits = [*f.graph.initializer, *consts, *connector.graph.initializer, *b.graph.initializer]
    g = helper.make_graph(all_nodes, "stitched", b.graph.input, [*b.graph.output, *([] if whisper else f.graph.output)], inits)
    opsets = {}
    for m in (b, f, connector):
        for o in m.opset_import:
            opsets[o.domain] = max(opsets.get(o.domain, 0), o.version)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid(k, v) for k, v in opsets.items()], ir_version=max(b.ir_version, f.ir_version))
    m.functions.extend([*b.functions, *f.functions])
    prune(m, {o.name for o in g.output})
    onnx.save(m, out)
    if whisper:
        front.unlink()
    print("%s: %.0f MB" % (out, Path(out).stat().st_size / 1e6))


def check(big, out, x):
    a, b = (ort.InferenceSession(p, providers=["CPUExecutionProvider"]) for p in (big, out))
    names = [o.name for o in a.get_outputs()]
    for n in (CHUNK, 7 * SR + 123, 3 * SR + 7, SR):
        p, q = (dict(zip(names, s.run(names, {"waveform": x[None, :n]}))) for s in (a, b))
        assert all(p[k].shape == q[k].shape for k in names), {k: (p[k].shape, q[k].shape) for k in names}
    print("same shapes as the shared encoder at four lengths")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("encoder", "front", "vocals", "out"):
        ap.add_argument(name)
    ap.add_argument("--front-device", choices=("cuda", "cpu"), default="cuda", help="TinyASR en-es-it-pt is faster on the CPU")
    ap.add_argument("--hours", type=float, default=5)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--hold", type=float, default=0.2, help="share of songs kept out to measure the fit, 0 for none")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    front = whisper_onnx(args.front, args.out) if Path(args.front).is_dir() else Path(args.front)
    t0 = time.time()
    data = listen(args.encoder, front, args.vocals, args.hours, dev, args.front_device)
    print("%d pieces heard in %.0f s" % (len(data), time.time() - t0), flush=True)
    fuse(args.encoder, front, train(data, args.steps, args.hold, dev), args.out)
    check(args.encoder, args.out, next(x for _, x in chunks(args.vocals, 1) if len(x) == CHUNK))
