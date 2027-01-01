# Exports TinyASR's encoder with a boundary head (train_student.py --encoder frozen:tinyasr) and an aligner head (train_aligner.py) in the places of
# lyricsync's encoder, aligner heads and boundary model. Inputs and outputs keep their names, so the app runs them unchanged:
#   hubert-base/encoder.onnx    waveform (1, S) at 44.1 kHz -> encoder/units_aligned and encoder/boundary: the features (1, T50, 1984); encoder/curves:
#                               the log-mel the aligner head reads (1, T, 80)
#   hubert-base/heads.onnx, hubert-combined/heads.onnx    those two -> ph_frame_logits (1, V, T), ph_edge_logits (1, T), cvnt_logits (1, 3, T)
#   boundary/head.onnx, queries.onnx, config.json         as export_shared.py
# --bits 8 or 4: weight-only MatMul quantisation of the encoder (the other large weights stay float16). The heads are 8-bit.
# Compares every file with PyTorch on the wav, at lengths down to 0.3 s (shorter than the encoder's convolution kernels).
# usage: python research/boundary/export_tinyasr.py <boundary best.pt> <aligner best.pt> <aligner best.pt for combined> <out models dir> <check.wav> [--bits 8]
import json
import math
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import onnx_weights  # noqa: E402
from boundary_model import ALIASES, CTX, FPS, KINDS, LANGS, PHONES, SR, VoicedLogMel  # noqa: E402
from export_onnx import HOP, N_FFT, QueryGraph, StftLogMel  # noqa: E402
from student_model import StudentBoundary  # noqa: E402
from tinyasr import TinyEncoder  # noqa: E402
from train_aligner import AlignerHead  # noqa: E402

args = sys.argv[1:]
bits = int(args.pop(args.index("--bits") + 1)) if "--bits" in args else 8
if "--bits" in args:
    args.remove("--bits")
boundary_pt, aligner_pt, combined_pt, out, check = args
VOCAB = json.load(open("packages/lyricsync/models/hubert-base/vocab.json", encoding="utf-8"))


class VoicedStftLogMel(StftLogMel):
    def forward(self, wav):
        x = F.pad(wav[:, None, :], (N_FFT // 2, N_FFT // 2), mode="reflect")
        spec = F.conv1d(x, self.basis, stride=HOP)
        re, im = spec[:, : N_FFT // 2 + 1], spec[:, N_FFT // 2 + 1:]
        m = torch.matmul((re * re + im * im).transpose(1, 2), self.fb).clamp_min(1e-6).log()
        level = m.mean(2, keepdim=True)
        on = (level > level.amax(1, keepdim=True) - 9.2).float()
        return m - (level * on).sum(1, keepdim=True) / on.sum(1, keepdim=True)


class FbankGraph(nn.Module):
    """tinyasr.Fbank with its framing as a convolution and its transform as a product with the DFT basis."""

    def __init__(self, fbank):
        super().__init__()
        eye = torch.eye(400, dtype=torch.float64)
        centred = eye - 1 / 400
        before = torch.cat([centred[:1], centred[:-1]])
        frame = (centred - 0.97 * before) * fbank.window.double()[:, None]  # samples of a frame -> windowed, pre-emphasised
        k, n = torch.arange(257, dtype=torch.float64)[:, None], torch.arange(400, dtype=torch.float64)
        angle = 2 * math.pi * k * n / 512
        self.register_buffer("basis", torch.cat([angle.cos() @ frame, angle.sin() @ frame]).float()[:, None])
        self.register_buffer("bank", fbank.bank.clone())

    def forward(self, wav):
        x = torch.cat([wav[:, :120].flip(1), wav, wav[:, -280:].flip(1)], 1)
        spec = F.conv1d(x[:, None], self.basis, stride=160)[:, :, : (wav.shape[1] + 80) // 160]
        power = (spec[:, :257] ** 2 + spec[:, 257:] ** 2).transpose(1, 2)
        return (power @ self.bank).clamp_min(torch.finfo(torch.float32).eps).log()


class EncoderGraph(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = TinyEncoder()
        self.net.fbank = FbankGraph(self.net.fbank)
        self.down = torchaudio.transforms.Resample(44100, SR)
        self.logmel = VoicedStftLogMel(VoicedLogMel())

    def forward(self, wav44):
        x = self.resample(wav44)
        x = x / (x.abs().amax(1, keepdim=True) + 1e-6) * 0.9
        h = torch.cat([F.layer_norm(o, (d,)) for o, d in zip(self.net.stacks(x)[0], self.net.dims)], -1).transpose(0, 1)
        h = F.layer_norm(h, (self.net.dim,))
        return h, self.logmel(x)[:, : x.shape[1] // HOP], h + 0.0

    def resample(self, x):
        d = self.down
        x = F.pad(x[:, None], (d.width, d.width + 441))
        y = F.conv1d(x, d.kernel, stride=441).transpose(1, 2).flatten(1)
        return y[:, : (160 * (x.shape[2] - 2 * d.width - 441) + 440) // 441]


class AlignerGraph(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.head = AlignerHead(1984, VOCAB["vocab"], VOCAB["vocab_size"])
        state = torch.load(path, map_location="cpu")
        self.head.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("head.")})

    def forward(self, units, curves):
        phone, edge, breath = self.head(F.interpolate(units.transpose(1, 2), size=curves.shape[1] // 2, mode="linear", align_corners=False).transpose(1, 2), curves)
        return phone[..., self.head.source].transpose(1, 2), edge, breath.transpose(1, 2)


class BoundaryGraph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.logmel = VoicedStftLogMel(model.logmel)
        self.model = model

    def forward(self, hidden, wav):
        h = F.interpolate(hidden.transpose(1, 2), size=wav.shape[1] // 320, mode="linear", align_corners=False).transpose(1, 2)
        return self.model.frame_out(self.model.head_forward(h, self.logmel(wav)[:, : wav.shape[1] // HOP]))


def padded_downsample(self, src):
    """SimpleDownsample.forward without a branch on the length: the last frame is repeated up to a multiple of `downsample`."""
    ds = self.downsample
    n = (src.shape[0] + ds - 1) // ds
    src = torch.cat([src, src[-1:].expand(ds - 1, -1, -1)])[: n * ds]
    return (src.reshape(-1, ds, src.shape[1], src.shape[2]) * self.bias.softmax(0)[:, None, None]).sum(1)


def chunk_scale(self, n):
    """ChunkCausalDepthwiseConv1d._get_chunk_scale without its branch on clips shorter than the kernel, which tracing would freeze."""
    left, right = self.chunkwise_conv_scale[0], self.chunkwise_conv_scale[1]
    zeros = left.new_zeros(left.shape[0], n)
    return 1.0 + torch.cat([left, zeros], 1)[:, :n] + torch.cat([zeros, right], 1)[:, -n:]


def prepare_zipformer():
    """Its activations as plain formulas, padding and edge scales that trace, and relative positions long enough that tracing only slices them."""
    import scaling
    import zipformer
    scaling.SwooshL.forward = lambda self, x: F.softplus(x - 4.0) - 0.08 * x - 0.035
    scaling.SwooshR.forward = lambda self, x: F.softplus(x - 1.0) - 0.08 * x - 0.313261687
    zipformer.SimpleDownsample.forward = padded_downsample
    scaling.ChunkCausalDepthwiseConv1d._get_chunk_scale = chunk_scale
    return zipformer.CompactRelPositionalEncoding


def export(module, inputs, path, names, outputs, axes):
    with torch.no_grad():
        torch.onnx.export(module.eval(), inputs, path, input_names=names, output_names=outputs, dynamic_axes=axes, opset_version=17, dynamo=False)


def main():
    for d in ("hubert-base", "hubert-combined", "boundary"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    at = lambda *p: os.path.join(out, *p)
    encoder = EncoderGraph()
    positions = prepare_zipformer()
    for m in encoder.modules():
        if isinstance(m, positions):
            m.extend_pe(torch.zeros(1600, 1))
    export(encoder, (torch.randn(1, 44100 * 30) * 0.1,), at("hubert-base", "encoder.onnx"), ["waveform"],
           ["encoder/units_aligned", "encoder/curves", "encoder/boundary"],
           {"waveform": {1: "n_samples"}, "encoder/units_aligned": {1: "frames50"}, "encoder/curves": {1: "frames"}, "encoder/boundary": {1: "frames50"}})
    heads = {"hubert-base": AlignerGraph(aligner_pt), "hubert-combined": AlignerGraph(combined_pt)}
    for d, head in heads.items():
        export(head, (torch.randn(1, 1499, 1984), torch.randn(1, 3000, 80)), at(d, "heads.onnx"), ["encoder/units_aligned", "encoder/curves"],
               ["ph_frame_logits", "ph_edge_logits", "cvnt_logits"],
               {"encoder/units_aligned": {1: "frames50"}, "encoder/curves": {1: "frames"}, "ph_frame_logits": {2: "frames"}, "ph_edge_logits": {1: "frames"}, "cvnt_logits": {2: "frames"}})
    cfg = json.load(open(os.path.join(os.path.dirname(boundary_pt), "config.json"), encoding="utf-8"))
    assert cfg["encoder"] == "frozen:tinyasr" and cfg["head"] == "conv" and cfg["level"] == "voiced", cfg
    boundary = StudentBoundary(cfg["encoder"], cfg["head"]).eval()
    boundary.logmel = VoicedLogMel()
    missing, extra = boundary.load_state_dict(torch.load(boundary_pt, map_location="cpu"), strict=False)
    assert not extra and all(k.startswith("teachers.") for k in missing), (missing, extra)
    graph = BoundaryGraph(boundary)
    export(graph, (torch.randn(1, 1499, 1984), torch.randn(1, SR * 30) * 0.1), at("boundary", "head.onnx"), ["hidden", "waveform"], ["frames"],
           {"hidden": {1: "frames50"}, "waveform": {1: "samples"}, "frames": {1: "frames"}})
    n = 4
    zeros = torch.zeros(n, dtype=torch.long)
    export(QueryGraph(boundary), (torch.zeros(n, CTX, dtype=torch.long), zeros, zeros), at("boundary", "queries.onnx"), ["ctx", "kind", "lang"], ["q"],
           {k: {0: "n"} for k in ("ctx", "kind", "lang", "q")})

    audio, sr = sf.read(check, dtype="float32", always_2d=True)
    assert sr == 44100, sr
    song = audio.mean(1)
    for seconds in (30.0, 11.37, 2.5, 1.24, 0.6, 0.3):
        x = song[44100 * 28: 44100 * 28 + int(44100 * seconds)][None]
        x16 = resample_poly(x[0], 160, 441).astype(np.float32)
        x16 = x16[: len(x16) // HOP * HOP][None]
        with torch.no_grad():
            want = [t.numpy() for t in encoder(torch.from_numpy(x))]
            want += [t.numpy() for t in heads["hubert-base"](*map(torch.from_numpy, want[:2]))] + [graph(torch.from_numpy(want[2]), torch.from_numpy(x16)).numpy()]
        cpu = {"providers": ["CPUExecutionProvider"]}
        got = ort.InferenceSession(at("hubert-base", "encoder.onnx"), **cpu).run(None, {"waveform": x})
        got += ort.InferenceSession(at("hubert-base", "heads.onnx"), **cpu).run(None, {"encoder/units_aligned": got[0], "encoder/curves": got[1]})
        got += ort.InferenceSession(at("boundary", "head.onnx"), **cpu).run(None, {"hidden": got[2], "waveform": x16})
        print("%5.2f s" % seconds, *("%s %s %.1e" % (k, g.shape[1:], np.abs(g - w).max()) for k, g, w in zip(("features", "mel", "", "phones", "edges", "breath", "boundary"), got, want) if k))

    path = at("hubert-base", "encoder.onnx")
    model = onnx.load(path)
    from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
    algo = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, bits=bits, op_types_to_quantize=("MatMul",))
    quant = MatMulNBitsQuantizer(model, block_size=32, is_symmetric=True, op_types_to_quantize=("MatMul",), algo_config=algo)
    quant.process()
    onnx.save(onnx_weights.to_fp16_storage(quant.model.model), path)
    small = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"waveform": song[44100 * 28: 44100 * 58][None]})[0]
    with torch.no_grad():
        full = encoder(torch.from_numpy(song[44100 * 28: 44100 * 58][None]))[0].numpy()
    print("%d-bit encoder: features move by %.2f%%" % (bits, 100 * np.abs(small - full).mean() / np.abs(full).mean()))
    for p in (at("hubert-base", "heads.onnx"), at("hubert-combined", "heads.onnx"), at("boundary", "head.onnx")):
        onnx_weights.convert(p, p, "int8")
    config = {"sampleRate": SR, "hop": HOP, "fps": FPS, "dim": boundary.d, "weights": "int8", "phones": PHONES, "aliases": ALIASES, "kinds": KINDS, "languages": LANGS, "context": CTX}
    with open(at("boundary", "config.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(config, indent=2) + "\n")
    for d, _, files in os.walk(out):
        for f in files:
            if f.endswith(".onnx"):
                print("%8.1f MB  %s" % (os.path.getsize(os.path.join(d, f)) / 1e6, os.path.relpath(os.path.join(d, f), out)))


if __name__ == "__main__":
    main()
