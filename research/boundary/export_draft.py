# The word side of TinyASR's English pack for lyricsync's lyrics draft (src/draft.ts):
#   encoder.onnx  waveform (1, S) at 44.1 kHz -> encoder/words (1, T25, 512): the 25 fps output, projected for the token network
#   context.onnx  the last two tokens (2,) int64, -1 before the start -> (512,)
#   tokens.onnx   frames (n, 512), context (512,) -> token (n,) int64, English tokens only
#   tokens.json   their spelling
# Weight-only 8-bit MatMuls in the encoder, float16 storage for the other large weights. Compares the three files with PyTorch on the wav.
# usage: python research/boundary/export_draft.py <out dir> <check.wav>
import json
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

out, check = sys.argv[1:3]
sys.argv = [sys.argv[0], "", "", "", "", ""]  # export_tinyasr.py reads its own arguments when imported
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import onnx_weights  # noqa: E402
from export_tinyasr import EncoderGraph, export, prepare_zipformer  # noqa: E402
from tinyasr import ROOT  # noqa: E402

PACK = os.path.join(ROOT, "ckpt", "en-es-it-pt")
cfg = json.load(open(os.path.join(PACK, "config.json"), encoding="utf-8"))["runtime_config"]
size = cfg["shared"] + cfg["lang_size"]  # English is the first language block
w = load_file(os.path.join(PACK, "model.safetensors"))


class Words(EncoderGraph):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(512, 512)
        self.proj.load_state_dict({"weight": w["joiner.encoder_proj.weight"], "bias": w["joiner.encoder_proj.bias"]})

    def forward(self, wav44):
        x = self.resample(wav44)
        x = x / (x.abs().amax(1, keepdim=True) + 1e-6) * 0.9
        return self.proj(self.net.stacks(x)[1]).transpose(0, 1)


class Context(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("embedding", w["decoder.embedding.weight"][:size].clone())
        self.register_buffer("conv", w["decoder.conv.weight"].clone())
        self.proj = nn.Linear(512, 512)
        self.proj.load_state_dict({"weight": w["joiner.decoder_proj.weight"], "bias": w["joiner.decoder_proj.bias"]})

    def forward(self, history):
        e = self.embedding[history.clamp(min=0)] * (history >= 0)[:, None]
        return self.proj(F.relu(F.conv1d(e.T[None], self.conv, groups=128))[0, :, 0])


class Tokens(nn.Module):
    def __init__(self):
        super().__init__()
        self.out = nn.Linear(512, size)
        self.out.load_state_dict({"weight": w["joiner.output_linear.weight"][:size].clone(), "bias": w["joiner.output_linear.bias"][:size].clone()})

    def forward(self, frames, context):
        return self.out(torch.tanh(frames + context)).argmax(-1)


os.makedirs(out, exist_ok=True)
at = lambda f: os.path.join(out, f)
words, context, tokens = Words().eval(), Context().eval(), Tokens().eval()
positions = prepare_zipformer()
for m in words.modules():
    if isinstance(m, positions):
        m.extend_pe(torch.zeros(1600, 1))
export(words, (torch.randn(1, 44100 * 24) * 0.1,), at("encoder.onnx"), ["waveform"], ["encoder/words"], {"waveform": {1: "samples"}, "encoder/words": {1: "frames"}})
export(context, (torch.tensor([-1, 0]),), at("context.onnx"), ["history"], ["context"], {})
export(tokens, (torch.randn(64, 512), torch.randn(512)), at("tokens.onnx"), ["frames", "context"], ["token"], {"frames": {0: "n"}, "token": {0: "n"}})
spelling = json.load(open(os.path.join(PACK, "tokens.json"), encoding="utf-8"))[:size]
with open(at("tokens.json"), "w", encoding="utf-8", newline="\n") as f:
    f.write(json.dumps(spelling, ensure_ascii=False) + "\n")

audio, sr = sf.read(check, dtype="float32", always_2d=True)
assert sr == 44100, sr
run = lambda f, x: ort.InferenceSession(at(f), providers=["CPUExecutionProvider"]).run(None, x)[0]
for seconds in (24.0, 7.31, 1.24, 0.6, 0.3):
    x = audio.mean(1)[44100 * 28: 44100 * 28 + int(44100 * seconds)][None]
    with torch.no_grad():
        want = words(torch.from_numpy(x)).numpy()
        c = context(torch.tensor([5, 90])).numpy()
        t = tokens(torch.from_numpy(want[0]), torch.from_numpy(c)).numpy()
    got = run("encoder.onnx", {"waveform": x})
    print("%5.2f s: frames %s %.1e, context %.1e, tokens equal %s" % (seconds, got.shape, np.abs(got - want).max(), np.abs(run("context.onnx", {"history": np.array([5, 90], dtype=np.int64)}) - c).max(),
                                                                      np.array_equal(run("tokens.onnx", {"frames": want[0], "context": c}), t)))
onnx_weights.convert(at("encoder.onnx"), at("encoder.onnx"), "int8")
for f in ("context.onnx", "tokens.onnx"):
    onnx.save(onnx_weights.to_fp16_storage(onnx.load(at(f))), at(f))
for f in sorted(os.listdir(out)):
    print("%6.1f MB  %s" % (os.path.getsize(at(f)) / 1e6, f))
