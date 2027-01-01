# TinyASR's Japanese pack for lyricsync's lyrics draft (src/draft.ts), from Telegram's float32 weights (Apache-2.0):
#   encoder.onnx  waveform (1, S) at 44.1 kHz -> encoder/words (1, T25, 512): the 25 fps output, projected for the token network
#   context.onnx  the last six tokens (6,) int64, -1 before the start -> (512,)
#   tokens.onnx   frames (n, 512), context (512,) -> token (n,) int64 and move (n,) int64: how many frames to go on after it (at least 1 after token 0)
#   tokens.json   their spelling
# 8-bit MatMuls in the encoder, float16 storage for the other large weights. Compares the files with PyTorch on the wav.
# Needs train/zapformer_v10/*.py of TinyASR's repository in <root>/zap and checkpoints/float32/ja in <root>/ckpt/ja.
# usage: python research/boundary/export_draft_ja.py <out dir> <check.wav>
import contextlib
import json
import os
import sys
import types

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from safetensors.torch import load_file

out, check = sys.argv[1:3]
sys.argv = [sys.argv[0], "", "", "", "", ""]  # export_tinyasr.py reads its own arguments when imported
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import onnx_weights  # noqa: E402
from export_tinyasr import EncoderGraph, FbankGraph, export  # noqa: E402
from tinyasr import ROOT, SR, Fbank  # noqa: E402

PACK = os.path.join(ROOT, "ckpt", "ja")
MAX_FRAMES = 1504  # of 20 ms: 30 s
LANGUAGE = 0  # "ja": kanji and kana as usually written
cfg = json.load(open(os.path.join(PACK, "config.json"), encoding="utf-8"))["runtime_config"]
w = load_file(os.path.join(PACK, "model.safetensors"))
part = lambda prefix: {k[len(prefix):]: v for k, v in w.items() if k.startswith(prefix)}


def zapformer():
    k2, utils = types.ModuleType("k2"), types.ModuleType("icefall.utils")
    utils.torch_autocast = lambda *a, **k: contextlib.nullcontext()
    utils.make_pad_mask = None  # imported, used only in its own tests
    sys.modules.update({"k2": k2, "icefall": types.ModuleType("icefall"), "icefall.utils": utils})
    sys.path.insert(0, os.path.join(ROOT, "zap"))
    import zapformer_utils
    # Both only matter in training.
    zapformer_utils.limit_param_value = lambda x, *a, **k: x
    zapformer_utils.with_loss = lambda x, *a, **k: x
    import zapformer as z
    from zap_subsampling import Conv2dSubsampling

    def rel_pos(self, p, left_context_len=0):
        """RelPosScores.forward with the relative-to-absolute shift as a pad and two reshapes."""
        n = p.shape[2]
        x = torch.matmul(p, torch.matmul(self.weight, self.angular_freq_basis(n, 0, p.device).t()))
        x = F.pad(x, (1, 0)).reshape(1, p.shape[1], 2 * n, n)[:, :, 1:]
        return x.reshape(1, p.shape[1], n, 2 * n - 1)[..., :n]

    z.RelPosScores.forward = rel_pos
    per = lambda k: tuple(cfg["%s.%d" % (k, i)] for i in range(cfg["n_stacks"]))
    dims = per("encoder_dim")
    hidden = tuple(w["encoder.encoders.%d.layers.0.feed_forward1.in_proj.weight" % i].shape[0] // d for i, d in enumerate(dims))
    net = z.Zapformer(dims[0], cfg["output_downsampling_factor"], per("downsampling_factor"), dims, per("num_encoder_layers"), per("query_head_dim"), per("value_head_dim"),
                      per("pos_head_dim"), per("num_heads"), hidden, per("cnn_module_kernel"), causal=True, chunk_size=(-1,), left_context_frames=(-1,))
    net.load_state_dict(part("encoder."))
    embed = Conv2dSubsampling(80, dims[0])
    embed.load_state_dict(part("encoder_embed."))
    for stack, ds in zip(net.encoders, per("downsampling_factor")):
        stack.layers[0].self_attn.rel_pos.angular_freq_basis(MAX_FRAMES // ds, 0, torch.device("cpu"))  # the layers of a stack share it; tracing only slices it
    return embed, net


class Words(nn.Module):
    resample = EncoderGraph.resample

    def __init__(self):
        super().__init__()
        self.down = torchaudio.transforms.Resample(44100, SR)
        self.fbank = FbankGraph(Fbank())
        self.embed, self.encoder = zapformer()
        self.register_buffer("language", w["lang_embed.weight"][LANGUAGE].clone())
        self.proj = nn.Linear(512, 512)
        self.proj.load_state_dict(part("joiner.encoder_proj."))

    def mel(self, x):
        mel = self.fbank(x / (x.abs().amax(1, keepdim=True) + 1e-6) * 0.9)
        # The front end shortens the input by 7 frames: 3 repeated ones before and 4 after keep frame k near k / 50 s.
        return torch.cat([mel[:, :1].expand(-1, 3, -1), mel, mel[:, -1:].expand(-1, 4, -1)], 1)

    def forward(self, wav44):
        mel = self.mel(self.resample(wav44))
        x, lens = self.embed(mel, torch.full((1,), mel.shape[1]))
        return self.proj(self.encoder((x + self.language).transpose(0, 1), lens)[0]).transpose(0, 1)


class Context(nn.Module):
    def __init__(self):
        super().__init__()
        for k, v in part("decoder.").items():
            self.register_buffer(k.replace(".", "_"), v.clone())
        self.register_buffer("language", w["lang_dec.weight"][LANGUAGE].clone())
        self.proj = nn.Linear(512, 512)
        self.proj.load_state_dict(part("joiner.decoder_proj."))

    def forward(self, history):
        e = self.embedding_weight[history.clamp(min=0)] * (history >= 0)[:, None]
        h = F.relu(F.conv1d(e.T[None], self.conv_weight, groups=128))
        v, g = F.linear(F.conv1d(h, self.conv2_dw_weight, self.conv2_dw_bias, groups=512)[0, :, 0], self.conv2_in_weight, self.conv2_in_bias).chunk(2)
        return self.proj(h[0, :, -1] + self.conv2_gate_g * F.linear(v * F.silu(g), self.conv2_out_weight) + self.language)


class Tokens(nn.Module):
    def __init__(self):
        super().__init__()
        self.token, self.move = nn.Linear(512, cfg["shared"]), nn.Linear(512, 5)
        self.token.load_state_dict(part("joiner.output_linear."))
        self.move.load_state_dict(part("joiner.duration_linear."))

    def forward(self, frames, context):
        h = torch.tanh(frames + context)
        token, move = self.token(h).argmax(-1), self.move(h)
        return token, torch.where(token == 0, move[:, 1:].argmax(-1) + 1, move.argmax(-1))


os.makedirs(out, exist_ok=True)
at = lambda f: os.path.join(out, f)
words, context, tokens = Words().eval().requires_grad_(False), Context().eval(), Tokens().eval()
start = torch.tensor([-1, -1, -1, -1, -1, 0])
export(words, (torch.randn(1, 44100 * 24) * 0.1,), at("encoder.onnx"), ["waveform"], ["encoder/words"], {"waveform": {1: "samples"}, "encoder/words": {1: "frames"}})
export(context, (start,), at("context.onnx"), ["history"], ["context"], {})
export(tokens, (torch.randn(64, 512), torch.randn(512)), at("tokens.onnx"), ["frames", "context"], ["token", "move"], {k: {0: "n"} for k in ("frames", "token", "move")})
spelling = json.load(open(os.path.join(PACK, "tokens.json"), encoding="utf-8"))[:cfg["shared"]]
with open(at("tokens.json"), "w", encoding="utf-8", newline="\n") as f:
    f.write(json.dumps(spelling, ensure_ascii=False) + "\n")

audio, sr = sf.read(check, dtype="float32", always_2d=True)
assert sr == 44100, sr
run = lambda f, x: ort.InferenceSession(at(f), providers=["CPUExecutionProvider"]).run(None, x)
song = audio.mean(1)[44100 * 28:]
with torch.no_grad():
    for seconds in (30.0, 24.0, 7.31, 1.24, 0.6, 0.3):
        x = song[: int(44100 * seconds)][None]
        want = words(torch.from_numpy(x)).numpy()
        got = run("encoder.onnx", {"waveform": x})[0]
        print("%5.2f s: frames %s, largest difference %.1e of %.2f" % (seconds, got.shape, np.abs(got - want).max(), np.abs(want).mean()))
    full = words(torch.from_numpy(song[: 44100 * 24][None])).numpy()
    for history in (start, torch.tensor([0, 50, 90, 200, 35, 41])):
        c = context(history)
        t = tokens(torch.from_numpy(full[0]), c)
        print("context %.1e, tokens and moves equal %s" % (np.abs(run("context.onnx", {"history": history.numpy()})[0] - c.numpy()).max(),
                                                           all(np.array_equal(a, b.numpy()) for a, b in zip(run("tokens.onnx", {"frames": full[0], "context": c.numpy()}), t))))
for f, mode in (("encoder.onnx", "int8"), ("tokens.onnx", "fp16"), ("context.onnx", "fp16")):
    onnx_weights.convert(at(f), at(f), mode)
small = run("encoder.onnx", {"waveform": song[: 44100 * 24][None]})[0]
print("8-bit encoder: its output moves by %.2f%%" % (100 * np.abs(small - full).mean() / np.abs(full).mean()))
for f in sorted(os.listdir(out)):
    print("%6.1f MB  %s" % (os.path.getsize(at(f)) / 1e6, f))
