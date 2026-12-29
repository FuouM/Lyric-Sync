# Exports a boundary head trained on HubertFA's encoder (train_student.py --encoder frozen:cnhubert) for lyricsync, which runs that encoder
# over the whole song anyway:
#   hubert-base/encoder.onnx  the shipped encoder with a third output, "encoder/boundary" (1, T50, 768) at 50 fps: the head's mix of the
#                             layer-normalised hidden states. Its other two outputs stay exactly the same (checked).
#   boundary/head.onnx        that mix + the same stretch of audio (1, S) at 16 kHz -> frames (1, S // 160, d + 1) at 100 fps
#   boundary/queries.onnx, boundary/config.json   as export_onnx.py
# Compares the exported pair with the PyTorch model on 30 s of the wav.
# usage: python research/boundary/export_shared.py <checkpoint.pt> <shipped hubert-base/encoder.onnx> <out models dir> <check.wav>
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
from onnx import TensorProto, helper, numpy_helper
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(__file__))
import onnx_weights  # noqa: E402
from boundary_model import ALIASES, CTX, FPS, KINDS, LANGS, PHONES, SR, VoicedLogMel  # noqa: E402
from export_onnx import HOP, N_FFT, QueryGraph, StftLogMel  # noqa: E402
from student_model import StudentBoundary  # noqa: E402

CPU = ["CPUExecutionProvider"]
STATES = ["encoder//hubert/encoder/layer_norm/LayerNormalization_output_0"] + [
    "encoder//hubert/encoder/layers.%d/final_layer_norm/LayerNormalization_output_0" % i for i in range(12)]


class VoicedStftLogMel(StftLogMel):
    """VoicedLogMel (boundary_model.py) without complex ops."""

    def forward(self, wav):  # (1, S) -> (1, T, 80)
        x = F.pad(wav[:, None, :], (N_FFT // 2, N_FFT // 2), mode="reflect")
        spec = F.conv1d(x, self.basis, stride=HOP)
        re, im = spec[:, : N_FFT // 2 + 1], spec[:, N_FFT // 2 + 1:]
        m = torch.matmul((re * re + im * im).transpose(1, 2), self.fb).clamp_min(1e-6).log()
        level = m.mean(2, keepdim=True)
        on = (level > level.amax(1, keepdim=True) - 9.2).float()
        return m - (level * on).sum(1, keepdim=True) / on.sum(1, keepdim=True)


class HeadGraph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.logmel = VoicedStftLogMel(model.logmel)
        self.model = model

    def forward(self, hidden, wav):
        h = F.interpolate(hidden.transpose(1, 2), size=wav.shape[1] // 320, mode="linear", align_corners=False).transpose(1, 2)
        return self.model.frame_out(self.model.head_forward(h, self.logmel(wav)[:, : wav.shape[1] // HOP]))


ckpt, src, out, check = sys.argv[1:5]
cfg = json.load(open(os.path.join(os.path.dirname(ckpt), "config.json"), encoding="utf-8"))
assert cfg["encoder"] == "frozen:cnhubert" and cfg["head"] == "conv" and cfg["level"] == "voiced", cfg
model = StudentBoundary(cfg["encoder"], cfg["head"]).eval()
model.logmel = VoicedLogMel()
missing, unexpected = model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=False)
assert not unexpected and all(k.startswith("teachers.") for k in missing), (missing, unexpected)
for d in ("hubert-base", "boundary"):
    os.makedirs(os.path.join(out, d), exist_ok=True)

encoder = onnx.load(src)
g = encoder.graph
made = {o for n in g.node for o in n.output}
assert all(s in made for s in STATES), [s for s in STATES if s not in made]
g.initializer.append(numpy_helper.from_array(np.ones(768, np.float32), "boundary/one"))
for i, (state, w) in enumerate(zip(STATES, torch.softmax(model.mixes[0], 0).tolist())):
    g.initializer.append(numpy_helper.from_array(np.float32(w), "boundary/weight%d" % i))
    g.node.append(helper.make_node("LayerNormalization", [state, "boundary/one"], ["boundary/norm%d" % i], axis=-1, epsilon=1e-5))
    g.node.append(helper.make_node("Mul", ["boundary/norm%d" % i, "boundary/weight%d" % i], ["boundary/part%d" % i]))
g.node.append(helper.make_node("Sum", ["boundary/part%d" % i for i in range(len(STATES))], ["encoder/boundary"]))
g.output.append(helper.make_tensor_value_info("encoder/boundary", TensorProto.FLOAT, [1, "frames50", 768]))
encoder_path = os.path.join(out, "hubert-base", "encoder.onnx")
onnx.save(encoder, encoder_path)

head_path = os.path.join(out, "boundary", "head.onnx")
head = HeadGraph(model).eval()
with torch.no_grad():
    torch.onnx.export(head, (torch.randn(1, 1499, 768), torch.randn(1, 480000) * 0.1), head_path, input_names=["hidden", "waveform"], output_names=["frames"],
                      dynamic_axes={"hidden": {1: "frames50"}, "waveform": {1: "samples"}, "frames": {1: "frames"}}, opset_version=17, dynamo=False)
    n = 4
    torch.onnx.export(QueryGraph(model).eval(), (torch.zeros(n, CTX, dtype=torch.long), torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)),
                      os.path.join(out, "boundary", "queries.onnx"), input_names=["ctx", "kind", "lang"], output_names=["q"],
                      dynamic_axes={"ctx": {0: "n"}, "kind": {0: "n"}, "lang": {0: "n"}, "q": {0: "n"}}, opset_version=17, dynamo=False)
onnx_weights.convert(head_path, head_path, "int8")
config = {"sampleRate": SR, "hop": HOP, "fps": FPS, "dim": model.d, "weights": "int8", "phones": PHONES, "aliases": ALIASES, "kinds": KINDS, "languages": LANGS, "context": CTX}
with open(os.path.join(out, "boundary", "config.json"), "w", encoding="utf-8", newline="\n") as f:
    f.write(json.dumps(config, indent=2) + "\n")
for p in (encoder_path, head_path, os.path.join(out, "boundary", "queries.onnx")):
    print("%s: %.1f MB" % (p, os.path.getsize(p) / 1e6))

audio, sr = sf.read(check, dtype="float32", always_2d=True)
assert sr == 44100, sr
song = audio.mean(1)
a44 = song[44100 * 28: 44100 * 58]
a16 = resample_poly(song, 160, 441).astype(np.float32)
a16 = (a16 / (np.abs(a16).max() + 1e-6) * 0.9)[16000 * 28: 16000 * 58]
old, new = (ort.InferenceSession(p, providers=CPU) for p in (src, encoder_path))
names = [o.name for o in old.get_outputs()]
before, after = old.run(names, {"waveform": a44[None]}), new.run(names + ["encoder/boundary"], {"waveform": a44[None]})
assert all(np.array_equal(a, b) for a, b in zip(before, after)), "the encoder's own outputs changed"
got = ort.InferenceSession(head_path, providers=CPU).run(None, {"hidden": after[-1], "waveform": a16[None]})[0]
model.cuda()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    want = model.frames(torch.from_numpy(a16)[None].cuda()).float().cpu().numpy()
print("frames %s vs PyTorch %s: mean |diff| %.4f, max %.4f, typical size %.3f, correlation %.6f" % (
    got.shape, want.shape, np.abs(got - want).mean(), np.abs(got - want).max(), np.abs(want).mean(), np.corrcoef(got.ravel(), want.ravel())[0, 1]))
