# Rebuilds a train_boundary.py checkpoint from the ONNX files lyricsync ships, for use as a teacher. The phone-context side is stored as fp32
# and comes back exactly; the head comes back at its stored precision (fp16, and int8 for two linear layers). The backbone is the public one.
# Prints the largest difference to the shipped graph on a piece of audio.
# usage: python research/boundary/onnx_to_checkpoint.py <packages/lyricsync/models/boundary> <out dir> <check.wav>
import json
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch
from onnx import numpy_helper
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(__file__))
from boundary_model import BoundaryModel  # noqa: E402
from student_model import Teacher, TimingTeacher  # noqa: E402

src, out, check = sys.argv[1:4]
graphs = [onnx.load(os.path.join(src, f)).graph for f in ("frames.encoder.onnx", "frames.recurrent.onnx", "queries.onnx")]
init = {t.name: numpy_helper.to_array(t) for g in graphs for t in g.initializer}
nodes = {n.name: n for g in graphs for n in g.node}


def stored(name):
    return init[name] if name in init else init[name + "_f16"].astype(np.float32)


def linear(name):
    """The (out, in) weight of a MatMulNBits node: int8 blocks along the inputs, one scale each, zero point 128."""
    node = nodes[name]
    size = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    q, scale = init[node.input[1]].astype(np.float32), stored(node.input[2]).reshape(size["N"], -1, 1)
    return ((q - 128) * scale).reshape(size["N"], -1)[:, : size["K"]]


state = {k: init["model." + k] for k in ("phone_emb.weight", "pos_emb", "kind_emb.weight", "lang_emb.weight", "query.0.weight", "query.0.bias",
                                       "query.2.weight", "query.2.bias", "inp.bias", "frame_out.bias", "conv.0.bias", "conv.2.bias")}
state["conv.0.weight"], state["conv.2.weight"] = stored("model.conv.0.weight"), stored("model.conv.2.weight")
state["inp.weight"], state["frame_out.weight"] = linear("/inp/MatMul_Q8"), linear("/frame_out/MatMul_Q8")
mix = [v for v in init.values() if v.shape == (13, 1, 1, 1)]
mix += [numpy_helper.to_array(a.t) for g in graphs for n in g.node if n.op_type == "Constant" for a in n.attribute if tuple(a.t.dims) == (13, 1, 1, 1)]
assert len(mix) == 1, "expected one layer mix, found %d" % len(mix)
state["layer_w"] = np.log(mix[0].astype(np.float32).reshape(13))
for layer, name in enumerate(("/gru/GRU", "/gru/GRU_1")):
    w, r, b = (stored(i) for i in nodes[name].input[1:4])
    h = r.shape[-1]
    order = np.r_[h:2 * h, 0:h, 2 * h:3 * h]  # ONNX keeps update, reset, new; PyTorch reset, update, new
    for d, suffix in enumerate(("", "_reverse")):
        state["gru.weight_ih_l%d%s" % (layer, suffix)] = w[d][order]
        state["gru.weight_hh_l%d%s" % (layer, suffix)] = r[d][order]
        state["gru.bias_ih_l%d%s" % (layer, suffix)] = b[d][: 3 * h][order]
        state["gru.bias_hh_l%d%s" % (layer, suffix)] = b[d][3 * h:][order]
state = {k: torch.from_numpy(np.array(v, dtype=np.float32)) for k, v in state.items()}
fixed = {k: v for k, v in BoundaryModel(None, cached_dim=768).state_dict().items() if k.startswith("logmel.")}
os.makedirs(out, exist_ok=True)
torch.save({**state, **fixed}, os.path.join(out, "best.pt"))
json.dump({"ssl": "mhubert", "finetune": 0, "target": "vowel", "context": True, "from": "shipped ONNX"}, open(os.path.join(out, "config.json"), "w"), indent=1)

audio, sr = sf.read(check, dtype="float32", always_2d=True)
g = np.gcd(sr, 16000)
audio = resample_poly(audio.mean(1), 16000 // g, sr // g).astype(np.float32)[16000 * 30: 16000 * 56]
audio = audio / (np.abs(audio).max() + 1e-6) * 0.9
want = ort.InferenceSession(os.path.join(src, "frames.onnx"), providers=["CPUExecutionProvider"]).run(None, {"waveform": audio[None]})[0]
hubert = Teacher("hubert").cuda()
wav = torch.from_numpy(audio)[None].cuda()
got = TimingTeacher(out, hubert.dim).cuda().frames(wav, hubert.states(wav)).cpu().numpy()
print("frames %s: mean |diff| %.4f, max %.4f, typical size %.3f, correlation %.6f" % (
    got.shape, np.abs(got - want).mean(), np.abs(got - want).max(), np.abs(want).mean(), np.corrcoef(got.ravel(), want.ravel())[0, 1]))
