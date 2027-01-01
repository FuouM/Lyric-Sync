# The shipped encoder (float16 weights behind Casts) with weight-only 8-bit (or 4-bit) MatMul weights; the other large weights stay float16.
# Prints how far its three outputs move on a wav.
# usage: python research/boundary/quantize_encoder.py <encoder.onnx> <out.onnx> <8|4> <check.wav>
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
from onnx import numpy_helper
from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(__file__))
from onnx_weights import to_fp16_storage  # noqa: E402

src, dst, bits, check = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
model = onnx.load(src)
g = model.graph
weights = {t.name: t for t in g.initializer}
nodes = []
for n in g.node:
    if n.op_type == "Cast" and n.input[0] in weights and weights[n.input[0]].data_type == onnx.TensorProto.FLOAT16:
        half = weights.pop(n.input[0])
        weights[n.output[0]] = numpy_helper.from_array(numpy_helper.to_array(half).astype(np.float32), n.output[0])
    else:
        nodes.append(n)
del g.node[:], g.initializer[:]
g.node.extend(nodes)
g.initializer.extend(weights.values())
algo = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, bits=bits, op_types_to_quantize=("MatMul",))
quant = MatMulNBitsQuantizer(model, block_size=32, is_symmetric=True, op_types_to_quantize=("MatMul",), algo_config=algo)
quant.process()
onnx.save(to_fp16_storage(quant.model.model), dst)
print("%.1f MB -> %.1f MB" % (os.path.getsize(src) / 1e6, os.path.getsize(dst) / 1e6))

audio, sr = sf.read(check, dtype="float32", always_2d=True)
audio = audio.mean(1)[: 40 * sr]
a, b = (ort.InferenceSession(p, providers=["CPUExecutionProvider"]) for p in (src, dst))
name, shape = a.get_inputs()[0].name, a.get_inputs()[0].shape
rate = 44100
g_ = np.gcd(sr, rate)
x = resample_poly(audio, rate // g_, sr // g_).astype(np.float32)[None] if sr != rate else audio[None]
for o, p, q in zip(a.get_outputs(), a.run(None, {name: x}), b.run(None, {name: x})):
    print("%s: relative error %.4f" % (o.name, np.abs(p - q).mean() / (np.abs(p).mean() + 1e-9)))
