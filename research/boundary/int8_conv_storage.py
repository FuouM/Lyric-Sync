# Stores the large Conv / ConvTranspose weights of an ONNX file in 8 bits, one scale per output channel: int8 initializer -> Cast -> Mul(scale).
# onnxruntime folds both nodes when it loads the model, so it computes with float32 weights as before; only their values are rounded.
# usage: python research/boundary/int8_conv_storage.py <in.onnx> <out.onnx>
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

src, dst = sys.argv[1:3]
model = onnx.load(src)
g = model.graph
weights = {i.name: i for i in g.initializer}
halves = {n.output[0]: n for n in g.node if n.op_type == "Cast" and n.input[0] in weights}  # float16 storage (onnx_weights.py)
nodes, drop, done, error = [], set(), set(), []
for node in g.node:
    if node.op_type not in ("Conv", "ConvTranspose"):
        continue
    name = node.input[1]
    cast = halves.get(name)
    init = weights[cast.input[0]] if cast is not None else weights.get(name)
    if init is None or name in done or np.prod(init.dims) < 4096:
        continue
    w = numpy_helper.to_array(init).astype(np.float32)
    axis = 0 if node.op_type == "Conv" else 1
    scale = np.abs(w).max(tuple(k for k in range(w.ndim) if k != axis), keepdims=True) / 127
    scale[scale == 0] = 1
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    error.append(np.abs(q * scale - w).mean() / np.abs(w).mean())
    g.initializer.remove(init)
    g.initializer.extend([numpy_helper.from_array(q, name + "_i8"), numpy_helper.from_array(scale.astype(np.float32), name + "_scale")])
    nodes += [helper.make_node("Cast", [name + "_i8"], [name + "_wide"], to=TensorProto.FLOAT, name=name + "_cast"),
              helper.make_node("Mul", [name + "_wide", name + "_scale"], [name], name=name + "_mul")]
    if cast is not None:
        drop.add(cast.name)
    done.add(name)
rest = [n for n in g.node if n.name not in drop or n.op_type != "Cast"]
del g.node[:]
g.node.extend(nodes + rest)
onnx.checker.check_model(model)
onnx.save(model, dst)
print("%d weights, mean relative rounding %.2f%% (worst %.2f%%), %.1f MB -> %.1f MB" % (len(done), 100 * np.mean(error), 100 * np.max(error), os.path.getsize(src) / 1e6, os.path.getsize(dst) / 1e6))
