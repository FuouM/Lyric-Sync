# Makes transkun/score.onnx open on DirectML (onnxruntime-node 1.30, the GPU provider on Windows) and stay there. It has three things
# that torch.onnx.export(dynamo=True) writes and that only the CPU provider takes:
#   Reshape with allowzero=1   "The parameter is incorrect". The attribute only matters for a shape with a 0, and there is none.
#   MatMul of 5 dimensions     The attention has a leading batch of 1. A Reshape before and after takes it to 4 dimensions.
#   Gelu (opset 20)            It opens, but runs on the CPU: each of the 18 copies its data to the CPU and back, which took most of the
#                              time. Written out as x / 2 * (1 + erf(x / sqrt(2))), all of it stays on the GPU.
# The numbers do not change beyond float rounding (checked against the input model on the CPU below).
# usage: python for_directml.py <score.onnx> <out.onnx>
import math
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper


def for_directml(model):
    graph = onnx.shape_inference.infer_shapes(model).graph
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in (*graph.value_info, *graph.input, *graph.output)}
    nodes, counts = [], {'allowzero': 0, 'matmul': 0, 'gelu': 0}
    model.graph.initializer.extend(numpy_helper.from_array(np.array(v, np.float32), k) for k, v in {'gelu_scale': 1 / math.sqrt(2), 'gelu_one': 1, 'gelu_half': 0.5}.items())

    def reshape(source, shape, to):
        name = 'to_' + '_'.join(map(str, shape))
        if all(i.name != name for i in model.graph.initializer):
            model.graph.initializer.append(numpy_helper.from_array(np.array(shape, np.int64), name))
        nodes.append(helper.make_node('Reshape', [source, name], [to], name=to))

    for n in model.graph.node:
        if n.op_type == 'Reshape':
            for a in [a for a in n.attribute if a.name == 'allowzero']:
                n.attribute.remove(a)
                counts['allowzero'] += 1
        if n.op_type == 'MatMul' and any(len(shapes.get(i, ())) > 4 for i in n.input):
            a, b, out = (shapes[x] for x in (*n.input, n.output[0]))
            assert len(a) == len(b) == 5 and a[0] == b[0] == 1, (n.name, a, b)
            folded = []
            for side, (source, shape) in enumerate(zip(n.input, (a, b))):
                folded.append(f'{n.output[0]}_in{side}')
                reshape(source, shape[1:], folded[-1])
            nodes.append(helper.make_node('MatMul', folded, [f'{n.output[0]}_4d'], name=n.name))
            reshape(f'{n.output[0]}_4d', out, n.output[0])
            counts['matmul'] += 1
        elif n.op_type == 'Gelu':
            assert all(a.s == b'none' for a in n.attribute), n.name
            x, y = n.input[0], n.output[0]
            nodes += [
                helper.make_node('Mul', [x, 'gelu_scale'], [f'{y}_scaled']), helper.make_node('Erf', [f'{y}_scaled'], [f'{y}_erf']),
                helper.make_node('Add', [f'{y}_erf', 'gelu_one'], [f'{y}_gate']), helper.make_node('Mul', [x, f'{y}_gate'], [f'{y}_twice']),
                helper.make_node('Mul', [f'{y}_twice', 'gelu_half'], [y]),
            ]
            counts['gelu'] += 1
        else:
            nodes.append(n)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    return counts


if __name__ == '__main__':
    source, out = sys.argv[1:]
    model = onnx.load(source)
    print(for_directml(model))
    onnx.save(model, out)
    shape = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    wave = np.random.default_rng(0).normal(0, 0.1, shape).astype(np.float32)
    was, now = (ort.InferenceSession(f, providers=['CPUExecutionProvider']).run(None, {'waveform': wave}) for f in (source, out))
    for name, p, q in zip([x.name for x in model.graph.output], was, now):
        print(f'{name}: largest difference {np.abs(p - q).max():.2e} on values up to {np.abs(p).max():.1f}')
