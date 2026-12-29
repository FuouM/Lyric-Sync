# Splits the two HuBERT forced aligners at the encoder they share: "encoder.onnx" (waveform -> units, curves; the same nodes and weights
# in both models, checked here) and one "<flavor>.heads.onnx" each (units, curves -> logits). The encoder then ships and runs once.
# Ships as hubert-base/encoder.onnx, hubert-base/heads.onnx and hubert-combined/heads.onnx in models.json; after a new export, copy the
# files there and run `bun scripts/models.ts pack <dir>`. The shipped encoder has a third output, "encoder/boundary", added by the export of
# the boundary model (docs/guided.md): this script does not make it.
# Needs Python with onnx and onnxruntime. Checks that encoder + heads give exactly the whole model's logits on the CPU.
# usage: python scripts/split_hubert.py <base model.onnx> <combined model.onnx> <out dir>
import hashlib
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

CUT = ['encoder/units_aligned', 'encoder/curves']
LOGITS = ['ph_frame_logits', 'ph_edge_logits', 'cvnt_logits']  # what lyricsync reads; the CTC head is left out


def fingerprints(model):
    """Hash of every tensor's whole computation (operators, attributes, weights), independent of names."""
    out = {i.name: 'input ' + i.name for i in model.graph.input}
    for t in model.graph.initializer:
        a = numpy_helper.to_array(t)
        out[t.name] = hashlib.sha256(repr((a.dtype, a.shape)).encode() + a.tobytes()).hexdigest()
    for n in model.graph.node:
        h = hashlib.sha256(n.op_type.encode())
        for a in sorted(n.attribute, key=lambda a: a.name):
            h.update(a.SerializeToString())
        for x in n.input:
            h.update(out.get(x, '').encode() + b'|')
        for k, o in enumerate(n.output):
            out[o] = f'{h.hexdigest()}:{k}'
    return out


def part(model, inputs, outputs, path):
    """The nodes that `outputs` need, computed from `inputs`."""
    producer = {o: i for i, n in enumerate(model.graph.node) for o in n.output}
    stop = {i.name for i in inputs}
    keep, todo = set(), [o.name for o in outputs]
    while todo:
        name = todo.pop()
        if name in stop or name not in producer or producer[name] in keep:
            continue
        keep.add(producer[name])
        todo += model.graph.node[producer[name]].input
    nodes = [model.graph.node[i] for i in sorted(keep)]
    used = {x for n in nodes for x in n.input}
    weights = [t for t in model.graph.initializer if t.name in used]
    graph = helper.make_graph(nodes, os.path.basename(path), inputs, outputs, weights)
    # The exports list the same operator set more than once.
    opsets = [helper.make_opsetid(d, v) for d, v in sorted({(o.domain, o.version) for o in model.opset_import})]
    onnx.save(helper.make_model(graph, opset_imports=opsets, ir_version=model.ir_version), path)
    print(f'{path}: {len(nodes)} nodes, {os.path.getsize(path) / 1e6:.1f} MB')


base_path, combined_path, out_dir = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)
paths = {'base': base_path, 'combined': combined_path}
models = {k: onnx.load(p) for k, p in paths.items()}
hashes = {k: fingerprints(m) for k, m in models.items()}
# The combined model has the same tensors under other names; they take the base model's.
for name in CUT:
    same = [k for k, h in hashes['combined'].items() if h == hashes['base'][name]]
    assert same, f'the combined model does not compute {name}'
    for n in models['combined'].graph.node:
        for names in (n.input, n.output):
            for i, x in enumerate(names):
                if x in same:
                    names[i] = name

# Ranks of the cut tensors, from a run with them exposed.
probe = onnx.load(base_path)
probe.graph.output.extend(helper.make_empty_tensor_value_info(n) for n in CUT)
noise = (np.random.default_rng(0).standard_normal((1, 44100 * 5 + 123)) * 0.05).astype(np.float32)
CPU = ['CPUExecutionProvider']
exposed = ort.InferenceSession(probe.SerializeToString(), providers=CPU).run(CUT, {'waveform': noise})
assert all(v.dtype == np.float32 for v in exposed)
cut = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [f'{n}_{k}' for k in range(v.ndim)]) for n, v in zip(CUT, exposed)]

encoder_path = os.path.join(out_dir, 'encoder.onnx')
part(models['base'], list(models['base'].graph.input), cut, encoder_path)
encoder = ort.InferenceSession(encoder_path, providers=CPU)
for flavor, model in models.items():
    heads_path = os.path.join(out_dir, f'{flavor}.heads.onnx')
    part(model, cut, [o for o in model.graph.output if o.name in LOGITS], heads_path)
    heads = ort.InferenceSession(heads_path, providers=CPU)
    names = [o.name for o in heads.get_outputs()]
    whole = ort.InferenceSession(paths[flavor], providers=CPU)
    for samples in (4410, 44100, noise.shape[1]):
        x = {'waveform': noise[:, :samples]}
        got = heads.run(names, dict(zip(CUT, encoder.run(CUT, x))))
        for name, a, b in zip(names, whole.run(names, x), got):
            assert np.array_equal(a, b), f'{flavor} {name}, {samples} samples: differs by {np.abs(a - b).max()}'
    print(f'{flavor}: {", ".join(names)} identical to the whole model')
