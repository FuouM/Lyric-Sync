# research/encoder/onnx_torch.py
# Runs a released ONNX head in PyTorch, frozen, so that gradients flow through it to its input. Covers the operators the three heads use
# (hubert-base/heads.onnx, hubert-combined/heads.onnx, boundary/head.onnx), no more; `distill_encoder.py check` compares it with onnxruntime.
import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import helper, numpy_helper

DTYPES = {1: torch.float32, 6: torch.int64, 7: torch.int64, 9: torch.bool, 10: torch.float32, 11: torch.float32}


class OnnxHead(torch.nn.Module):
    def __init__(self, path, outputs=None):
        super().__init__()
        g = onnx.load(path).graph
        self.inputs = [i.name for i in g.input]
        self.outputs = outputs or [o.name for o in g.output]
        need, nodes = set(self.outputs), []
        for n in reversed(g.node):  # only what the wanted outputs depend on
            if need & set(n.output):
                nodes.append(n)
                need |= set(n.input)
        self.nodes = [(n.op_type, list(n.input), list(n.output), {a.name: helper.get_attribute_value(a) for a in n.attribute}) for n in reversed(nodes)]
        self.const = {}
        self.names = {}
        for t in g.initializer:
            if t.name in need:
                self._add(t.name, numpy_helper.to_array(t))
        folded = []
        for op, i, o, a in self.nodes:
            if op == 'Constant':
                self._add(o[0], numpy_helper.to_array(a['value']) if 'value' in a else np.asarray(next(iter(a.values()))))
            else:
                folded.append((op, i, o, a))
        self.nodes = folded
        bits = {}
        for op, i, o, a in self.nodes:  # 8-bit MatMul weights back to float, once
            if op == 'MatMulNBits':
                bits[i[1]] = a
        for name, a in bits.items():
            self._dequantise(name, a)

    def _add(self, name, x):
        if x.dtype in (np.float16, np.float32, np.float64) and x.ndim and x.size:
            key = f'w{len(self.names)}'
            self.names[name] = key
            self.register_buffer(key, torch.from_numpy(np.array(x, dtype=np.float32)), persistent=False)
        else:  # shapes, indices, scalars: on the CPU
            x = np.array(x)
            self.const[name] = torch.from_numpy(x.astype(np.float32) if x.dtype.kind == 'f' else x)

    def _dequantise(self, name, a):
        if a['bits'] != 8:
            raise NotImplementedError('only 8-bit MatMulNBits')
        q = self.const[name].float()  # (N, blocks, block size)
        i = next(n for n in self.nodes if n[0] == 'MatMulNBits' and n[1][1] == name)
        if len(i[1]) > 3 and i[1][3]:
            raise NotImplementedError('MatMulNBits with zero points')
        src = i[1][2]
        if src not in self.names:  # the scales are stored as float16 behind a Cast
            src = next(n[1][0] for n in self.nodes if src in n[2])
        scales = getattr(self, self.names[src])
        w = ((q - 128) * scales.view(q.shape[0], q.shape[1], 1)).reshape(q.shape[0], -1)[:, : a['K']]
        self.names[name] = f'w{len(self.names)}'
        self.register_buffer(self.names[name], w.contiguous(), persistent=False)
        del self.const[name]

    def forward(self, *inputs):
        v = dict(self.const)
        v.update({n: getattr(self, k) for n, k in self.names.items()})
        v.update(zip(self.inputs, inputs))
        v[''] = None
        for op, i, o, a in self.nodes:
            r = OPS[op]([v[x] for x in i], a)
            for name, x in zip(o, r if isinstance(r, (tuple, list)) else (r,)):
                v[name] = x
        return [v[n] for n in self.outputs]


def same(x, y):
    """Both on the accelerator when one is: the graphs mix small CPU constants with activations."""
    if x.device != y.device:
        return (x.to(y.device), y) if x.device.type == 'cpu' else (x, y.to(x.device))
    return x, y


def ints(x):
    return [int(k) for k in x.reshape(-1).tolist()]


def binary(f):
    return lambda i, a: f(*same(i[0], i[1]))


def divide(x, y):
    return x / y if x.is_floating_point() else torch.div(x, y, rounding_mode='trunc')


def conv(i, a):
    p = a.get('pads', [0, 0])
    x = F.pad(i[0], (p[0], p[1])) if p[0] != p[1] else i[0]
    return F.conv1d(x, i[1], i[2] if len(i) > 2 else None, a.get('strides', [1])[0], 0 if p[0] != p[1] else p[0], a.get('dilations', [1])[0], a.get('group', 1))


def slice_(i, a):
    x, start, end = i[0], ints(i[1]), ints(i[2])
    axes = ints(i[3]) if len(i) > 3 and i[3] is not None else range(len(start))
    steps = ints(i[4]) if len(i) > 4 and i[4] is not None else [1] * len(start)
    for s, e, ax, st in zip(start, end, axes, steps):
        n = x.shape[ax]
        if st > 0:
            x = x[(slice(None),) * (ax % x.dim()) + (slice(s, min(e, n) if e >= 0 else e, st),)]
        else:
            s, e = (s + n if s < 0 else min(s, n - 1)), (-1 if e < -n else e + n if e < 0 else e)
            x = x.index_select(ax, torch.arange(s, e, st, device=x.device))
    return x


def pad(i, a):
    p, n = ints(i[1]), i[0].dim()
    flat = [k for d in reversed(range(n)) for k in (p[d], p[d + n])]
    while len(flat) > 2 and flat[-2:] == [0, 0]:
        flat = flat[:-2]
    mode = a.get('mode', b'constant').decode()
    return F.pad(i[0], flat) if mode == 'constant' else F.pad(i[0], flat, mode=mode)


def reshape(i, a):
    s = ints(i[1])
    return i[0].reshape([i[0].shape[k] if d == 0 else d for k, d in enumerate(s)])


def resize(i, a):
    if a['mode'] != b'linear' or a['coordinate_transformation_mode'] != b'half_pixel':
        raise NotImplementedError('Resize mode')
    return F.interpolate(i[0], size=ints(i[3])[-1], mode='linear', align_corners=False)


def cast(i, a):
    return i[0].to(DTYPES[a['to']])


def gather(i, a):
    ax = a.get('axis', 0) % i[0].dim()
    idx = i[1].to(i[0].device)
    return i[0].index_select(ax, idx.reshape(-1)).reshape(i[0].shape[:ax] + idx.shape + i[0].shape[ax + 1:])


def reduce_(f):
    def run(i, a):
        ax = a.get('axes') or (ints(i[1]) if len(i) > 1 and i[1] is not None else list(range(i[0].dim())))
        return f(i[0], ax, bool(a.get('keepdims', 1)))
    return run


def unsqueeze(i, a):
    x = i[0]
    for ax in sorted(ints(i[1])):
        x = x.unsqueeze(ax)
    return x


def squeeze(i, a):
    x = i[0]
    for ax in sorted((k % x.dim() for k in ints(i[1])), reverse=True):
        x = x.squeeze(ax)
    return x


def concat(i, a):
    dev = next((x.device for x in i if x.device.type != 'cpu'), i[0].device)
    return torch.cat([x.to(dev) for x in i], a['axis'])


def split(i, a):
    sizes = ints(i[1]) if len(i) > 1 and i[1] is not None else a.get('split')
    return torch.split(i[0], sizes, a.get('axis', 0)) if sizes else torch.chunk(i[0], 2, a.get('axis', 0))


def softmax(i, a):
    return torch.softmax(i[0], a.get('axis', -1))


OPS = {
    'Add': binary(torch.add), 'Sub': binary(torch.sub), 'Mul': binary(torch.mul), 'Div': binary(divide), 'Mod': binary(torch.remainder),
    'Pow': binary(torch.pow), 'Greater': binary(torch.gt), 'Less': binary(torch.lt), 'Equal': binary(torch.eq), 'MatMul': binary(torch.matmul),
    'MatMulNBits': lambda i, a: F.linear(i[0], i[1]),
    'Where': lambda i, a: torch.where(i[0], *same(i[1], i[2])),
    'Cast': cast, 'Shape': lambda i, a: torch.tensor(i[0].shape, dtype=torch.int64), 'Gather': gather, 'Unsqueeze': unsqueeze, 'Squeeze': squeeze,
    'Concat': concat, 'Split': split, 'Slice': slice_, 'Reshape': reshape, 'Pad': pad, 'Resize': resize, 'Softmax': softmax,
    'Transpose': lambda i, a: i[0].permute(a['perm']), 'Identity': lambda i, a: i[0], 'Neg': lambda i, a: -i[0],
    'ConstantOfShape': lambda i, a: torch.full(ints(i[0]), numpy_helper.to_array(a['value']).item() if 'value' in a else 0.0),
    'Expand': lambda i, a: i[0].expand(torch.broadcast_shapes(i[0].shape, tuple(ints(i[1])))), 'Flatten': lambda i, a: i[0].flatten(a.get('axis', 1)),
    'Conv': conv, 'ConvTranspose': lambda i, a: F.conv_transpose1d(i[0], i[1], i[2] if len(i) > 2 else None, a['strides'][0], a.get('pads', [0])[0]),
    'InstanceNormalization': lambda i, a: F.instance_norm(i[0], weight=i[1], bias=i[2], eps=a.get('epsilon', 1e-5)),
    'BatchNormalization': lambda i, a: F.batch_norm(i[0], i[3], i[4], i[1], i[2], False, eps=a.get('epsilon', 1e-5)),
    'LayerNormalization': lambda i, a: F.layer_norm(i[0], i[1].shape, i[1], i[2] if len(i) > 2 else None, a.get('epsilon', 1e-5)),
    'GlobalAveragePool': lambda i, a: i[0].mean(-1, keepdim=True), 'HardSwish': lambda i, a: F.hardswish(i[0]), 'Relu': lambda i, a: F.relu(i[0]),
    'Sigmoid': lambda i, a: torch.sigmoid(i[0]), 'Erf': lambda i, a: torch.erf(i[0]), 'Log': lambda i, a: torch.log(i[0]), 'Sqrt': lambda i, a: torch.sqrt(i[0]),
    'Exp': lambda i, a: torch.exp(i[0]), 'Tanh': lambda i, a: torch.tanh(i[0]),
    'Clip': lambda i, a: torch.clamp(i[0], *(None if x is None else x.item() for x in (i[1:] + [None, None])[:2])),
    'ReduceMean': reduce_(lambda x, ax, k: x.mean(ax, k)), 'ReduceSum': reduce_(lambda x, ax, k: x.sum(ax, k)), 'ReduceMax': reduce_(lambda x, ax, k: x.amax(ax, k)),
}
