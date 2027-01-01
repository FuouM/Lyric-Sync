# Runs stitch_encoder.py on 6 CPU threads, and keeps what the shared encoder gives in a folder so that a second front does not compute it again.
# usage: python stitch_cpu.py <stitch_encoder.py> <cache folder> <the arguments of stitch_encoder.py>
import hashlib, os, runpy, sys, time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import numpy as np, onnxruntime as ort, torch
torch.set_num_threads(6)

script, cache = sys.argv[1], Path(sys.argv[2])
cache.mkdir(parents=True, exist_ok=True)
sys.argv = [script, *sys.argv[3:]]
Real = ort.InferenceSession
spent = {}


class Session:
    def __init__(self, model, *_, **__):
        o = ort.SessionOptions(); o.intra_op_num_threads = 6
        self.s = Real(model, o, providers=['CPUExecutionProvider'])

    def get_outputs(self):
        return self.s.get_outputs()

    def run(self, names, feed):
        big = names and 'encoder/boundary' in names and len(names) == 3 and any('layers.11' in n for n in names)
        t = time.time()
        if big:
            f = cache / (hashlib.sha1(feed['waveform'].tobytes()).hexdigest() + '.npz')
            if f.exists():
                z = np.load(f)
                out = [z[str(i)].astype(np.float32) for i in range(3)]
            else:
                out = self.s.run(names, feed)
                np.savez(f, **{str(i): v.astype(np.float16 if i < 2 else np.float32) for i, v in enumerate(out)})
        elif names and len(names) in (1, 6):  # a front: kept too, per front
            f = cache / (hashlib.sha1(next(iter(feed.values())).tobytes()).hexdigest() + f'.front{len(names)}.npz')
            if f.exists():
                z = np.load(f)
                out = [z[str(i)] for i in range(len(names))]
            else:
                out = self.s.run(names, feed)
                np.savez(f, **{str(i): v.astype(np.float16) for i, v in enumerate(out)})
        else:
            out = self.s.run(names, feed)
        k = 'shared encoder' if big else 'front and checks'
        n, s = spent.get(k, (0, 0)); spent[k] = (n + 1, s + time.time() - t)
        return out


ort.InferenceSession = Session
ort.get_available_providers = lambda: ['CPUExecutionProvider']
t0 = time.time()
runpy.run_path(script, run_name='__main__')
print('total %.0f s;' % (time.time() - t0), ', '.join('%s %d runs %.2f s each' % (k, n, s / n) for k, (n, s) in spent.items()))
