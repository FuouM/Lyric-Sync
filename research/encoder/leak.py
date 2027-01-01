# How much of the shared encoder's outputs a replacement explains on the loudest 30 s of each song, per song group: songs it was fitted on stand out.
# usage: python leak.py <old.onnx> <new.onnx> 16000   (the last: sample rate of .cache/musdb_train_ds/audio.int16)
import json, sys, glob, time
import numpy as np, onnxruntime as ort, soundfile as sf
from scipy.signal import resample_poly
o = ort.SessionOptions(); o.intra_op_num_threads = 6
A, B = (ort.InferenceSession(p, o, providers=['CPUExecutionProvider']) for p in sys.argv[1:3])
N = 30 * 44100
def best(x):
    e = np.add.reduceat(x.astype(np.float64) ** 2, np.arange(0, len(x), 44100)); c = np.convolve(e, np.ones(30), 'valid')
    i = int(c.argmax()) * 44100 if len(c) else 0
    return x[i:i + N]
def wav(p):
    x, sr = sf.read(p, dtype='float32', always_2d=True); x = x.mean(1)
    return best(x if sr == 44100 else resample_poly(x, 147, 160).astype(np.float32))
ids = json.load(open('.cache/musdb/songs.json'))
groups = {'MUSDB test, tuning half': [(i, f'.cache/musdb/songs/{i}/vocal.wav') for i in ids[::2]], 'MUSDB test, held-out half': [(i, f'.cache/musdb/songs/{i}/vocal.wav') for i in ids[1::2]]}
ix = json.load(open('.cache/musdb_train_ds/index.json')); mm = np.memmap('.cache/musdb_train_ds/audio.int16', np.int16, 'r')
RATE = int(sys.argv[3])
def train(e):
    x = mm[e['offset']:e['offset'] + e['length']].astype(np.float32) / 32768
    return best(x if RATE == 44100 else resample_poly(x, 44100 // np.gcd(44100, RATE), RATE // np.gcd(44100, RATE)).astype(np.float32))
groups['MUSDB training songs'] = [(e['id'], e) for e in ix[::4]]
for g, songs in groups.items():
    r, t = [], [0, 0]
    for name, s in songs:
        x = train(s) if isinstance(s, dict) else wav(s)
        t0 = time.time(); a = A.run(None, {'waveform': x[None]}); t1 = time.time(); b = B.run(None, {'waveform': x[None]}); t2 = time.time()
        t[0] += t1 - t0; t[1] += t2 - t1
        y, p = a[2].reshape(-1, 768), b[2].reshape(-1, 768)
        u, q = np.asarray(a[0]).reshape(-1, a[0].shape[-1]), np.asarray(b[0]).reshape(-1, a[0].shape[-1])
        f = lambda y, p: 1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()
        r.append((f(y, p), f(u, q), name))
    v = np.array([[q[0], q[1]] for q in r])
    print(f'{g}: {len(r)} songs, boundary mix {v[:,0].mean():.3f} sd {v[:,0].std():.3f}, units {v[:,1].mean():.3f} sd {v[:,1].std():.3f}; s per 30 s, 6 threads: {t[0]/len(r):.2f} -> {t[1]/len(r):.2f}', flush=True)
    print('   ', ' '.join(f'{n[:12]}={z:.2f}' for _, z, n in sorted(r, key=lambda q: -q[1])), flush=True)
