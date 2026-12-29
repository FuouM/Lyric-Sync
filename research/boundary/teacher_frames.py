# Runs a trained boundary model once over whole data sets and stores its 100 fps frames beside the audio, so training a student needs no
# teacher in the loop: <dataset>/<name>.f16 (frames, d+1) float16 and <name>.json {audio offset of the entry: its first frame}.
# usage: python research/boundary/teacher_frames.py <run dir> <name> <dataset dir>...
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from student_model import Teacher, TimingTeacher  # noqa: E402

HOP, SR = 160, 16000
CHUNK, PAD, BATCH_S = 20 * SR, 3 * SR, 120  # long recordings run in export_guide.py's windows

run, name, sets = sys.argv[1], sys.argv[2], sys.argv[3:]
dev = torch.device("cuda")
hubert = Teacher("hubert").to(dev)
model = TimingTeacher(run, hubert.dim).to(dev)
for path in sets:
    t0 = time.time()
    index = json.load(open(os.path.join(path, "index.json"), encoding="utf-8"))
    audio = np.memmap(os.path.join(path, "audio.int16"), dtype=np.int16, mode="r")
    first, total, jobs = {}, 0, []
    for e in index:
        first[str(e["offset"])] = total
        T = e["length"] // HOP
        if e["length"] <= CHUNK + 2 * PAD:
            jobs.append((e["offset"], T * HOP, 0, T, total))
        else:
            for a in range(0, T * HOP, CHUNK):
                lo, hi = max(0, a - PAD), min(T * HOP, a + CHUNK + PAD)
                jobs.append((e["offset"] + lo, hi - lo, (a - lo) // HOP, (min(a + CHUNK, T * HOP) - a) // HOP, total + a // HOP))
        total += T
    out = np.memmap(os.path.join(path, name + ".f16"), dtype=np.float16, mode="w+", shape=(total, model.model.d + 1))
    jobs.sort(key=lambda j: j[1])
    while jobs:
        longest = jobs[-1][1]
        batch = [jobs.pop() for _ in range(min(len(jobs), max(1, BATCH_S * SR // longest)))]
        wav = np.zeros((len(batch), longest), dtype=np.float32)
        for row, (at, n, _, _, _) in zip(wav, batch):
            row[:n] = audio[at: at + n] / 32768.0
        x = torch.from_numpy(wav).to(dev)
        frames = model.frames(x, hubert.states(x)).half().cpu().numpy()
        for f, (_, _, skip, n, to) in zip(frames, batch):
            out[to: to + n] = f[skip: skip + n]
    out.flush()
    json.dump(first, open(os.path.join(path, name + ".json"), "w"))
    print("%s: %.1f h, %d frames, %.0f s" % (path, total / 360000, total, time.time() - t0), flush=True)
