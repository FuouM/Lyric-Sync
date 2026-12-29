# AstraF0's pitch and confidence (10 ms frames) of every song of a training manifest, as float32 [hz..., confidence...], for alt_pitch.ts.
# Needs the astraf0 package (pip install astraf0). usage: python research/eval/astraf0_dump.py <training manifest> <out dir>
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
from astraf0 import AstraF0

manifest, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
model = AstraF0().to("cuda" if torch.cuda.is_available() else "cpu")
for s in json.load(open(manifest, encoding="utf-8"))["songs"]:
    ws = os.path.join(os.path.dirname(os.path.abspath(manifest)), s["workspace"])
    vocal = os.path.join(ws, json.load(open(os.path.join(ws, "lyricsync.json"), encoding="utf-8"))["vocal"])
    x, sr = sf.read(vocal, dtype="float32", always_2d=True)
    hz, conf = model(torch.from_numpy(x.mean(1)), sr, threshold=-1.0)
    np.concatenate([hz.cpu().numpy(), conf.cpu().numpy()]).astype("<f4").tofile(os.path.join(out, s["id"] + ".f32"))
    print(s["id"], hz.numel())
