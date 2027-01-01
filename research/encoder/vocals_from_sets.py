# Writes the 16 kHz vocals of the boundary data sets as wav files for distill_encoder.py cache: <out>/<set>/<song>/<n>.wav, one folder per song.
# The MUSDB18 part is its training songs, so the 45 benchmark songs stay out.
# usage: python research/encoder/vocals_from_sets.py <out> <data set dir>[@<hours>] ...
import json
import os
import random
import re
import sys

import numpy as np
import soundfile as sf

out = sys.argv[1]
for spec in sys.argv[2:]:
    path, _, hours = spec.partition("@")
    index = json.load(open(os.path.join(path, "index.json"), encoding="utf-8"))
    audio = np.memmap(os.path.join(path, "audio.int16"), dtype=np.int16, mode="r")
    songs = {}
    for e in index:
        songs.setdefault(" ".join(filter(None, (e.get("singer", ""), e.get("song", e["id"])))), []).append(e)
    names = sorted(songs)
    random.Random(0).shuffle(names)
    left = float(hours) * 3600 * 16000 if hours else float("inf")
    total = 0
    for name in names:
        if total >= left:
            break
        folder = os.path.join(out, os.path.basename(path), re.sub(r"[^\w-]+", "_", name))
        os.makedirs(folder, exist_ok=True)
        for k, e in enumerate(songs[name]):
            file = os.path.join(folder, "%04d.wav" % k)
            total += e["length"]
            if not os.path.exists(file):
                sf.write(file, audio[e["offset"]: e["offset"] + e["length"]], 16000, subtype="PCM_16")
    print("%s: %d songs, %.1f h" % (path, len(os.listdir(os.path.join(out, os.path.basename(path)))), total / 16000 / 3600), flush=True)
