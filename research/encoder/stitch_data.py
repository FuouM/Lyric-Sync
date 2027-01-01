# The vocals the connectors are trained on, as wav files: the loudest minute of 80 MUSDB18 training songs, and 40 minutes of GTSinger's Japanese
# singing, clips joined per song with 0.3 s between them. No test song of ours is in it.
# usage: python stitch_data.py <out folder>
import json, random, sys
from pathlib import Path
import numpy as np, soundfile as sf

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
rng = random.Random(0)
index = json.load(open('.cache/musdb_train_ds/index.json')); mm = np.memmap('.cache/musdb_train_ds/audio.int16', np.int16, 'r')
rng.shuffle(index)
for k, e in enumerate(index[:80]):
    x = np.array(mm[e['offset']:e['offset'] + e['length']])
    power = np.add.reduceat(x.astype(np.float64) ** 2, np.arange(0, len(x), 16000))
    i = int(np.convolve(power, np.ones(60), 'valid').argmax()) * 16000 if len(power) > 60 else 0
    sf.write(out / f'musdb_{k:03}.wav', x[i:i + 60 * 16000], 16000, 'PCM_16')
songs = {}
for f in sorted(Path('.cache/gtsinger/Japanese').rglob('*.wav')):
    if 'Speech' not in str(f):
        songs.setdefault(f.parent, []).append(f)
folders = sorted(songs); rng.shuffle(folders)
total = k = 0
for d in folders:
    parts, n = [], 0
    for f in songs[d]:
        x, sr = sf.read(f, dtype='float32', always_2d=True)
        parts += [x.mean(1), np.zeros(int(0.3 * sr), np.float32)]; n += len(x)
        if n > 60 * sr:
            break
    sf.write(out / f'gts_{k:03}.wav', np.concatenate(parts), sr, 'PCM_16'); k += 1
    total += n / sr
    if total > 2400:
        break
print(f'80 MUSDB songs, {k} Japanese songs of {len(folders)}, {total / 60:.0f} min')
