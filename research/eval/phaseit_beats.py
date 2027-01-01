# Beats of PhaseIt (huggingface.co/alluja/PhaseIt, Apache-2.0) for a list of mixes, with the decoder of its repository. The repository lacks its
# spectrogram code; this is the recipe of the author's Rust port (Alluja-LLC/rekord-ripper, src/phaseit/audio.rs).
# usage: python research/eval/phaseit_beats.py <phaseit.onnx> <PhaseIt checkout>/src <mixes.json: {id: path}> <out.json> [cpu]
import json
import sys
import time

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf

model, code, mixes, out = sys.argv[1:5]
sys.path.insert(0, code)
from phaseit.decode.pll_grid import decode_phaseit_grid  # noqa: E402

SR, HOP = 22050, 441


def features(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = librosa.resample(x.mean(1), orig_sr=sr, target_sr=SR)
    active = x[np.abs(x) >= np.abs(x).max() * 10 ** (-45 / 20)]
    x = x * min(30.0, 10 ** (-14 / 20) / max(1e-6, float(np.sqrt(np.mean(active.astype(np.float64) ** 2)))))
    loud = np.abs(x) > 0.98
    x[loud] = np.sign(x[loud]) * (0.98 + 0.02 * np.tanh((np.abs(x[loud]) - 0.98) / 0.02))
    mels = [np.log1p(1000 * librosa.feature.melspectrogram(y=x, sr=SR, n_fft=n, hop_length=HOP, power=1.0, n_mels=128, fmin=30, fmax=11000, pad_mode="reflect")) for n in (2048, 256)]
    T = min(m.shape[1] for m in mels)
    return np.stack([m[:, :T] for m in mels])[None].astype(np.float32)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


session = ort.InferenceSession(model, providers=["CPUExecutionProvider"] if "cpu" in sys.argv else ["CUDAExecutionProvider", "CPUExecutionProvider"])
names = [o.name for o in session.get_outputs()]
result = {}
for song, path in json.load(open(mixes, encoding="utf-8")).items():
    mel = features(path)
    t0 = time.time()
    o = {n: v[0] for n, v in zip(names, session.run(None, {"mel": mel}))}
    spent = time.time() - t0
    meter = np.exp(o["meter_logit"] - o["meter_logit"].max(0))
    grid = decode_phaseit_grid(o["phase_beat"], o["phase_bar"], o["phase_phrase"], o["log_tempo"], sigmoid(o["anchor_logit"]), sigmoid(o["elasticity_logit"]),
                               sigmoid(o["beat_logit"]), sigmoid(o["downbeat_logit"]), meter / meter.sum(0), mode="auto")
    result[song] = {"beats": [b.time_sec for b in grid.beats], "downbeats": [b.time_sec for b in grid.beats if b.beat_number == 1], "bpm": grid.median_bpm,
                    "regime": grid.regime, "meter": grid.dominant_meter, "anchors": grid.anchors_sec, "seconds": spent}
    print(song, grid.regime, "%.2f BPM" % grid.median_bpm, "meter", grid.dominant_meter, "%d changes" % len(grid.anchors_sec), "%.1f s" % spent)
json.dump(result, open(out, "w"))
