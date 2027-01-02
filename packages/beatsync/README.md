# beatsync

Fast, robust beat and downbeat tracking for music audio using the **Beat This!** RoFormer model running locally via ONNX Runtime.

## Features

- **Local Inference**: Bundles the CPJKU Beat This! RoFormer ONNX model (~79 MB) and precomputed Slaney Mel filterbank (`mel_fb_513x128.bin`). No Python runtime, external API, or cloud service needed.
- **Accurate Rhythmic Tracking**: Extracts framewise beat and downbeat probabilities at 50 fps (20 ms resolution) and regularizes them with Viterbi Dynamic Programming tempo priors to prevent octave-jumps and skipped syncopations.
- **Dual Support**: Works out of the box in both Node.js (>=20) and Bun.
- **Flexible Audio Loading**: Directly parses 16/24/32-bit PCM integer and 32-bit float WAV files with built-in mono downmixing and polyphase resampling; every other audio format is decoded through `ffmpeg`, which must then be installed (a clear error otherwise).

## Installation

```bash
npm install beatsync
```

## CLI Usage

```bash
# --bpm is required: the song's approximate tempo
beatsync song.wav --bpm 120

# With a first downbeat hint
beatsync song.wav --bpm 120 --first-downbeat 0.32

# Output machine-readable JSON to stdout
beatsync song.wav --bpm 120 --json

# Output to JSON file
beatsync song.wav --bpm 120 --out timing.json

# Exact tempo, no beat tracking: a beat every 0.5 s from bar 1 at 0.32 s
beatsync song.wav --bpm 120 --exact-bpm --first-downbeat 0.32
```

### CLI JSON Contract

```json
{
  "v": 1,
  "model": "beat_this",
  "duration": 194.261,
  "bpm": 200.0,
  "beat_period": 0.30000,
  "beats": [0.000, 0.320, 0.620, 0.920, 1.220],
  "downbeats": [0.320, 1.500, 2.700, 3.920, 5.120]
}
```

## Programmatic API

```typescript
import {
  trackBeats,
  BeatTracker,
  parseWav,
  loadAudioFile,
  postprocessBeats,
  type BeatAnalysis,
} from 'beatsync';

// 1. One-shot tracking from audio path
const analysis: BeatAnalysis = await trackBeats('song.wav', {
  targetBpm: 120,
  firstDownbeat: 0.32,
});

console.log(analysis.bpm);         // e.g. 120.0
console.log(analysis.beatPeriod);  // e.g. 0.50000
console.log(analysis.beats);       // number[] in seconds
console.log(analysis.downbeats);   // number[] in seconds
console.log(analysis.durationSec); // Audio duration in seconds

// 2. From in-memory PCM audio
const analysisFromPcm = await trackBeats({
  samples: myFloat32Array,
  sampleRate: 44100,
  channels: 2,
}, { targetBpm: 120 });

// 3. Stateful BeatTracker class
const tracker = new BeatTracker({
  targetBpm: 120,
  device: 'gpu', // 'gpu' (default; DirectML on Windows, CPU where no GPU provider exists) | 'cpu'
});
await tracker.init();
const result = await tracker.trackFile('song.wav', 0.32);
```

## Audio features (`features.json` v1)

`beatsync features` writes envelopes for video tools. No model runs: it is plain signal processing.

```bash
beatsync features song.wav --vocal vocal.wav [--drums drums.wav] [--bass bass.wav] [--other other.wav] \
  [--kick kick.wav] [--snare snare.wav] [--hat hat.wav] --out features.json
```

```typescript
import { computeFeatures } from 'beatsync';
const doc = await computeFeatures('song.wav', { vocal: ['vocal.wav'] }, { kick: ['kick.wav'], snare: ['snare.wav'] });
```

```json
{ "v": 1, "fps": 100, "envelopes": { "rms": [], "low": [], "mid": [], "high": [], "vocal": [] }, "onsets": { "kick": [[0.512, 1], [0.934, 0.87]] } }
```

- **Frames:** 100 per second. Frame `f` covers the samples `[floor(f * sr / 100), floor((f + 1) * sr / 100))` of each file at its own sample rate `sr`. The length of every envelope is `ceil(mix samples * 100 / mix sample rate)`. The last frame can be partial. A frame after the end of a stem is 0.
- **`rms`:** RMS of the mono mix (mean of the channels) in each frame.
- **`low`, `mid`, `high`:** band magnitude of the mix. The mix is resampled to 22050 Hz. A 1024-point Hann-window FFT is centred on each frame centre. Band magnitude is `sqrt(sum |X(k)|^2)` over the bins of the band: low 20-250 Hz, mid 250-4000 Hz, high 4000-11025 Hz (`BAND_EDGES_HZ`).
- **`vocal`, `drums`, `bass`, `other`:** RMS of each stem file, as for `rms`. Several files of one stem key are added. A stem key without files is not in the output.
- **Normalization:** each envelope is divided by its own maximum and rounded to 4 decimals. The maximum is 1. A silent input gives zeros.
- **`onsets`:** `kick`, `snare`, `hat` from isolated drum stems (`--kick`, `--snare`, `--hat`). Each is a list of `[time s, strength 0..1]` pairs, sorted by time, both rounded to 3 decimals. Several files of one key are added sample by sample. A key without files is not written. A silent stem gives an empty list. The method (`detectOnsets` in `src/onsets.ts`, settings in `ONSET_DEFAULTS`):
  1. `hat` only: 2nd-order Butterworth high-pass at 3000 Hz.
  2. Energy every 2 ms: the mean square of the last 10 ms (`hat`: 6 ms). Level in dB relative to the maximum energy of the stem, with a floor at -60 dB.
  3. Rise: the level now minus the level one window earlier, when positive.
  4. Peak: a local maximum of the rise, at least 6 dB above the median rise of the 0.5 s around it, with a level of at least -30 dB.
  5. Time: the first frame after the lowest level before the peak where the level is 3 dB above that lowest level (the attack).
  6. Minimum gap: 70 ms for `kick` and `snare`, 40 ms for `hat`. Inside the gap, only the onset with the larger rise stays.
  7. Strength: the peak amplitude of the hit in the 30 ms after its attack (its own level, also over the ringing tail of the hit before it), divided by the largest value of the stem.

## Model Details

- **Model**: Beat This! (RoFormer architecture for music beat and downbeat tracking) developed by CPJKU.
- **Format**: ONNX Runtime model export (`beat_this.onnx`, ~79 MB) with Slaney 128-bin log-mel filterbank (`mel_fb_513x128.bin`).
- **Location**: the models ship inside the package (`models/` next to `dist/`) and are resolved relative to the package root. There is no download step, environment variable or model-path option.
- **Source**: weights are the published Beat This! checkpoint converted to ONNX; see the upstream project for the model card and its license terms before redistributing.

## Parameters

- `--bpm` / `targetBpm` (required): the song's approximate tempo. It is a tight prior: beat spacing is confined to about +/-12% of it, so a wrong value yields wrong beats. There is deliberately no default.
- `tempoChanges` (optional, API only): `[{ at: seconds, bpm }]`, strictly increasing in `at`, each `at` > 0. From each `at` the prior is that tempo, so a song that changes tempo in steps (120 BPM, then 150 from 20 s) is tracked correctly past the ±12% window of the first tempo. A beat pair that straddles a change expects the geometric mean of the two spacings. Without it the whole song uses `targetBpm`.
- Trying tempo priors again: the model run is the slow step. `new BeatTracker({ targetBpm }).trackLogitsFile(path)` (or `trackLogits(samples)`) returns the model's per-frame beat and downbeat logits (`BeatLogits`); `beatsFromLogits(logits, { targetBpm, tempoChanges, firstDownbeat })` turns them into the same `BeatAnalysis` as `trackBeats` in milliseconds. Keep the logits to re-fit the beats as the tempo map changes (the lyricsync editor does).
- `beatPins` (optional, with `beatsFromLogits`): `[{ beat, at }]`, increasing in both: beat number `beat` (0 = the first beat) is at `at` seconds. Pinned beats are exact; the beats between two pins (and before the first) are re-fitted with their count kept, the tempo between two pins being the one they imply (±12 %); after the last pin the tracker continues with the tempo prior. Pins that leave no room for the beats between them throw. Validate with `checkBeatPins`.
- `--first-downbeat` / `firstDownbeat` (optional): seconds; aligns downbeat phase to the beat nearest this time. Beat times are unchanged.
- `--exact-bpm` / `exactBeatGrid(bpm, firstDownbeat, durationSec)` (optional): no model run. `--bpm` is the exact tempo: beat k is at `--first-downbeat` (bar 1, default 0) + k · 60 / bpm for every beat in the song, including the pickup beats before bar 1 down to 0 s; every 4th beat from bar 1 is a downbeat. Times are rounded to 1e-6 s, `model` is `"fixed"`, `bpm` is the tempo given and `beat_period` is 60 / bpm unrounded. Only the audio's duration is read.
- `--device` / `device` (optional): `gpu` (default) or `cpu`. `gpu` uses the GPU provider of the platform's onnxruntime-node build (DirectML on Windows; CUDA where the build has it) and runs on the CPU where there is none. Beat and downbeat times are the same on both (checked on a 194 s song).

## Verified behaviour

Against the reference implementation this package was extracted from, beat and downbeat counts are identical on three full songs (648, 357 and 457 beats) and every beat agrees within one tracker frame (20 ms); 2-5% of beats sit exactly one frame away. The difference is deliberate: WAV input is always decoded and resampled natively, so results never depend on which tools are installed (the reference resampled through ffmpeg when it happened to be present). Non-WAV input requires `ffmpeg` and fails with its own error message otherwise. Run the tests:

```bash
bun test tests/unit     # WAV parsing, resample, spectrogram, postprocess, feature envelopes
bun test tests/e2e      # real-model inference on a synthesized 120 BPM click track
```

## Tap tempo

`src/tap.ts` turns taps on a song into beats and a tempo, and `src/hits.ts` finds the drum hits and notes that taps are put on. They need
no model and import nothing else, so a browser can load them on their own. Lyric-Sync's new-song wizard and Probable Audio Editor both
use them. Each app makes its own bars from the beats, and brings its own FFT for `findHits`.
