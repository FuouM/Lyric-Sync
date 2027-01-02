# Lyric-Sync Research & Training Workbench

This directory contains the machine learning pipelines, dataset extraction tools, and benchmark harnesses used to train and evaluate Lyric-Sync's models.

---

## Structure

- **`boundary/`**: Syllable-boundary model architecture (mHuBERT-147 backbone + GRU head), PyTorch training loops, and INT8/FP16 ONNX graph export.
- **`ritsu/`**: Japanese singing database (Namine Ritsu Normal) conversion, mora segmentation, and fine-tuning dataset generation.
- **`eval/`**: Accuracy evaluation harnesses against calibrated ground truth (`bench4.ts`, `lyricsync_bench.ts`).

---

## 1. Boundary Model Training

The boundary model finds syllable onsets and offsets. It is trained on GTSinger and fine-tuned on Namine Ritsu.

### Training from scratch (GTSinger):
```bash
python research/boundary/train_boundary.py --out .cache/boundary_model/run1 --data .cache/gtsinger_ds_full
```

### Fine-tuning with Namine Ritsu:
```bash
python research/boundary/train_boundary.py \
  --init .cache/boundary_model/prod/best.pt \
  --data .cache/gtsinger_ds_full,.cache/ritsu_ds@0.3 \
  --lr 3e-4 \
  --eval-every 500 \
  --patience 4 \
  --out .cache/boundary_model/ft_ritsu1
```

### Exporting to ONNX:
Export the PyTorch `.pt` checkpoint to INT8 weight-only ONNX graphs (`frames.onnx`, `queries.onnx`, `config.json`):
```bash
python research/boundary/export_onnx.py \
  .cache/boundary_model/prod/best.pt \
  packages/lyricsync/models/boundary \
  --weights int8 \
  --check <path-to-test-vocal.wav>
```

### The shipped model: a head on HubertFA's encoder
The app runs `chinese-hubert-base` over every song for the forced aligners, so the boundary model is a small head on it, taught by the previous model (`shipped` below). Its checkpoints are in the release `boundary-checkpoints-v1`.
```bash
# Teacher: the previous model, rebuilt from its ONNX files (release models-v2: lyricsync.boundary.frames.*.onnx, lyricsync.boundary.queries.onnx)
python research/boundary/onnx_to_checkpoint.py <dir with the previous boundary ONNX files> .cache/shipped <vocal.wav>
python research/boundary/fetch_musdb.py .cache/musdb_train_ds --test-zip .cache/musdb/musdb18.zip
python research/boundary/teacher_frames.py .cache/shipped shipped .cache/gtsinger_ds_full .cache/ritsu_ds .cache/musdb_train_ds

ARGS="--encoder frozen:cnhubert --data .cache/gtsinger_ds_full,.cache/ritsu_ds@0.2 --teacher .cache/shipped --frames shipped --stems .cache/musdb_train_ds"
python research/boundary/train_student.py --out .cache/long/cnhubert --steps 3000 $ARGS
python research/boundary/train_student.py --out .cache/long/cnhubert_emd --steps 1500 --lr 3e-4 --emd 0.05 --init .cache/long/cnhubert/best.pt $ARGS
python research/boundary/export_shared.py .cache/long/cnhubert_emd/best.pt <hubert-base/encoder.onnx without the boundary output> <out models dir> <44.1 kHz vocal.wav>
```
`distill_fast.py` compares teachers on a small fixed pool of crops in minutes. What was learned with it and with the long runs (45 MUSDB18 test songs, mean word-start error; previous model 70.5 ms):

- Copying the previous boundary model's outputs helps; copying raw HuBERT or MERT layers does not.
- Encoders trained from scratch (4 to 8 conformer blocks, 7 to 11M parameters) match the teacher on validation but not on real songs (73.0 ms at best).
- The head on the frozen encoder gets 68.1 to 68.4 ms over three runs, two of them independent, and 69.1 ms in the app.
- A log-mel level averaged over all frames of a window shifts with its silence. Taking it from the sung frames only gained 2 ms.

---

## 2. Japanese Singing Database (Namine Ritsu)

Prepares the 50-song Namine Ritsu Japanese database for evaluation and fine-tuning:

1. **Extract mora-aligned song projects:**
   ```bash
   bun research/ritsu/build_ritsu.ts
   ```
2. **Build boundary training set (.cache/ritsu_ds):**
   ```bash
   python research/ritsu/build_ritsu_ds.py
   ```
3. **Pre-compute evidence workspaces:**
   ```bash
   bun research/ritsu/prepare_ritsu.ts
   ```
4. **Evaluate solver performance by mora phonetic category:**
   ```bash
   bun research/ritsu/analyze_ritsu.ts
   ```

---

## 3. Benchmarks & Evaluation

### English benchmark, MUSDB18 test songs (`musdb_bench.ts`):
`musdb_build.py` makes the songs, `musdb_bench.ts prepare` their evidence, `musdb_bench.ts run` the table. `--guide <dir>` compares boundary models, `--alt` pitch models. `ablate_models.ts` does the same on songs with calibrated syllables (the annotated songs, Ritsu).

`musdb_pinned.ts` pins both ends of every line and scores the words inside. `tune_guided.ts` sweeps the guided solver's constants for a boundary model on worker threads (a few seconds per setting); it chooses on one half of the songs and reports the other half with `eval`.

`tune_guided.ts` also scores pinned lines, reaches the whole-song aligner's constants, and can take a pitch model's output away or replace it (see its header). To compare models that change the evidence, prepare a second copy of the workspaces with `reprepare.ts <manifest> <name>` and run the tools with `WS=<name>` and guide dir `app`.

### Smaller models tried in January 2027

| Candidate | In place of | Result |
|---|---|---|
| 8-bit shared encoder (`boundary/quantize_encoder.py`) | 16-bit | the same timing, 189 -> 109 MB: shipped |
| no Swift-F0 | | the same timing, but 0.1 MB and 0.9 s of CPU time, and the trained weights use it: kept |
| no HarmoF0 (24 s of CPU time for a 194 s song) | | better on clean vocals, worse on the three separated stems (the Japanese one, free: 26.2 -> 28.5 ms): kept |
| [AstraF0](https://github.com/KdaiP/AstraF0), 4 MB (`eval/astraf0_onnx.ts`, `eval/alt_pitch.ts`) | RMVPE, 181 MB | the same timing, but an octave too high on 32% of the syllables of breaked, against its vocal MIDI (right key: 54%, RMVPE 85%): not for `transcribe` |
| [dettato](https://huggingface.co/kobimusic/dettato) | RMVPE in `transcribe` | right key on 67% of the same syllables, 25% an octave too high |
| [PhaseIt](https://huggingface.co/alluja/PhaseIt) (`eval/phaseit_beats.py`) | Beat This! | exact on the two songs with a known constant tempo (1 and 4 ms off, the tempo not given), but it loses 13 of 648 beats on breaked, and the annotated songs get 2 to 8 ms worse |
| [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) English encoder, 57 M weights (`boundary/probe_tinyasr.py`) | the shared encoder | see below |

**TinyASR.** The same small network on the frozen features of both encoders, 5 folds over the 45 MUSDB18 test songs (`eval/vowel_labels.ts` makes the vowel labels):

| Encoder | Word starts F1, 20 ms | Word starts F1, 50 ms | Right vowel, 16 classes |
|---|---|---|---|
| chinese-hubert-base (shipped) | 51.0 | 71.3 | 54.9% |
| TinyASR `en-es-it-pt` | **62.1** | **81.2** | **71.3%** |

Its greedy transcription of the same vocals has a word error rate of 29.0% (median song 26%). Its Japanese checkpoint (`ja`) is measured under Lyrics drafts only.

**TinyASR through the solver: not a replacement.** Real heads on its features (`boundary/train_aligner.py`, `train_student.py --encoder frozen:tinyasr`, `boundary/export_tinyasr.py`), 22 held-out MUSDB songs, nothing pinned, mean word start error with each word capped at 1 s (`eval/swap_evidence.ts`):

| From TinyASR | Error |
|---|---|
| nothing (shipped models) | 58.2 ms |
| everything | 83.3 ms |
| everything but the phones | 73.4 ms |
| only the boundary model | 56.1 ms (-4.6 to +0.3), but it needs a second encoder (about 75 MB) |

The solver is tuned to the shipped phone probabilities. That is why the encoder is now distilled behind the real heads instead (`encoder/`).

### The shared encoder distilled to 10.9 MB: not good enough yet

`encoder/distill_encoder.py train --size m --steps 12000 --head-from 5000` on 15.3 h of vocals (MUSDB18 training songs 7.2 h, GTSinger 6.1 h, Ritsu 2 h), 8-bit export, nothing pinned, each word capped at 1 s:

| Songs | Shipped encoder (109 MB) | Small one | Small one, silence rule |
|---|---|---|---|
| 2 annotated | 20.6 ms | 25.9 ms | 22.0 ms |
| 23 MUSDB tuning songs | 78.9 ms | 85.9 ms | 86.3 ms |
| 22 held-out MUSDB songs | 58.0 ms | | 67.3 ms (+2.0 to +19.9 worse) |

- On the tuning songs the loss is in the whole-song alignment: with that part from the shipped encoder they give 77.7 ms. The held-out songs are then still 4.6 ms worse.
- It hears phones in digital silence. The silence rule (`encoder/silence_gate.patch`: frames 60 dB under the loudest are silence) repairs breaked_retro only. The held-out run applied it to the phone scores alone, not to the whole-song alignment.
- Agreement on unseen songs stopped rising near step 6,000 while the training loss kept falling: probably too little data.
- **Screen on all 23 tuning songs, not on 6.** The first 6 are easy (53.9 ms) and showed no loss. Preparing takes 3.3 s per song: `quick_evidence.ts <name> 99`, then `swap_evidence.ts <name> 99`. `HELD=1` on both runs the held-out songs.
- Three held-out songs were looked at to find the cause (Carlos_Gonzalez, Easton_Ellises_Baumi, PR_Happy_Daze), so they are no longer a clean test.

Not tried: the unused GTSinger recordings (about 8 h English, 5 h Japanese), pitch-shifted and sped-up MUSDB vocals, silent crops, and the 7-layer student (`--student layers`, about 77 MB).

A finer boundary grid does not help by itself: the boundary model's curve resampled to 20, 5 and 2.5 ms gives 58.5, 58.1 and 58.1 ms on the held-out songs, against 58.2 ms at its own 10 ms.

### Whisper tiny or TinyASR behind a connector, trained on clean data

The next section tests a ready-made file of unknown training data. Here both connectors are trained by us on the same vocals, none of them a test song: the loudest minute of 80 MUSDB18 training songs and 41 minutes of GTSinger's Japanese singing (`encoder/stitch_data.py`), 1200 steps, about 6 minutes each on 6 CPU threads (`encoder/stitch_encoder.py`, with the GPU hidden). The front encoders and the heads stay frozen. Nothing pinned, prepared on the CPU, each error capped at 1 s:

| Songs | Shipped encoder (109 MB) | Whisper tiny (18 MB) | TinyASR English (75 MB) |
|---|---|---|---|
| 2 annotated | 20.6 ms | 20.3 ms | 21.5 ms |
| 23 MUSDB tuning songs | 78.9 ms | 78.9 ms (-5.0 to +6.7) | 74.8 ms (-8.6 to -0.1) |
| 22 MUSDB held-out songs | 58.2 ms | 57.7 ms (-4.5 to +4.2) | 60.1 ms (-5.1 to +11.1) |
| meltdown (Japanese, Vocaloid, timed from its VSQ) | 32.3 ms | 35.4 ms | 31.7 ms |
| meltdown, line ends | 27.5 ms | 92.4 ms | 74.0 ms |
| suika_retro (Japanese) | 24.6 ms | 24.3 ms | 25.7 ms |
| 10 Ritsu songs (Japanese, synthetic voice) | 6.6 ms | 6.75 ms (-0.3 to +0.5) | 7.5 ms (+0.3 to +1.7) |

**More singing, on the GPU.** 2.5 minutes of each of the 100 MUSDB18 training songs and 160 minutes of GTSinger's Japanese (`stitch_data.py <out> 100 2.5 160 2.5`), 4000 steps (under 2 minutes; listening takes 3 to 7). The TinyASR fronts got 5 of the 6.9 hours, to save memory. One TinyASR model covers one group of languages; no model of theirs has both English and Japanese:

| Songs | Shipped encoder (109 MB) | Whisper tiny (18 MB) | TinyASR `en-es-it-pt` (75 MB) | TinyASR `ja` (81 MB) |
|---|---|---|---|---|
| 2 annotated | 20.6 ms | 20.8 ms | 20.5 ms | 22.2 ms |
| 23 MUSDB tuning songs | 78.9 ms | 76.9 ms (-6.2 to +2.0) | 77.8 ms (-4.8 to +2.7) | 76.0 ms (-6.2 to +0.1) |
| 22 MUSDB held-out songs | 58.2 ms | **57.5 ms** (-6.6 to +4.2) | 61.4 ms (-2.0 to +11.2) | |
| meltdown | 32.3 ms | 32.2 ms | 31.0 ms | 31.8 ms |
| meltdown, line ends | 27.5 ms | 69.5 ms | 68.0 ms | 71.9 ms |
| suika_retro | 24.6 ms | 23.4 ms | 24.5 ms | 25.4 ms |
| 10 Ritsu songs | 6.6 ms | 6.85 ms (-0.2 to +0.7) | 7.7 ms (0.0 to +2.5) | 7.4 ms (-0.1 to +1.8) |

Both ends of every line pinned, starts inside the lines (`eval/pinned_lines.ts`):

| Songs | Shipped encoder | Whisper tiny |
|---|---|---|
| 23 MUSDB tuning songs | 47.0 ms | 44.7 ms |
| 22 MUSDB held-out songs | 44.7 ms | **40.6 ms** |
| breaked / breaked_retro | 22.1 / 19.4 ms | 23.4 / 19.7 ms |
| suika_retro | 22.3 ms | 22.6 ms |
| meltdown | 34.6 ms | 26.1 ms |

**Whisper tiny is the one to ship.** The held-out songs were used for each of these models, so they are no longer a clean test for choosing between small differences. The_Sunshine_Garcia_Band stays worse (152 -> 244 ms, nothing pinned).

Notes on the first, 2-hour runs in the table above:

- Neither differs clearly from the shipped encoder on the held-out songs. TinyASR gains on the tuning songs and not on the held-out ones, where PR_Happy_Daze goes from 93 to 514 ms.
- Both end some lines of meltdown early: the next line starts inside the held last mora. The whole-song aligner repairs it (docs/guided.md).
- The TinyASR file also gives the output that the English lyrics draft needs, whose own encoder is 67 MB. The app does not use that yet.
- `stitch_encoder.py` held all the data in float32 (10 GB, which made the machine swap: 2.6 s a step). It now stays in float16: 6 GB and 0.3 s a step.

### A ready-made Whisper tiny file: 18 MB and the same timing in English

A frozen Whisper tiny encoder behind a small connector that is trained to give the shared encoder's outputs to the frozen heads. The file replaces `hubert-base/encoder.onnx` as it is. Nothing pinned, prepared on the CPU, each error capped at 1 s:

| Songs | Shipped encoder (109 MB) | Whisper tiny (18 MB) |
|---|---|---|
| 2 annotated | 20.6 ms | 19.6 ms |
| 23 MUSDB tuning songs | 78.9 ms | 76.7 ms (13 better, 9 worse) |
| 22 MUSDB held-out songs | 58.2 ms | 58.9 ms (14 better, 7 worse; change -2.9 to +5.7) |
| suika_retro (Japanese, 1 song) | 25.3 ms | 25.1 ms |
| meltdown (Japanese, 1 song) | 32.3 ms | 37.2 ms |
| 10 Ritsu songs (Japanese, synthetic voice) | 6.6 ms | 8.4 ms (10 worse) |
| 30 s of audio on 6 CPU threads | 1.77 s | 0.26 s |

- **It is not known which vocals this file was fitted on.** If MUSDB test songs were among them, the two MUSDB rows are too good. `encoder/leak.py` compares how well it copies the shared encoder per song: a median near 0.72 for the test songs and 0.71 for the training songs, so no clear sign, and no proof either.
- Pinned lines and the GPU are not tested.
- Single songs still move: The_Sunshine_Garcia_Band 152 -> 241 ms and Motor_Tapes 47 -> 92 ms worse, Timboz 129 -> 86 ms better.
- Without HarmoF0 (shipped encoder) the MUSDB songs gain 1.2 and 1.8 ms and the annotated songs lose 1.8 ms: the same as before, kept.

`quick_evidence.ts` takes `DEVICE=cpu` (about 6.5 s per song with this encoder) and `MANIFEST=`; `japanese_screen.ts` takes `COPY=`. It now leaves out syllables marked as not calibrated, which is why suika_retro reads 24.6 ms in the section above and 25.3 ms here.

### Solver ideas that did not hold on the held-out songs

| Idea | Tuning songs | Held-out songs |
|---|---|---|
| The words TinyASR hears as evidence in the whole-song aligner (`eval/heard_words.patch`, with its test `heard_screen.ts`; applies to 3fe17c5) | 78.8 -> 64.9 ms | 58.1 -> 56.8 ms (-5.9 to +2.9) |
| States for the ends of lines | | 58.1 -> 59.7 ms |
| A cost for voiced gaps | no effect | |
| `globalPrior: 1` for Japanese (`eval/japanese_screen.ts`) | slightly worse with the HuBERT encoder; shipped with Whisper tiny for lines not pinned at both ends (docs/guided.md) | |
| A shorter `restMinSec` for Japanese | line ends 10.9 -> 14.7 ms | |

On the tuning songs, 31 of 553 lines make 44% of the error (`eval/misplaced_lines.ts`).

### Lyrics drafts

`boundary/export_draft.py` and `boundary/export_draft_ja.py` make the models of "Draft from vocal" from Telegram's weights; `packages/lyricsync/docs/draft.md` has the results. `eval/draft_app_ja.ts` runs the app's Japanese draft, `eval/japanese_error.ts` scores it, `eval/japanese_lines.ts` chooses its line rule. `eval/draft_japanese.py` runs a ready-made ONNX export to compare with. The Japanese model predicts how long each token lasts: ignoring that writes held syllables many times over.

### 4-Song Calibrated Benchmark (`bench4.ts`):
Evaluates the guided solver against 4 human-calibrated ground truth songs (`breaked`, `breaked_retro`, `suika_retro`, `pdoom`):

```bash
bun research/eval/bench4.ts [--songs-dir <path>]
```
- Defaults `--songs-dir` to `../probable-video-editor/projects` if not in local `songs/`.
- Computes Syllable Mean Absolute Error (MAE in milliseconds) for both **anchored** (line edges known) and **free** (fully automated) modes.
