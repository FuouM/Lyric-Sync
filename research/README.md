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

### 4-Song Calibrated Benchmark (`bench4.ts`):
Evaluates the guided solver against 4 human-calibrated ground truth songs (`breaked`, `breaked_retro`, `suika_retro`, `pdoom`):

```bash
bun research/eval/bench4.ts [--songs-dir <path>]
```
- Defaults `--songs-dir` to `../probable-video-editor/projects` if not in local `songs/`.
- Computes Syllable Mean Absolute Error (MAE in milliseconds) for both **anchored** (line edges known) and **free** (fully automated) modes.
