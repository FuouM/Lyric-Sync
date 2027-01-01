# A small shared encoder

`distill_encoder.py` trains a small replacement for `models/hubert-base/encoder.onnx` (94M parameters, 189 MB) by copying it. The two phone heads and the boundary head are not touched, and the exported file has the same input and outputs, so the app needs no change.

It needs **sung vocals only**: no lyrics, notes or labels. Singing stems, GTSinger and Ritsu audio can all go in the same cache. A few hours are enough to see whether it learns; tens of hours are what a real run should have.

It works with a checkout that has the shared encoder (`main` from 29 December 2026 on). On an older one, such as the `research` branch, give `--models <main checkout>/packages/lyricsync/models` to every command.

Python packages: `torch torchaudio onnx onnxruntime soundfile numpy` (`onnxruntime-gpu` makes `cache` much faster).

## Steps

```bash
S=research/encoder/distill_encoder.py

python $S check                                            # the heads in PyTorch give what onnxruntime gives
python $S cache path/to/vocals .cache/encoder/vocals       # about 0.6 GB per hour of audio; safe to stop and restart

python $S train --cache .cache/encoder/vocals --out .cache/encoder/m                        # 9M parameters
python $S eval .cache/encoder/m/best.pt --cache .cache/encoder/vocals
python $S export .cache/encoder/m/best.pt .cache/encoder/m/encoder.onnx --weights int8
```

Running `train` again with the same `--out` continues from the last evaluation. Several caches go in with commas; the first one gives the normalisation. To hold out particular songs, use `--val-match`; otherwise 5% of the folders are held out. Keep the songs of your benchmark out of the cache.

## Which student

| | Parameters | Starts from | Use |
|---|---|---|---|
| `--student conformer --size xs/s/m/l` | 2 / 5 / 9 / 23M | nothing | the one to aim for: log-mel in, smallest and fastest |
| `--student multirate --size ...` | the same | nothing | its middle half runs at 25 frames per second: cheaper on long audio |
| `--student layers --keep 0,1,3,5,7,9,11 --hubert pytorch_model.bin` | 64M for 7 layers | chinese-hubert-base | the safe one: close to the encoder from the first steps, about 77 MB in 8 bits |

`pytorch_model.bin` is the one of `TencentGameMate/chinese-hubert-base` on Hugging Face. The shipped encoder is that model.

Suggested order: `layers` for a few thousand steps (does the whole path work on your data?), then `conformer --size m`, then `s` if `m` holds up.

`--target boundary` trains for the boundary head alone. That is the easier half, but the phone heads still need the big encoder, so the exported file contains both and is **not smaller**. It is there to measure what the student does to the boundary head by itself.

## What it learns from

- The encoder's two outputs, each channel scaled by its spread, plus their change from frame to frame, which keeps edges sharp.
- From step 2,000 (`--head-from`), the frozen heads' own outputs: phone probabilities, edges, boundary logit and embedding. `--head-weight 0` turns this off.
- The student hears a harder version than the encoder did: hidden frames (`--mask`), noise, level changes, and quiet instrumentals if you give a folder with `--bleed`.

## Reading the scores

`eval` and the lines during training compare the student with the big encoder behind the real heads, on held-out songs. They say how well it copies, **not how accurate the lyrics are**. For that, run the benchmark you normally use with the exported file in place of `models/hubert-base/encoder.onnx`.

**Delete the prepared evidence of the test songs first.** Its key covers the boundary head but not the encoder, so old evidence would be used again and the new encoder would look identical to the old one. `scripts/models.ts fetch` puts the released encoder back, because the hash in `models.json` no longer matches.

`eval` also takes any `encoder.onnx`, so the exported 8-bit file can be compared with its checkpoint.

## Not tried yet

Only short CPU runs were made, to check that each step works. No student has been trained properly, the GPU path has not been run, and the step count, learning rates and loss weights are starting points, not tuned values.
