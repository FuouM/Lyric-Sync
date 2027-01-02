# Evidence: what `prepare` computes and from which model

`lyricsync prepare` turns the vocal stem into everything the solver needs. All of it runs locally with ONNX Runtime, using the model files shipped inside the package (`models/`). Nothing is downloaded and nothing needs Python.

**Device.** `--device gpu` (the default; `prepare({ device })` in the library) runs the models on the GPU provider of the platform's onnxruntime-node build: DirectML on Windows. Without a GPU provider, `gpu` runs on the CPU. `--device cpu` runs everything on the CPU. The GRU of RMVPE always runs on the CPU: the model ships in two parts (`rmvpe.encoder.onnx`, `rmvpe.recurrent.onnx`, cut by `scripts/split_gru.py`), and only the encoder runs on the GPU. DirectML is slow to set up a GRU (about 2.7 ms per time step on the first run) and fails on long sequences.

The two devices give the same evidence up to float rounding (f0 within 0.0001 Hz, boundary frames within 0.001). On the three annotated songs every note, edge, breath and full-song alignment, and every solved syllable time, is the same on both.

| Evidence | Model / method | Used for |
|---|---|---|
| beats | the `beatsync` package (Beat This!, ~79 MB) on the full mix, or your own beat file | the 16th-note grid that boundaries snap toward |
| phone posteriors | HuBERT forced aligner, **base** model (`models/hubert-base`: the shared encoder, ~18 MB, and its heads, ~19 MB) | per-frame phone probabilities; nucleus/edge phone features |
| boundary edge peaks + breath pauses | same base model | candidate boundary times; line-edge and breath cues |
| edge peaks (second opinion) | HuBERT forced aligner, **combined** model (its heads in `models/hubert-combined`, ~14 MB, on the same encoder) | a second, independently trained set of boundary candidates |
| full-song forced alignment | base (and, for English, combined) | the starting point for lines that are not anchored (the base alignment; the combined alignment when the base one collapsed on the line, see below); DP features |
| per-line forced alignment | base (and, for English, combined), run on the audio cut to an anchored line | the starting point and features for anchored lines (computed on demand, cached; same collapse rule) |
| f0 contour + notes | RMVPE (`models/rmvpe`, ~92 MB in two parts), despiked and segmented | pitch-change boundaries, voicing |
| onset notes | Swift-F0 (`models/swift-f0`, ~0.1 MB) | note onsets |
| sustained notes | HarmoF0 (`models/harmof0`, ~5.5 MB), smoothed | sustained-note segmentation |
| boundary frames + queries | the syllable-boundary model (`models/boundary`, ~6 MB: a head on the shared encoder, trained on GTSinger and the Namine Ritsu database), see [guided.md](guided.md) | the guided solver's score for every boundary candidate |

The two HuBERT models were trained on the same encoder, weight for weight, so one encoder serves both and runs once per song (`scripts/split_hubert.py` makes that encoder and the two sets of heads from the original files and checks that the logits are identical). The boundary model's head reads the same pass, through a third output of the encoder. The encoder that ships is a smaller stand-in for the original ([below](#the-shared-encoder-whisper-tiny-in-place-of-hubert)). It hears at most 30 s at a time: a song, and a pinned line longer than that, goes through in pieces of 30 s that overlap by 2 s.

Dictionaries (`ds_cmudict-07b.txt` for English, `japanese_dict_full.txt` for romaji Japanese) sit next to the HuBERT models and give each word its phones. A word that is not in the dictionary is an error (give it explicit `phones` in a JSON lyrics file); words are never skipped, because skipping one would shift every later word of the alignment.

A forced alignment can collapse on a held melisma: one syllable takes most of the line and the remaining syllables move to its end (or into the next line). The solver detects this with the pitch notes (RMVPE and HarmoF0): a line alignment that has 3 or more note starts per syllable inside its syllables (the last syllable not counted, because a held line end can carry a melisma) has collapsed. When the base alignment of a line collapsed and the combined alignment has half or fewer note starts per syllable, the combined alignment is the starting point of that line.

## Model file sizes

The large models store their weights in reduced precision; the computation stays float32. The HuBERT heads and RMVPE's recurrent part keep every large weight as float16 behind a cast back to float32 (half the original size). RMVPE's convolutions store their weights as 8-bit integers with a scale per output channel, which onnxruntime expands to float32 when it loads the model. The shared encoder and the boundary model store their MatMul weights as 8-bit integers (weight-only, a scale per block of 32) and the rest as float16.

## The shared encoder: Whisper tiny in place of HuBERT

`hubert-base/encoder.onnx` is the encoder of [Whisper tiny](https://huggingface.co/openai/whisper-tiny), frozen, and a small connector after it: a linear map and three convolution blocks, trained to give the outputs that the original HuBERT encoder gives for the same vocal. The aligners' heads and the boundary head are unchanged. The connector learned from 5.7 h of singing (the 100 MUSDB18 training songs and GTSinger's Japanese recordings), without lyrics or labels. `research/encoder/stitch_encoder.py` on the research branch makes the file.

Mean error in ms with the guided method, each error capped at 1 s, no beat snap on the MUSDB18, meltdown, suika_retro and Ritsu songs. None of them was in the training data:

| | HuBERT, 109 MB | Whisper tiny, 18 MB |
|---|---|---|
| 22 held-out English songs (MUSDB18 test), nothing pinned | 58.2 | 57.5 |
| the same, lines pinned at both ends | 44.7 | 40.6 |
| the other 23 MUSDB18 test songs, nothing pinned / pinned | 78.9 / 47.0 | 76.9 / 44.7 |
| breaked and breaked_retro, nothing pinned | 20.6 | 20.8 |
| the same two, pinned, no beat snap | 22.1 and 19.4 | 23.4 and 19.7 |
| suika_retro (Japanese), nothing pinned / pinned | 24.6 / 22.3 | 23.4 / 22.6 (24.5 nothing pinned with the whole-song aligner, below) |
| meltdown (Japanese Vocaloid song, times from its VSQ), nothing pinned / pinned | 32.3 / 34.6 | 32.2 / 26.1 (31.0 nothing pinned with the whole-song aligner, below) |
| 10 Ritsu test songs, nothing pinned | 6.6 | 6.85 |

- With nothing pinned the differences are within the noise. Single songs move both ways: one of the 45 English songs goes from 152 to 244 ms, another from 129 to 81.
- With this encoder two line ends of meltdown came 1.1 s early; with HuBERT none was more than 0.2 s off. The whole-song aligner, used for Japanese since then ([guided.md](guided.md#whole-song-aligner)), repairs both. The table was measured without it.
- **The other methods lose on breaked_retro**, nothing pinned: trained 14.2 -> 22.7 ms (its weights were fitted to this song with the HuBERT evidence), simple 20.0 -> 26.7, analytic 23.1 -> 34.3. On the other three annotated songs trained moves by -2.8 to +1.4 ms, simple by -5.9 to -1.4, analytic by +2.7 to +3.1.
- A 194 s song goes through the encoder in 0.35 s instead of 1.5 on the GPU, and in 1.6 s instead of 18 on the CPU.

The measurements below and in the other documents were made with the HuBERT encoder.

**That encoder in 8 bits** is 109 MB instead of 189. Its outputs move by less than 1%. Mean error in ms, float16 -> 8 bits, anchored / free (MUSDB18: lines pinned at both ends / free, word starts):

| Method | 45 English songs (MUSDB18 test) | 10 Ritsu test songs | 3 annotated songs |
|---|---|---|---|
| guided (default) | 43.3 / 66.7 -> 43.3 / 66.8 | 9.7 / 10.3 -> 9.7 / 10.4 | 16.0 / 22.6 -> 16.1 / 22.7 |
| trained | | 19.0 / 35.0 -> 19.1 / 35.0 | 14.2 / 19.4 -> 14.2 / 19.6 |
| simple | | 27.2 / 40.7 -> 27.2 / 40.5 | 20.3 / 27.2 -> 20.4 / 29.3 |
| analytic | | 27.6 / 46.5 -> 27.5 / 46.3 | 20.8 / 30.2 -> 21.0 / 31.3 |

On the GPU it loads in half the time and runs about 10% slower; on the CPU a 20 s chunk takes 1.13 s instead of 0.91. `research/boundary/quantize_encoder.py` on the research branch makes it.

**RMVPE in 8 bits** is 90 MB instead of 179, at the same speed. Its pitch moves by 0.05 cents (median), at most 0.08% of a song's frames change between voiced and unvoiced, and with nothing pinned 7 of 14118 syllables in 48 songs move by more than 20 ms. `research/boundary/int8_conv_storage.py` on the research branch makes it.
Earlier measurement of the float16 files, on the three annotated songs against the float32 files, syllable MAE in ms (anchored / free). The last column had the heads in 8 bits as well:

| Method | float32 models | float16 | int8 HuBERT, heads included (not shipped) |
|---|---|---|---|
| guided | 16.50 / 23.46 | 16.50 / 23.47 | 16.56 / 23.56 |
| trained | 14.24 / 23.63 | 14.23 / 23.63 | 15.11 / 23.73 |
| simple | 21.34 / 30.33 | 21.34 / 30.33 | 21.48 / 31.28 |
| analytic | 26.51 / 38.37 | 26.61 / 38.34 | 26.43 / 38.05 |

The guided row was measured before a later fix for pinned line ends (shipped now: 16.49 / 23.47). `scripts/onnx_weights.py` in the repository does the conversion (`fp16` or `int8`).

## Cost

For a 194 s song on an RTX 3060 and a 6-core Ryzen 5 3600, `prepare` takes about 13 s with `--device gpu` and about 55 s with `--device cpu` (both include beat tracking on the mix). Each anchored line adds about 0.5 s the first time it is solved (cached in `sliced/`). `solve` itself is seconds.

| Stage (194 s song) | gpu | cpu |
|---|---|---|
| beats (Beat This!) | 2.5 s | 7.3 s |
| RMVPE | 2.6 s | 6.8 s |
| Swift-F0 + HarmoF0 | 2.6 s | 24.6 s |
| HuBERT base + combined (one pass of the shared encoder; measured with the 109 MB one) | 4.1 s | 12.7 s |
| boundary model (its head; the encoder is counted above) | 1.1 s | 1.4 s |

## Input audio

A **clean, isolated vocal stem**. If backing vocals are sung and are in your lyrics (e.g. `(oh)`), the stem must contain them. WAV is decoded and resampled natively (16/24/32-bit PCM and 32-bit float, any channel count, any rate), so the result never depends on installed tools; every other format requires `ffmpeg` on `PATH` and fails with a clear error without it. No pre-processing is needed.

## How faithful is it to the research pipeline this package was extracted from?

Measured on a research song with the research evidence files as reference:

- Phone posteriors: bit-identical. Edge peaks (both models): identical counts, 100% matched within 10 ms. Breaths: identical.
- Forced alignments: within a few ms on average (the reference files were made on a different vocal stem file than the evidence).
- f0 / notes: the research notes came from a Python/PyTorch RMVPE plus Python smoothing; here RMVPE runs as ONNX and the smoothing is ported to TypeScript. Voicing agrees on 99% of frames; 80-93% of notes match within 20 ms start / 40 ms end. This costs accuracy (see the README).

The solver on identical evidence reproduces the research implementation **exactly** (max difference 0 s on all three songs), so any accuracy difference comes from the evidence, not the solver.
