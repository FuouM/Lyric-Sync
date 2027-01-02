# The guided solver (default, `--method guided`)

The simple solver's vote-count chain ([simple.md](simple.md)) plus a trained **syllable-boundary model** that says, for every boundary of every line, where in the audio that particular boundary is likely to be. It is the default of `lyricsync solve` and `session.solve()`: on a song it has not seen, it is the most accurate method in both modes (the trained method only beats it in-sample, on the songs its weights were fitted to).

## The boundary model

`models/boundary/` (`head.onnx`, `queries.onnx`, `config.json`), run by `prepare` (about 1 s for a 3.2 min song on the GPU, 1.4 s on the CPU). It is a small head on the speech encoder that the HuBERT aligners already run over the whole song (`models/hubert-base/encoder.onnx`, see [evidence.md](evidence.md)). The output goes into the evidence (`boundary.bin`, `boundary.json`). The evidence key includes a fingerprint of the model, so after a model update `prepare` extracts the evidence of each workspace again (the first `prepare` after the update takes the full time).

- **Audio side** (`head.onnx`): the encoder runs on 30 s chunks that overlap by 2 s. Its third output, `encoder/boundary`, stands for a mix of the 13 hidden layers of chinese-hubert-base with weights learned for this head; the encoder that ships is a smaller model trained to give the same output ([evidence.md](evidence.md#the-shared-encoder-whisper-tiny-in-place-of-hubert)). The head joins that mix with a log-mel spectrogram of the same chunk (the vocal at 16 kHz, band-limited resampling, peak-normalised) and runs convolutions only. Out comes, at 100 frames per second, a 64-wide embedding and a context-free boundary logit. The log-mel level is the mean of the sung frames (within 40 dB of the loudest): a mean over all frames would shift with the silence in a chunk.
- **Text side** (`queries.onnx`): each boundary is described by its phone context: the last two phones before it, the first three after it (`SIL` past a rest), the kind of boundary (line start, line end, word start, inside a word) and the language. English words are split into their sung syllables by maximal onset, the same rule the training labels follow. That description becomes a 64-wide query.
- Score of boundary j at frame t: `embedding_t . query_j / 8 + logit_t`. Inside a boundary's candidate span (plus 0.1 s either side) a softmax over frames turns the scores into a distribution P.

**Training**: GTSinger (English and Japanese studio singing, word- and phone-level labels) and 40 songs of the Namine Ritsu Normal singing database (Japanese, hand-made phone labels; see below), targets at the **vowel onset** of each syllable; 20% of the labelled crops are from Ritsu. The previous boundary model (117 MB, on its own mHuBERT-147 backbone) was the teacher: the head also learns its probabilities and its frame embeddings, the latter on the vocals of the 100 MUSDB18 training songs too, without labels. The checkpoint with the lowest validation loss (GTSinger and Ritsu validation songs) was then trained 1,500 steps more with a loss that grows with the distance of a miss. The model never saw the annotated songs, the MUSDB18 test songs or the 10 Ritsu test songs used below. The training and benchmark code (`scripts/gtsinger/`, `scripts/ritsu/`, used in the commands below) lives in the research repository this package came from (probable-video-editor), not in this repository.

**Against the previous model**, each with its own solver constants and the same evidence otherwise, mean error in ms:

| | Previous (117 MB) | Shipped (6 MB) |
|---|---|---|
| 45 English songs (MUSDB18 test, 10,719 words), free, no beats | 70.5 | 69.0 |
| the same songs, 929 lines pinned at both ends, the 8,678 words inside | 48.3 | **44.9** |
| 10 Ritsu test songs, anchored / free | 15.2 / 16.5 | 15.3 / 16.6 |
| the same without the snap | 9.7 / 10.3 | 9.7 / 10.3 |
| 3 annotated songs, anchored / free | **16.6** / 24.2 | 18.2 / 24.1 |

In free mode the difference on the English songs is not significant. The loss of the annotated songs in anchored mode is one word, the held "none" at the end of line 13 of breaked and breaked_retro, which landed 1.2 s late; the phone floor of the whole-song aligner (below) has since been raised, which corrects it. The other results in this document were measured with the previous models.

**Weights**: the MatMul weights of the head are stored as 8-bit integers (weight-only, blocks of 32 values with their own scale) and its other large weights as float16. Activations stay float32.

## The solver

`solveGuided` (`src/engine/guided.ts`) with `GUIDED_DESIGN` and `GUIDE_SCORING`:

- Every unpinned boundary gets up to 3 extra candidates: the strongest local maxima of P (each at least 30% of the top one).
- Every candidate gets `4.5 x` the probability mass of P within 35 ms of it, on top of the simple solver's votes and syllable terms.
- Changes from the simple solver's constants, each kept because it helped on all three songs: Swift-F0 note starts and the silence posterior do not count; the second (combined) phoneme-boundary model votes (2) on lines whose start and end are pinned; a line followed by at least 1 s without voice ends where its pitch notes stop, instead of running on to the next line.
- Lines are solved in time order and never overlap: each line starts at or after the previous line's last syllable start plus the minimum syllable length (and after its end when that end is pinned), and an unpinned line end past the next line's start is clipped.
- Decoding: each line gets the path with the least expected absolute error under the chain's own posterior (`mbrPath`), not the single best path. The chain's scores are divided by a temperature (`mbrTemp`, 0.25) before the posterior is computed. `mbrTemp: 0` gives the best path (Viterbi). Mean error (ms), best path -> least expected error:

  | | Annotated songs | Ritsu test songs |
  |---|---|---|
  | Snap (default), anchored / free | 15.60 / 23.43 -> 15.59 / 23.28 | 18.22 / 26.80 -> 18.09 / 26.74 |
  | No snap, anchored / free | 18.74 / 26.92 -> 18.80 / 26.77 | 14.88 / 22.42 -> 14.62 / 21.95 |

  The temperature was chosen from 0.25, 0.5, 0.75, 1, 2 and 4: 0.25 is the only value that is not worse on any of the annotated songs, the two partly calibrated hard-case songs (pdoom, breaked_jazzpop) and the Ritsu test songs. A solve takes about 30% longer (one more forward-backward pass per line).
- With the current model the decoding is the best path for English (`mbrTemp` 0) and the least expected error at temperature 1 for Japanese: on the five Ritsu test songs that were not used to choose it, 11.0 / 11.7 -> 10.7 / 11.4 (no snap). On held-out English songs it made no gain.
- The thresholds of the next item are now `guideAdaptLo` 0.77 and `guideAdaptHi` 0.85, because the current model is surer of itself: s is 0.86 to 0.92 on the Ritsu test songs, up to 0.74 on the annotated songs and up to 0.79 on the 45 English songs. The numbers in the item are those of the previous model.
- Song-adaptive guide weight (`guideAdaptLo` 0.7, `guideAdaptHi` 0.8, `guideAdaptMax` 3.33): after the solve, s = the guide's mean probability mass (within 35 ms) on the chosen interior boundaries. On clean vocals the boundary model is sharp and right: its top candidate alone beats the full solver (Ritsu test, anchored, interior boundaries: 7.2 ms against 12.8). On separated stems it is flatter and worse alone (annotated songs: 24.2 against 16.2), and the votes carry the solve. Measured s (free mode): 0.80 to 0.88 on all 50 Ritsu songs; 0.55 to 0.68 on every separated stem (the three annotated songs, pdoom, breaked_jazzpop, breaked_neuro, ailusion). When s is above 0.7 the song is solved again with the guide weight scaled by up to 3.33 (full at s = 0.8). On the stems nothing changes; on Ritsu (mean error, ms):

  | Ritsu test songs | Fixed guide weight | Adaptive |
  |---|---|---|
  | Snap, anchored / free | 18.09 / 26.74 | **15.88** / **24.82** |
  | No snap, anchored / free | 14.62 / 21.95 | **10.36** / **18.36** |

  A clean song takes two solves. The thresholds come from the gap between the two groups; the strength from a guide-weight sweep on the Ritsu test songs. A fixed weight of 15 (= 4.5 x 3.33) gives the same Ritsu numbers but costs the annotated songs +2.1 / +1.9 ms and pdoom and breaked_jazzpop about +30 ms in free mode. The model was fine-tuned on the 40 other Ritsu songs, so how sharp it is on clean vocals unlike its training data (clean English) is not measured.
- `review`: each boundary's expected error comes from the chain's own posterior, its scores read as log-potentials. On the annotated songs (free mode) the mean expected error of the listed boundaries is 40 ms against 35 ms real, and it ranks lines about as well as the trained method's CRF posterior (Spearman 0.51 against 0.55). It ranks, it does not measure: treat it as "look here first".

## Whole-song aligner

The solver above only searches about a second around a starting estimate. When both forced aligners lose their place (an ad-lib, a repeated phrase, a held note), the line stays lost. `globalBoundaryTimes` (`src/engine/global_align.ts`) supplies that estimate: for every line in English, and in Japanese for every line that is not pinned at both ends. It is one left-to-right Viterbi pass over the whole song at 50 steps per second:

- Each syllable is a chain onset -> vowel -> coda. Before every word there may be a gap, which absorbs silence and singing that is not in the lyrics.
- Entering a vowel earns the boundary model's score for that boundary. Every step earns the base aligner's posterior of the state's phone.
- The two forced aligners' times are opinions: being away from one costs score, up to a cap at 0.5 s, so other evidence can outvote them.
- Pinned syllable starts are fixed. Pinned line ends are applied afterwards.
- A phone's posterior counts as at least 0.05 (`phoneFloor`). On singing the base aligner is unsure: over the first minute of ten of the benchmark's songs, its top phone has a median probability of 0.06 outside silence. With a lower floor a long held vowel, heard as a mixture of its neighbours, costs so much per step that the path waits somewhere else and enters the vowel at the end of the line.

`phoneFloor` was 0.02 until the boundary model of 2026-12. Mean error in ms, 0.02 -> 0.05, chosen on the tuning songs and the annotated songs:

| | 0.02 | 0.05 |
|---|---|---|
| Tuning songs (every second of 45), free / lines pinned at both ends | 79.5 / 46.3 | 75.9 / 43.1 |
| Held-out songs, free / lines pinned at both ends | 59.2 / 43.7 | 58.2 / 43.5 |
| The two annotated English songs, anchored / free | 18.7 / 23.1 | 15.5 / 20.9 |

The held-out songs are a tie (free: 8 better, 9 worse). What it buys is the held words.

`priorWeight` is 1 for English (0.3 for Japanese), because the estimate deserves more trust.

**Japanese** (`globalPrior: 1`, `globalAnchored: 0`). What it repairs: a forced aligner that squeezes the held last mora of a line and starts the next line inside it, more than a second early. Error in ms, each capped at 1 s, no beat snap, without -> with:

| | Syllable starts | Line ends | Starts over 0.3 s off |
|---|---|---|---|
| meltdown, nothing pinned (646 syllables) | 32.2 -> 31.0 | 69 -> 32 | 15 -> 11 |
| suika_retro, nothing pinned (333) | 23.4 -> 24.5 | 196 -> 215 | 0 -> 1 |
| 10 Ritsu test songs, nothing pinned (3915) | 6.85 -> 6.88 | 12 -> 11 | 2 -> 2 |

Lines pinned at both ends keep the estimate from their own cut of the audio: with the whole-song estimate meltdown's went from 25 to 35 ms. The choice was made on these songs, and only two of them are not by the Ritsu voice. Everything from here to the end of this section is about English.

**Benchmark.** 44 English songs of the MUSDB18 test set (true vocal stems, Zenodo 1117372) with word-level annotations (Zenodo 15547046) and lyrics (Zenodo 3989267). Constants were set on 22 songs (every second one in sorted order), then the other 22 were run once. Error = word start against the label, each word capped at 1 s, no beat snap. The labels have a constant 200 ms offset, which was removed, and mark a word's first consonant where the solver marks the vowel; a median offset per initial consonant, taken from the previous solver on the tuning songs, corrects for that. Previous -> new:

| | Words | Capped mean, ms | Mean of song means, ms | Within 50 ms | Within 300 ms |
|---|---|---|---|---|---|
| Tuning songs, free | 5658 | 70.1 -> 58.1 | 110.0 -> 77.0 | 77.3 -> 80.1% | 94.8 -> 96.1% |
| **Held-out songs, free** | 6114 | **64.0 -> 53.4** | **82.5 -> 58.0** | 78.4 -> 81.1% | 95.5 -> 97.1% |
| Held-out songs, line starts pinned | 6114 | 55.7 -> 44.9 | 68.0 -> 49.5 | 80.2 -> 82.3% | 96.6 -> 98.2% |
| Held-out songs, free, beat snap on | 6114 | 66.3 -> 55.9 | 85.1 -> 60.7 | 75.7 -> 78.2% | 95.5 -> 97.1% |

What to know about these numbers:

- Held-out, free: 19 songs got better, 3 worse. The gain per song is 24.5 ms (95% bootstrap interval 5.0 to 56.2); one very short song contributes a large part of it.
- Seven of the 22 held-out songs were seen during early development. On the 15 that were not: 65.9 -> 58.3 ms over words, 76.1 -> 66.7 per song, 12 better and 3 worse, but the per-song interval (-0.6 to 23.4) just includes zero.
- **Rare misses can be larger.** Without the 1 s cap the held-out mean rose from 109 to 128 ms (free). One song accounts for all of the rise: a line was placed 30 to 43 s late, in the outro. Pinning that line's start brought its first half back, but the last four words stayed 21 to 32 s late; such a line needs its end (or more words) pinned too.
- Lines with both ends pinned were not benchmarked, and the three annotated songs in the tables below were not re-run.
- A solve takes longer: 2.5 s on average instead of 0.45 s on the CPU used here (longest 6.8 s), and 1.3 s when the same loaded song is solved again.

### Rough section times

Times on the section headers of the lyrics (`[Chorus] @ 0:48`, formats.md) give some lines a window in which they start (`LyricLine.startsIn`, 5 s either side of the mark). Both forced aligners (`evidence/decoder.ts`) and the whole-song aligner lose score for every second a line starts outside its window; inside it nothing changes, and pins win. Changing a time re-aligns the song on the next `prepare`. Lyrics without times give the same definition, evidence key and timing as before.

Measured on the 39 songs of [MUSDB-ALT](https://huggingface.co/datasets/jazasyed/musdb-alt) (line times for the MUSDB18 test vocals; true vocal stems, no beat snap). Sections are the stanzas, marked with an error of up to 3 s. "One left out" removes a middle stanza from the lyrics while it is still sung. Lines that start more than 2 s off / more than 5 s off, and the mean error:

| | No marks | Every section marked | Every other section marked |
|---|---|---|---|
| Complete lyrics (1580 lines) | 23 / 5, 0.26 s | 23 / 5, 0.26 s | 23 / 5, 0.26 s |
| One section left out (1347 lines) | 73 / 53, 1.35 s | 58 / 38, 0.76 s | 58 / 38, 0.80 s |

- With complete lyrics the aligners already find the sections, so marks change nothing. They help when the lyrics and the singing do not match.
- Marks 8 s off (3 s outside the window) cost one more line with complete lyrics (24 / 5). A steeper penalty lost far more (27 lines over 2 s instead of 3, on five songs); the slopes were chosen on those five songs, which are part of the table. On the other 34, one section left out: 58 / 41, 1.05 s without marks, 51 / 35, 0.83 s with every section marked.
- Japanese was not measured.

## Accuracy

These numbers predate the whole-song aligner.

Mean syllable-edge error against the calibrated labels, in ms, on the three annotated songs (the previous, GTSinger-only model in brackets):

| | breaked | breaked_retro | suika_retro | mean |
|---|---|---|---|---|
| Anchored | 14.9 (15.4) | 16.0 (16.2) | 15.9 (17.8) | **15.6** (16.5) |
| Free | 23.6 (22.7) | 23.0 (23.0) | 23.3 (24.6) | **23.3** (23.5) |

How honest these numbers are: the model is held-out (never trained on these songs). The solver's constants, the guide weight and the vowel-onset convention were chosen on these same three songs with the previous model, so the solver side is in-sample. Re-tuning the constants leave-one-song-out gave 18.1 anchored and 26.5 free (previous model), worse than the fixed preset, so the preset was kept. For comparison the trained method is 14.2 / 23.6 in-sample and 22.9 / 33.3 held-out, and the simple method 21.3 / 30.3 (in-sample).

Where the error is left, in free mode (previous model): 58-60% of the error beyond 20 ms is at interior syllable starts, 24-27% at line ends (most line ends join the next line's start, so they inherit its error) and 15% at line starts. The right time is among the candidates within 20 ms for 93-98% of boundaries; what is missing is the scoring.

## Beat snap and natural timing

After the chain is decoded, a boundary within 55 ms of a beat moves onto the beat (`beatSnapSec`). The hand-calibrated songs were made with a tool that snaps labels to the beat grid, and snapped lyrics look tidier in a video. The snap is the default. `--no-snap` (`session.solve({ snapToBeats: false })`, the editor's Solve › Snap Auto-timing to Beats, which switches the unpinned syllables of the last Auto-time at once) keeps the acoustic times. Only the guided method has this option.

| | Annotated songs (snapped labels) | Ritsu test songs (acoustic labels) |
|---|---|---|
| Snap (default), anchored / free | **15.6** / **23.3** | 15.9 / 24.8 |
| No snap, anchored / free | 18.8 / 26.8 | **10.4** / **18.4** |

Use the snap when the timing must look like hand-calibrated lyrics. Use natural timing when it must follow the voice.

## Japanese benchmark (Namine Ritsu)

The Namine Ritsu Normal singing database ("Namine Ritsu", by Canon) has 50 a cappella Japanese songs with phone labels made by hand. `scripts/ritsu/` converts it to 50 workspaces: 1,855 lines and 21,704 morae. A syllable starts at its vowel. Lines break at rests of 0.25 s or more. Beats come from the UST score. The vowel onsets are 15 ms from a score note start (median). The boundary model is fine-tuned on 40 of the songs; the other 10 (`.cache/ritsu/ritsu.test.json`: every 5th song in sorted order) are the test set. The solver constants were not set on this data, except the song-adaptive guide weight (see above).

Test songs, guided, mean error (ms) with the previous model and with the fine-tuned model (best-path decoding, fixed guide weight; the shipped solve, with least-expected-error decoding and the adaptive guide weight, gives 15.9 / 24.8 with the snap and 10.4 / 18.4 without):

| | Previous | Fine-tuned |
|---|---|---|
| Snap, anchored / free | 20.1 / 28.9 | **18.2** / **26.9** |
| No snap, anchored / free | 17.4 / 25.0 | **14.9** / **22.5** |

Start error by kind of mora, no snap, anchored, previous -> fine-tuned (mean ms): consonant + vowel 14.0 -> 11.6; a different vowel after a vowel ("ko i") 21.7 -> 17.9; the same vowel again on a new note ("ka a") 50.7 -> 40.0; N 20.9 -> 16.2; cl 14.2 -> 9.8. Line ends did not change: in free mode most line ends run on to the next line and end about 180 ms late, because Ritsu lines always end at a rest and the rest detector only acts on rests of 1 s or more (`restMinSec`).

```bash
bun scripts/ritsu/build_ritsu.ts && bun scripts/ritsu/prepare_ritsu.ts       # once; prepare is about 40 s a song on the GPU
python scripts/ritsu/build_ritsu_ds.py                                       # training set (40 songs), .cache/ritsu_ds
python scripts/gtsinger/train_boundary.py --out .cache/boundary_model/ft_ritsu1 --init .cache/boundary_model/prod/best.pt \
  --data .cache/gtsinger_ds_full,.cache/ritsu_ds@0.3 --lr 3e-4 --eval-every 500 --patience 4 --max-steps 8000
bun scripts/gtsinger/bench_guided.ts --manifest .cache/ritsu/ritsu.test.json [--set beatSnapSec=0]
bun scripts/ritsu/analyze_ritsu.ts --manifest .cache/ritsu/ritsu.test.json --only guided   # error breakdown
```

## Reproducing

These commands made and measured the previous model. From the repository root, with the three projects prepared:

```bash
bun scripts/gtsinger/bench_guided.ts                 # the shipped configuration
python scripts/gtsinger/export_onnx.py <checkpoint.pt> packages/lyricsync/models/boundary --weights int8 --check <vocal.wav>
```
