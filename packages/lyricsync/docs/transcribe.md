# Notes of the stems (`lyricsync transcribe`)

`transcribe` writes what the stems of a song play: a pitch for every sung syllable, the piano and bass notes, and the drum hits. When asked to, it also hears the [chords of the mix](#chords-of-the-mix). The result is a JSON file for programs and a MIDI file for a DAW. It is a command of its own: `prepare` and `solve` neither need nor read it, and the editor does not show it. `lyricsync sheet` prints it as text, bar by bar, with chords and the key ([sheet.md](sheet.md)).

```bash
lyricsync transcribe <song> [--only vocal,piano,bass,drums,chords] [--drum-method adtof|bands] [--json]
lyricsync transcribe --out <dir> [--vocal v.wav] [--piano p.wav] [--bass b.wav] [--drums d.wav] [--chords mix.wav] [--lyrics lyrics.calibrated.json] [--beats beats.json]
```

The first form reads the stems of `user_input/prompt.yaml` and writes `generated/transcription.json` and `generated/transcription.mid`. A part without a stem is left out, and with `--only` the other parts already in the file stay. The second form is for loose files. The formats are in [formats.md](formats.md#transcription-lyricsync-transcribe-song).

```yaml
files:
  stems:
    folder: stems
    vocal: { main_vocal: "lead.wav" }   # the lead alone, not the backing vocals
    piano: "piano.wav"                  # one file or a list, added together
    bass: "bass.wav"
    drums: "drums.wav"
```

## What reads each part

| Part | How | Model license |
|---|---|---|
| Vocal | [RMVPE](https://github.com/Dream-High/RMVPE), which `prepare` runs too. With timed lyrics each syllable is one note, from its start to its end, with the key that RMVPE's notes hold for most of it. Without lyrics the notes are RMVPE's own. | Apache-2.0 |
| Piano | [Transkun](https://github.com/Yujia-Yan/Transkun) 2.0: notes, velocities, and the sustain and soft pedals. | MIT |
| Bass | [tsumugi](https://github.com/anime-song/tsumugi) `bass_v2`. The model gives no velocity, so it is the level of the note's first 80 ms. | MIT |
| Drums | [ADTOF](https://github.com/MZehren/ADTOF): `kick`, `snare`, `tom`, `hat` and `cymbal` (a crash or a ride, it does not tell them apart). It gives no velocity, so that is the level of the stroke in the drum's frequency bands. A hat or a cymbal without a rise above 7 kHz is left out. | **CC BY-NC-SA 4.0** |
| Drums, `--drum-method bands` | No model. Each attack is told apart by the levels of 11 frequency bands just after it: `kick`, `snare`, `ghost` (a soft snare stroke), `hat`, `crash`. | |
| Chords, only with `--only chords` | [lv-chordia](https://github.com/openmirlab/lv-chordia), on the whole mix: [below](#chords-of-the-mix). | MIT |

ADTOF is the only non-commercial model here. For commercial use, or without its file, read the drums with `--drum-method bands`. The stem's volume does not matter to either.

The lyrics are the lead's `user_input/lyrics.calibrated.json`, or the last solve (`generated/lyrics.json`) when nothing is calibrated yet. A wrong syllable time gives a wrong note time, and often a wrong pitch.

The note models, ADTOF and lv-chordia are optional files of [models.json](../../../models.json) (130 MB together). The vocal, and the drums with `bands`, work without them. They are ONNX exports made by `scripts/transcribe/`; the search for the best set of notes in the models' scores is in `src/transcribe/semi-crf.ts`.

## Chords of the mix

```bash
lyricsync transcribe <song> --only chords
```

[lv-chordia](https://github.com/openmirlab/lv-chordia) packages the chord model of Jiang, Chen, Li and Xia (ISMIR 2019). It reads `files.song`, the whole mix, so it hears the guitars and synths that are in no stem here. **Without `--only chords`, `transcribe` does what it did before.** The other parts in the file stay, so it adds to a song that was transcribed before. `lyricsync sheet` then prints these chords ([sheet.md](sheet.md#chords-heard-in-the-mix)), and the MIDI file has a track with them, to listen to beside the song.

It names a root, one of 17 qualities (major, `m`, `7`, `maj7`, `m7`, `9`, `maj9`, `m9`, `11`, `13`, `sus2`, `sus4`, `7sus4`, `dim`, `dim7`, `m7b5`, `aug`) and, for major and minor chords, a bass that is not the root. Every change has a cost in the search, so a very short chord can be missed. The beat grid is not used: the times are those of the sound.

- **It was not tried on a real song here.** What its authors measured is in [their paper](https://archives.ismir.net/ismir2019/paper/000078.pdf).
- The spectrogram and the search are TypeScript (`src/transcribe/cqt.ts`, `chords.ts`). On 30 made-up songs (28 minutes, 946 chords) they gave the same chords and times as the Python package from the same samples. From the WAV files, which are resampled differently, 99.9% of the time had the same chord.
- `confidence` is the model's own probability for the root and triad. On the made-up songs with a lead, reverb and distortion the root and third were right on 84% of the beats with 0.5 or more, and on 51% of the others.

It runs on the CPU: about 10 s for 5 minutes of music on 4 cores.

## Speed

A 5.5 minute song on an RTX 3060 with DirectML: piano 34 s, bass 16 s, vocal 4 s. The drums run on the CPU, in 4 s. Other programs used the GPU at the time. On 4 CPU cores piano and bass took about 3 minutes each (run at the same time).

## How well it works

Measured on clean stems with a score or labels. F1 counts a note when its start is within 50 ms and its pitch (or its drum) is right. The files, the intervals and the scripts are on the `research` branch, in `research/transcribe/`.

| Part | Measured on | Result |
|---|---|---|
| Vocal, timed lyrics | one human singer ([CSD](https://zenodo.org/records/4916302), 5,353 syllables), a VOCALOID (1,428), UTAU voices (725) | the right key on 95%, 93% and 98% |
| Piano | recordings ([MAESTRO](https://magenta.tensorflow.org/datasets/maestro) test, 16 files); sampled pianos (BabySlakh, 19) | 0.98; 0.98. Clavinet 0.75 |
| Bass | recordings (IDMT-SMT-Bass, 17 files); sampled basses (BabySlakh, 20) | 0.95; 0.97 |
| Drums | real drummers (MDB Drums, 23 songs); loops (IDMT-SMT-Drums, 95) | kick, snare and all cymbals: 0.90 and 0.93. `bands`: 0.77 and 0.84 |

**Stems separated from a mix are much worse.** With Demucs, on 8 songs: piano 0.42 and bass 0.78.

## Limits

- Drums were not tested on stems separated from a mix.
- **Vocal:** the lead only. A syllable sung over several keys gets the one it holds longest.
- **Drums:** toms are often wrong (F1 0.28). Soft snare strokes are `snare` with a low velocity: naming them ghost notes by their level did not work on every song. On one song of electronic drums almost no crash was found, and a steady hat was written where the older rules hear none.
- **Drums, `bands`:** the limits were tuned on one song. They are relative to the loud hits of the stem, so a kit with another balance can come out differently: a snare much softer than the kick is a `ghost`. Toms and rides are not named, and a hat under a snare or a crash is not listed.
- **Piano and bass:** the models expect that instrument alone. Anything else in the stem is written down as piano or bass.
- **Chords:** a power chord has no third, and the model names one anyway. Tuning is found once for the song, so a song that changes its tuning comes out worse.
- For pitches you rely on, use the vocal notes with a `confidence` of 0.7 or more and check the rest by ear.
