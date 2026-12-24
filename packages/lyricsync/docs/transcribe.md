# Notes of the stems (`lyricsync transcribe`)

`transcribe` writes what the stems of a song play: a pitch for every sung syllable, the piano and bass notes, and the drum hits. The result is a JSON file for programs and a MIDI file for a DAW. It is a command of its own: `prepare` and `solve` neither need nor read it, and the editor does not show it. `lyricsync sheet` prints it as text, bar by bar, with chords and the key ([sheet.md](sheet.md)).

```bash
lyricsync transcribe <song> [--only vocal,piano,bass,drums] [--json]
lyricsync transcribe --out <dir> [--vocal v.wav] [--piano p.wav] [--bass b.wav] [--drums d.wav] [--lyrics lyrics.calibrated.json] [--beats beats.json]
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
| Drums | No model. Each attack is told apart by the levels of 11 frequency bands just after it: `kick`, `snare`, `ghost` (a soft snare stroke), `hat`, `crash`. The stem's volume does not matter. | |

None of these is a non-commercial model.

The lyrics are the lead's `user_input/lyrics.calibrated.json`, or the last solve (`generated/lyrics.json`) when nothing is calibrated yet. A wrong syllable time gives a wrong note time, and often a wrong pitch.

The two note models are optional files of [models.json](../../../models.json) (119 MB together). Vocal and drums work without them. They are ONNX exports made by `scripts/transcribe/`; the search for the best set of notes in the models' scores is in `src/transcribe/semi-crf.ts`.

## Speed

On 4 CPU cores a 5.5 minute song took about 3 minutes each for piano and bass (run at the same time) and 26 s for vocal and drums together. It has not been timed on a GPU.

## How well it works

Measured on **one song** with clean stems from its composer, sung by a VOCALOID voice. There is no score to compare with and nobody has checked the notes by ear, so this says that the port is right, not that the notes are.

| Part | Compared with | Result |
|---|---|---|
| Bass | the Python original | all 893 notes, starts within 1 ms |
| Piano | the Python original | all 3,054 notes and 377 pedal spans, note starts within 0.1 ms |
| Drums | the script the limits were tuned in | all 2,358 hits |
| Vocal | the notes of another model, [GAME](https://github.com/openvpi/GAME), where that one is sure of itself | the same key on 561 of 577 syllables (97%); 510 of 514 (99%) where `confidence` is 0.7 or more |

## Limits

- Not tested on a human singer, or on stems separated from a mix, which are dirtier.
- **Vocal:** the lead only. A syllable sung over several keys gets the one it holds longest.
- **Drums:** the limits were tuned on that one song. They are relative to the loud hits of the stem, so a kit with another balance can come out differently: a snare much softer than the kick is a `ghost`. Toms and rides are not named, and a hat under a snare or a crash is not listed.
- **Piano and bass:** the models expect that instrument alone. Anything else in the stem is written down as piano or bass.
- For pitches you rely on, use the vocal notes with a `confidence` of 0.7 or more and check the rest by ear.
