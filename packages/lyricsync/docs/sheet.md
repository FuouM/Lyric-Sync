# The song as text (`lyricsync sheet`)

`sheet` prints a song as text, a line per bar: chords, vocal notes and lyric, piano, bass, drums and loudness. It is for a reader that cannot hear the song, such as an AI agent that plans a video or edits the lyrics. It runs no model and no audio. It reads what the other commands wrote.

```bash
lyricsync sheet <song> [--bars 33-48] [--no-fold] [--no-heard-chords] [--out <file>] [--json]
```

| File of the song folder | What the sheet takes from it | Without it |
|---|---|---|
| `generated/timing.ai.json` | the bars | an error |
| `generated/transcription.json` (`lyricsync transcribe`) | the notes, the chords and the key | the sheet has sections, lyric and loudness only |
| `user_input/lyrics.calibrated.json`, or `generated/lyrics.json` (the last solve) | the syllables and the sections | no lyric and no sections |
| `generated/features.json` | the loudness | no loudness |

Nothing is written unless you pass `--out`, so a sheet is never older than its files. `--bars` prints some bars only. `--no-fold` prints repeated bars in full. `--no-heard-chords` works the chords out from the notes, also when there are [heard ones](#chords-heard-in-the-mix). `--json` prints the bars as data (`SongSheet` in `src/sheet/sheet.ts`), not folded.

## Example

[Twinkle, Twinkle, Little Star](../tests/helpers/twinkle.ts), the song of the unit tests. The start of the output also explains each column; that part is left out here.

```
120 BPM, 4 beats a bar, 14 bars, 28.5 s. Key: C major (fit 0.91; next F major 0.81).
Columns: bar | start in seconds | loud | chords | vocal | lyric | piano | bass | drums

## Verse 1: bars 3-6, 4.50-12.50 s
3 | 4.50 | 6 | 1 C | 1 C4, 2 C4, 3 G4, 4 G4 | Twin-kle twin-kle | 1 C4, 1.5 E4, 2 G4 | 1 C2 | [KC].h. S.h. K.K. S.h.
4 | 6.50 | 6 | 1 F, 3 C | 1 A4, 2 A4, 3 G4 | lit-tle star | 1 C4, 1.5 F4, 2 A4, 3 C4, 3.5 E4, 4 G4 | 1 F2, 3 C2 | =1
5 | 8.50 | 6 | 1 F, 3 C | 1 F4, 2 F4, 3 E4, 4 E4 | / How I won-der | =4 | 1 F2, 3 C2 | =1
6 | 10.50 | 6 | 1 G, 3 C | 1 D4, 2 D4, 3 C4 | what you are | 1 B3, 1.5 D4, 2 G4, 3 C4, 3.5 E4, 4 G4 | 1 G2, 3 C2 | =1

## Verse 2: bars 11-14, 20.50-28.50 s
11 | 20.50 | 9 | 1 C | =3 | / Twin-kle twin-kle | =3 | 1 C2 | =3
12-14 | 22.50 | 999 | same as 4-6
```

## How to read it

- **Bars:** bar 1 is the first downbeat and a pickup is bar 0, as in pve. A bar of another length says so: `48 (2 beats)`.
- **Beats** count from 1. Notes are moved to the nearest quarter of a beat, or to thirds in a bar with triplets. Two notes in one place keep their own times (`2.9 F2, 3.05 G2`).
- **Repeats:** `=12` in a column is what that column says in bar 12. `same as 4-6` repeats those bars in order. Only bars and cells that are equal are folded, so a single different note prints the cell again.
- **`?`** marks a vocal pitch with a `confidence` under 0.7 ([transcribe.md](transcribe.md)), a chord with a close rival, and a key with a close rival.
- **Chord names:** `C5` is an open fifth (C and G, no third), not the note C5. `C/E` is C over an E bass.
- **`!`** lines say what is missing, or which files do not agree.

## Chords heard in the mix

After `lyricsync transcribe <song> --only chords` ([transcribe.md](transcribe.md#chords-of-the-mix)) the chords column has the chords that lv-chordia heard in the whole mix, with its guitars and synths, and not those worked out from the notes. A song without a piano stem has chords too. The start of the output says which of the two it shows. The key still comes from the notes.

- Each beat gets the chord that sounds for most of it. The exact times are in `generated/transcription.json`.
- **`?`** marks a chord whose root and triad the model finds less likely than all others together.
- Extensions are named up to the 13th (`m9`, `7sus4`, `13`). There is no open fifth: a power chord comes out as another chord.

To compare them with those of the notes, print the sheet with and without `--no-heard-chords`.

## Chords from the notes, and the key

Without heard chords they come from the notes. For each beat the piano and bass notes are added up by pitch class: louder notes count more, a note fades after its start, and a note that only the sustain pedal holds counts half. Each of 132 chords (12 roots; major, minor, 7, maj7, m7, sus4, sus2, dim, m7b5, aug and open fifth) gets a score per beat: notes in the chord add to it, notes outside it and missing chord tones take away, and the lowest note counts extra when it is the root. The chords are the best chain, where a change costs least on a downbeat and most on beats 2 and 4. The constants were set by hand. A search over them, one at a time, on 91 other songs of the set below found nothing better by more than 0.3 points.

The key is the one whose usual use of the 12 notes (Albrecht and Shanahan, 2013) is most like the time each note sounds in the vocal, piano and bass. A section says `here more like ...` when another key fits its notes far better.

### How well it works

Measured on 818 songs of [POP909](https://github.com/music-x-lab/POP909-Dataset) (MIT), piano arrangements of Chinese pop songs. It has no human chord labels. Its two sets of labels were made by programs, one from the audio of the original recording and one from the MIDI notes, and **they agree with each other on 76% of the time**, so no score here can be read as "right".

| Share of the time with the same root and the same third | Audio labels | MIDI labels |
|---|---|---|
| All chords | 83% | 90% |
| Chords without a `?` (91% of the time) | 85% | 92% |
| Chords with a `?` | 61% | 66% |
| All chords, with 15% of the notes removed and wrong notes added to 10% | 77% | 83% |

Key, on the 676 of these songs with one labelled key: the same key in 89%, its relative (C major for A minor) in 8%. With a `?` it is right in 69%. A change of key is named in about half of the 8-bar stretches that have one, and by mistake in 3% of the others.

These are clean notes from a MIDI file. **It has not been measured on notes that `transcribe` read from audio.**

### Where to expect mistakes

- **Relative keys:** a song that moves between C major and A minor has the same notes in both.
- **Chords of a guitar or a synth** are not in the piano and bass stems, only in the [chords heard in the mix](#chords-heard-in-the-mix). Without those: where neither plays, there is no chord; where only the bass plays, the chord is a guess and gets a `?`.
- **Sevenths, sus and slash chords:** a passing note can look like a seventh, and a melody played on the piano counts like the chord under it.
- **Fast changes:** a chord of less than a beat is not found, and a change on beat 2 or 4 needs clear notes.
- **A distorted or very busy piano stem**, and stems split from a mix, give wrong notes, and those give wrong chords.
- **A wrong beat grid** puts everything in the wrong bar. The sheet cannot tell. Check the grid in the editor first.

## Limits

- It says what plays, not how it sounds: no instrument sounds, effects, mood or mix. Instruments other than the piano, bass and drums, and backing vocals, are not in the transcription.
- The vocal is the lead's.
- Notes shorter than a quarter of a beat and expressive timing are rounded away. The exact times are in `generated/transcription.json`.
