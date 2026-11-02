# File formats

## Lyrics input (`--lyrics`)

Every sung line of the song, in order. The forced aligner reads the lyrics as one continuous text, so a sung line you leave out shifts everything after it.

### Plain text (`.txt`)

```
[Verse 1]                         section header (optional, applies to the lines below)
# a comment                       ignored, as are blank lines
i looking at the walls            one lyric line per line, words separated by spaces
re|con|cil|i|a|tion (oh) any      "|" gives explicit syllables; "(oh)" is a backing-vocal word
```

- Words with no `|` get their syllables automatically: the **count** comes from the dictionary pronunciation (one per vowel phone), the **split** from a maximal-onset rule (`loo|king`, `de|spair`).
- Auto-split is a heuristic. Measured against three human-annotated songs: syllable count agrees on 100% (English) / 99% (Japanese romaji) of words; the exact split of multi-syllable words agrees on ~72-75% (English) / 99% (Japanese). `init` prints every auto-split word so you can override the ones that matter with `|`.
- Syllable *texts* only feed an onset/coda letter class, so a respelling such as `fay|ding` is fine. The syllable **count** is what the timing granularity is.
- Japanese is romaji, split into morae (`ko|yo|i`); explicit syllables must be single morae, and the automatic split written out with `|` is always valid (also `ko|n|ni|chi|wa`, where the doubled `n` is a closure mora).
- Japanese `+` is a `|` whose two syllables the editor shows as one unit (`ko+n|ni|chi|wa`: `kon`, `ni`, `chi`, `wa`; `ni+i` for a held `nii`). It is display only: the syllables and the solver are the same as with `|`. The join is stored as `sylJoin` (one boolean per gap between a word's syllables) in `lyrics.sync.json` and `lyrics.calibrated.json`, never in the workspace definition. The karaoke monitor draws a joined run as one unit that fills over its whole span; the timeline and the lines panel keep one box per syllable.
- A word the dictionary does not know is an error naming the word.

### JSON (`.json`)

```json
{ "language": "en",
  "lines": [
    "plain text line, parsed like the .txt format",
    { "section": "chorus", "text": "optional display text",
      "words": [ "free",
                 { "w": "any", "syllables": ["an", "y"] },
                 { "w": "zzxqv", "phones": ["z", "ae", "k"] } ] }
  ] }
```

`phones` (dictionary phone names: lowercase ARPAbet for English, mora phones such as `k`, `a` for Japanese) replaces the dictionary lookup; it is how you align a word the dictionary lacks.

## Workspace (`<ws>/`)

```
lyricsync.json     manifest: language, vocal path, beat source, evidence key
lyrics.def.json    the resolved lyrics (words, syllables, phones)
anchors.json       pinned timings
evidence/          meta.json, notes.json, alignments.json, posteriors.bin, boundary.bin, boundary.json, beats.json
sliced/<line>.json cached per-line forced alignments of anchored lines
out/lyrics.json    the result            out/review.json   uncertainty ranking
```

The manifest's `evidenceKey` hashes the lyrics, the content of the vocal stem and of the beat source, the evidence format and the bundled boundary model. Paths in `lyricsync.json` are stored relative to the workspace with `/` separators, so a song folder can be copied or zipped to another machine and stays prepared. `solve` throws if the key no longer matches; `prepare` refreshes it (only the boundary queries when just the syllables changed).

## `anchors.json`

```json
{ "version": 1,
  "lines": { "3": { "start": 12.30, "end": 15.10, "boundaries": { "2": 13.42 } } } }
```

Key = line index (0-based). `start` is boundary 0 and `end` is boundary `m` (syllable count); `boundaries` holds interior boundaries `1..m-1`; boundary `j` is the start of the line's `j`-th syllable counted across its words. Times are seconds from the start of the vocal stem. A line with both `start` and `end` is solved in anchored mode.

## Output: `out/lyrics.json`

```json
{ "format": "words", "fps": 60, "method": "lyricsync",
  "lines": [ { "i": 0, "text": "i looking at the walls", "start": 38.6, "end": 43.66,
    "words": [ { "w": "looking", "start": 39.1, "end": 39.7, "conf": 0.95,
                 "syl": [[39.1, 39.4], [39.4, 39.7]], "sylText": ["loo", "king"] } ] } ] }
```

Times are seconds. Syllables tile their word and words tile their line contiguously. For a syllable whose both edges you pinned, the word also carries `sylCalibrated: [..booleans..]` and `calibrated: true` (the convention of the lyrics editor this format comes from). `conf` is a constant placeholder; use `review` for uncertainty.

## `out/review.json`

```json
{ "lines": [ { "line": 24, "mode": "free", "meanExpectedErrorMs": 147.2,
    "uncertain": [ { "boundary": 3, "time": 128.3, "expectedErrorMs": 255, "anchored": false, "syllable": "" } ] } ] }
```

`syllable` is the text of the syllable that starts at that boundary (empty for the line end). `expectedErrorMs` is a ranking signal, not a calibrated error bar (see [refinement.md](refinement.md)).

## Beats (`--beats`)

The JSON `beatsync` prints: `{ "v": 1, "model": "beat_this", "duration": 194.26, "bpm": 100, "beat_period": 0.6, "beats": [...], "downbeats": [...] }`. Only `beats` (strictly increasing seconds, at least 4) is required.

## Render index (`generated/renders/index.json`)

The tool that renders the UST files writes this file. The wav files are in the same folder. The editor reads them but does not write them.

```json
{ "v": 1, "tool": "utau", "toolVersion": "1.0", "sampleRate": 44100,
  "renders": [
    { "ust": "verse1.ust", "wav": "verse1.wav", "singer": "teto", "fallback": false,
      "tempo": 120, "ticks": 7680, "leadSamples": 2205, "seconds": 16.05, "ustSha256": "..." } ] }
```

- `leadSamples` is the number of samples before UST tick 0 in the wav.
- `fallback` is true when the tool used a fallback singer.
- Each `ust` occurs one time only.

## Placements (`user_input/placements.json`)

The user sets this file in the lyrics editor. Each rendered vocal track is a lane. A lane holds clips. A clip is one piece of the render at one position on the song beat grid.

```json
{ "v": 2, "lanes": [ { "id": "verse1#1", "ust": "verse1.ust", "block": "nannen mae ka no koto deshita", "clips": [
  { "id": "verse1#1/1", "atBeat": 32, "from": -48, "to": 960 },
  { "id": "verse1#1/2", "atBeat": 40, "from": 960, "to": 3840 }
] } ] }
```

Lane fields:

- `id` is unique. The default id is the UST file name without `.ust`, then `#1` (`verse1#1`). A second copy of the same render gets `#2`.
- `ust` must be a `ust` of the render index.
- `block` is the first line (romaji, as in the singer's lyrics file) of the lyric block that the lane sings. Empty (`""`) means that the lane sings no lyrics.
- `clips` is the list of clips. It can be empty.

Clip fields:

- `id` is unique in the lane. The first clip is `<laneId>/1`. A split gives the new clip `<laneId>/<n>`, where `n` is 1 more than the highest `n` in the lane.
- `atBeat` is the beat of the song beat grid where UST tick 0 of this clip is. It can be a fraction. `null` means that the clip is parked: it is silent and not on the timeline.
- `from` and `to` are UST ticks of the render. The clip plays ticks `from` to `to` (`to` is not included). `from` must be less than `to`. They can be fractions.
- `from` and `to` must be in the wav: from `min = -leadSamples / samplesPerTick` to `max = (seconds * sampleRate - leadSamples) / samplesPerTick`. Negative ticks are the lead-in before tick 0. The lead-in holds the first consonant.

Other rules:

- When the file is absent, each render gets one lane with one parked clip from `min` to `max` (the full wav).
- Unknown fields stay in the file when the editor writes it.
- An error names the file, the lane index, the clip index and the field.

Tick mapping (480 ticks per quarter note, at the render tempo):

- `secPerTick = 60 / tempo / 480`. `samplesPerTick = secPerTick * sampleRate`.
- Tick `t` is at sample `leadSamples + t * samplesPerTick` of the wav.

Clip time: `tick0 = beatTime(atBeat)`. `beatTime` uses the `beats` of `generated/timing.ai.json`. Between two beats, it interpolates linearly. Before the first beat and after the last beat, it extrapolates linearly. The clip starts at `tick0 + from * secPerTick` and stops at `tick0 + to * secPerTick`. In a clip, the render tempo does not change. The anchor of a clip is tick `max(from, 0)`: tick 0 when the clip holds it, else the clip start (a cut after tick 0). When the editor moves a clip, it snaps the time `T` of the anchor and sets `atBeat = beatOf(T - anchor * secPerTick)`, where `beatOf` is the inverse of `beatTime`. So with beat or bar snap, a clip that holds tick 0 gets an integer `atBeat`.

## Singers (`user_input/singers.json`)

The singers of the song. A UST belongs to the singer whose `voiceDir` is the UST `VoiceDir`.

```json
{ "v": 1, "singers": [
  { "id": "te", "voiceDir": "重音テト音声ライブラリー", "lead": true },
  { "id": "ko", "voiceDir": "koronba_04c" }
] }
```

- `id` matches `[a-z0-9_]+` and is unique.
- `voiceDir` is the UST `VoiceDir` without `%VOICE%`. It is unique.
- Exactly one singer has `"lead": true`.
- Files of a singer: the lead uses `user_input/lyrics.txt` (lyrics) and `user_input/lyrics.calibrated.json` (calibration). Each other singer uses `user_input/lyrics.<id>.txt` and `user_input/lyrics.calibrated.<id>.json`.
- A UST with a `VoiceDir` that is not in the list has no singer. Its notes go to `generated/notes.json` with `"singer": null`. It cannot carry lyrics.
- The lyrics files use the plain text syntax of this page in Japanese romaji: `|` splits syllables, `+` joins two syllables for display, `[Section]` headers. Each syllable is one mora.

## UST files (`user_input/ust/*.ust`)

UTAU files, Shift_JIS text. A lane's `ust` is the file name in `user_input/ust/`. The parser reads `Tempo` and `VoiceDir` of `[#SETTING]` and, of each `[#NNNN]` section, `Length` (ticks), `Lyric` and `NoteNum`. A note starts at the sum of the lengths of the notes before it. The lyric `R`, `r` or an empty lyric is a rest. Other sections and keys are ignored.

## Placed notes (`generated/notes.json`)

`lyricsync notes <song>` writes this file. It lists every sung UST note that a placed clip plays, for the video.

```json
{ "v": 1, "notes": [
  { "lane": "te_0#2", "clip": "te_0#2/1", "ust": "te_0.ust", "singer": "te", "idx": 5,
    "kana": "し", "pitch": 62, "beat": 239.25, "start": 106.33, "end": 106.44 }
] }
```

- A note at tick `t` with length `l` counts when a placed clip of its lane holds `t` (`from <= t < to`). When two clips of the lane hold it, the clip with the lowest index has it.
- `beat = atBeat + t / 480`. `start = beatTime(beat)`. `end = beatTime(atBeat + min(t + l, to) / 480)`: a note stops at the clip end.
- `idx` is the UST note number (`[#NNNN]`). `kana` is the UST lyric, `pitch` the `NoteNum`. Rests are not listed.
- `beat`, `start` and `end` are rounded to 1e-6. The notes are sorted by `start`, then by lane id.

## UST map (`user_input/ust.map.json`)

Written by hand. It maps the sung UST notes of each lane to the syllables of the singer's lyrics file.

```json
{ "v": 1,
  "lanes": {
    "te_a_1#1": [
      { "line": 0, "notes": [["な", "na"], ["ん", "n"], ["ね", "ne"], ["ん", "n"], ["ま", "ma"], ["え", "~"], ["ぎ", "gi", "t"]] }
    ]
  },
  "sections": [{ "name": "Intro", "bar": 1 }, { "name": "Verse 1", "bar": 9 }]
}
```

- The key is a lane id of `placements.json`. Only lanes with a `block` occur. The singer of the lane is the singer of its UST.
- Each entry covers one line of the singer's lyrics file. `line` is the 0-based index among the lyric lines (section headers and blank lines do not count).
- `notes` has one row per sung note of the lane's UST (rests are skipped), in order: `[ustKana, target, ...]`. `ustKana` is the UST note lyric.
- A target is the next syllable of the line, as written in the lyrics file. `"~"`: the note continues the syllable before it (a held vowel, a melisma). `"_"`: the note is not a syllable (a filler). `"~"` and `"_"` are valid only as the single target of a row.
- A row with several targets: one note sings several consecutive syllables of the line (a closure, a long vowel, two vowels across a word gap). The targets can cross a word gap.
- `sections` (optional): 1-based bars on the song grid (`downbeats` of `generated/timing.ai.json`, bar 1 = the first downbeat), in increasing order. Each section ends where the next starts, the last at the song end (`duration`).

Checks (`lyricsync import ust`). Each failure names the lane, the line and the UST note number:

- Every `ustKana` equals the lyric of the UST note at that position.
- Every target equals the next syllable of the line, in order. Every syllable of the line is used exactly once.
- Every sung note of the UST is listed exactly once, over the entries of the lane.
- Every lyric line of a singer with mapped lanes is mapped by exactly one lane.

## UST import (`lyricsync import ust <song>`)

For each singer with mapped lanes, the import writes the singer's calibration file (`lyrics.calibrated.json` format) from the placed notes (see Placed notes) and the map:

- A syllable starts at the start of its first placed note and ends at the end of its last placed note, `"~"` notes included.
- A note of a row with several targets is split evenly over those syllables, in order. These syllables get `sylCalibrated: false`. Every other syllable gets `sylCalibrated: true`. `calibrated` of a word or a line is not set.
- Word and line bounds come from their syllables. Lines are sorted by start. `method` is `"ust"`.
- The lead singer's file gets the sections of the map. The files of the other singers have no sections.
- The import overwrites the calibration files of the singers with mapped lanes and does not touch other files. A failed check or a syllable without a placed note stops the import before it writes a file. `--dry` runs every check and writes nothing.

## Training manifest

See [training.md](training.md).
