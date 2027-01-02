# Pasted lyrics against the vocal draft: feasibility and design

Source read: `K:/REALAI/Lyric-Sync-pr` at 73dd255. Paths below are under `packages/lyricsync/`.

## What happens today

- The lyrics box takes any text; the only hint is "Type or paste the lyrics." (`web/src/components/wizard/LyricsStep.tsx:524`). Every change is linted (`web/src/components/NewSongWizard.tsx:143`), by spelling and syntax only (`web/server/wizard.ts:71`). Nothing compares the text with the vocal.
- "Draft from vocal" is disabled when the box holds text (`LyricsStep.tsx:933`, tooltip `:930`). Text typed while it listens wins and the draft is dropped (`:727-729`).
- `draftLyrics` returns `text` and `words` with rough start times (`src/draft.ts:24`, `:150-170`). The server keeps the text and drops the words (`web/server/wizard.ts:111-117`, `web/dev.ts:248`).
- Japanese in kanji and kana is refused until "Convert from Japanese text" is pressed (`src/lyrics/parse.ts:111`, `src/lyrics/kana-node.ts:44`).
- A time on a section header becomes `startsIn` of one line, 5 s either side (`src/lyrics/parse.ts:130`, `:136-165`). It reaches both forced aligners (`src/evidence/hubert.ts:528-532`, `src/evidence/decoder.ts:129-136`) and the whole-song aligner (`src/engine/global_align.ts:217`). `user_input/lyrics.sync.json` can carry it per line (`web/server/wizard.ts:172`). Edit Lyrics parses the text again (`web/server/syllables.ts:331`), so a window that is not in the text is lost there.
- `findRepeatSuggestions` (`src/lyrics/repeats.ts:43`) copies syllable marks between equal words; it knows nothing of sections. `matchInOrder` (`web/server/syllables.ts:48`) is an exact longest common subsequence, used by Edit Lyrics.
- Typical pasted text, run through `checkLyrics` (`today.ts`):

| Pasted | Today |
|---|---|
| `Chorus:`, `(Repeat chorus)`, `Written by John Smith` | accepted as sung lines, silently |
| `[Chorus x2]` | accepted, a section of that name, sung once |
| `(x2)`, `x2`, `...moon5Embed`, `walking…`, `down—the` | refused, "not in the dictionary" |
| `12 Contributors`, a dash alone, `2`, `[00:12.50]`, `【サビ】`, `［サビ］` | refused, "has no letters" |

## Method

- `matcher.ts`: words (Japanese: morae) as phones. A pair model aligns pasted and heard units in order, with moves for misheard units and for whole passages that only one side has. The sum over all alignments says how certain a line's place is (no window when it is spread); the best alignment gives missing and unsung passages. A match takes about 0.3 s in JavaScript.
- English: 45 MUSDB songs. Even-indexed (23) chose the rules, odd-indexed (22) did not, with one exception: `minHeard` (no "not sung" claims when under 30% of the text was heard) was added after PR_Happy_Daze, a held-out song, showed the need.
- Drafts: the app's own `draftLyrics` for all 22 held-out songs, 3 tuning songs and meltdown (`hear.ts`, 926 s of CPU). The other 20 tuning songs use the saved word list `.cache/tiny_test/words.json` (same model, other runtime). On 3 tuning songs the app's drafts gave 83 of 94 right windows, the saved ones 89.
- Japanese: suika_retro, meltdown and 10 Ritsu songs (one voice). They chose nothing except `piecePhones` and `pieceShare`, which only affect the wording of the suggested text.
- Sections: MUSDB has no stanza marks. A passage is a run of whole lines of about 20 words; "repeated" when at least 80% of it is sung elsewhere, "unique" when at most 45% is.
- Labels: 0.2 s is taken off MUSDB word times, as in docs/guided.md.

## Matching

Right = the window holds the true start. Windows are 3 s either side; up to 8 s back when the first word was not heard.

| Songs, case | Cases | Right windows | Wrong | None | Missing passage found | Unsung lines found | Sung lines flagged |
|---|---|---|---|---|---|---|---|
| tuning, complete | 23 | 460 (85.5%) | 3 | 75 | - | - | 6/554 |
| tuning, repeat left out | 45 | 917 (87.5%) | 10 | 121 | 41/45 | - | 9/1085 |
| tuning, unique left out | 59 | 1066 (86.7%) | 6 | 157 | 55/59 | - | 14/1266 |
| tuning, verse added | 44 | 883 (85.1%) | 5 | 150 | - | 125/136 | 16/1070 |
| tuning, one line added | 46 | 919 (85.4%) | 7 | 150 | - | 41/46 | 15/1108 |
| tuning, repeat pasted twice | 45 | 1010 (86.2%) | 11 | 151 | - | 115/129 | 15/1085 |
| **held-out, complete** | 22 | 428 (85.9%) | 7 | 63 | - | - | 1/511 |
| **held-out, repeat left out** | 45 | 860 (85.8%) | 15 | 127 | 43/45 | - | 5/1026 |
| **held-out, unique left out** | 50 | 1031 (89.3%) | 11 | 113 | 49/50 | - | 2/1182 |
| **held-out, verse added** | 36 | 703 (87.2%) | 13 | 90 | - | 69/92 | 5/828 |
| **held-out, one line added** | 40 | 750 (85.0%) | 13 | 119 | - | 28/40 | 3/908 |
| **held-out, repeat pasted twice** | 45 | 948 (85.8%) | 21 | 136 | - | 86/108 | 4/1026 |
| Japanese, complete | 12 | 378 (83.8%) | 0 | 73 | - | - | 1/451 |
| Japanese, repeat left out | 8 | 174 (87.4%) | 1 | 24 | 8/8 | - | 0/199 |
| Japanese, unique left out | 34 | 965 (84.1%) | 1 | 182 | 33/34 | - | 2/1148 |
| Japanese, verse added | 24 | 755 (83.7%) | 0 | 147 | - | 95/98 | 2/902 |
| Japanese, one line added | 24 | 754 (83.6%) | 0 | 148 | - | 16/24 | 2/902 |
| Japanese, repeat pasted twice | 8 | 182 (78.4%) | 2 | 48 | - | 16/33 | 0/199 |

- Without `minHeard`, held-out "complete" flags 11/511 sung lines and "one line added" 23/908.
- Plain word matching (`baseline.ts`: `matchInOrder` by spelling, as an earlier test did it) on held-out: 47 wrong windows with complete lyrics instead of 7, 122 instead of 15 with a repeat left out, and 50/511 sung lines flagged instead of 1.
- "Missing" alarms with complete lyrics: 13 in 7 of 23 tuning songs, 9 in 5 of 22 held-out songs, 0 in 12 Japanese songs. At all 22 the reference lyrics have under half as much text as was heard at that time (`referenceLacks` in `eval.ts`), e.g. "Now I pray for the rain to wash it away because I know in my life". They look like real gaps of the reference, so a false-alarm rate for English cannot be given: no song here is known to be complete.
- Text offered for a missing repeat, pasted words where it repeats them and heard words elsewhere: 23.6% word errors on held-out against 33.9% for the draft alone (tuning 28.6 / 43.4, Japanese morae 18.5 / 23.7). For a unique passage it is no better than the draft: 23.3 / 23.5 (Japanese 26.5 / 22.2, worse).
- Repeat guard (no window for a line that a missing run could also be): saves 2 of 17 wrong windows with a repeat left out, costs 22 right ones (held-out). It can be dropped.

## Timing (MUSDB, both forced aligners run again)

`logits.ts` ran the shared encoder and both aligners' heads on the GPU once per song. `solve.ts` decodes them with `HubertAligner.alignFullSong` for each shortened text and its `startsIn`, computes the boundary queries for that text, and calls `solveGuided` with the same windows. Pitch, phones, edges and boundary frames come from `ws.whisper3`. With complete lyrics this gives exactly the saved base alignment (0 of 1065 lines differ by over 0.5 s). No beat snap, nothing pinned.

Lines over 2 s off / over 5 s off:

| Songs, case | Lines | No windows | Matcher windows | One line in 4, as header times | True times (limit) |
|---|---|---|---|---|---|
| tuning, complete | 538 | 23 / 8 | 21 / 6 | - | - |
| tuning, repeat left out | 1048 | 61 / 43 | 46 / 29 | 53 / 35 | 24 / 8 |
| tuning, unique left out | 1229 | 84 / 59 | 55 / 28 | 75 / 48 | 35 / 5 |
| **held-out, complete** | 498 | 21 / 14 | 15 / 11 | - | - |
| **held-out, repeat left out** | 1002 | 83 / 59 | 61 / 39 | 77 / 52 | 37 / 11 |
| **held-out, unique left out** | 1155 | 79 / 60 | 44 / 25 | 69 / 52 | 27 / 10 |

- Held-out, both left-out cases: 162 -> 105 lines over 2 s; 2.6 fewer per 100 lines (95% interval 1.2 to 4.4, songs resampled); 16 songs better, 1 worse (We_Fell_From_The_Sky_Not_You, 3 -> 7) of 19.
- Writing the missing passage back in its true words, without windows, leaves 87 of those 2157 lines over 2 s (from the complete solve). The two help in different ways.

## Not measured

- Real pasted text. All cases are made from the reference lyrics; wording that differs from the recording is not tested.
- Kanji pasted by a user: the Japanese texts here are romaji already. Conversion errors on the pasted side would lower the match.
- The effect of windows on Japanese timing, and on lyrics with unsung lines.
- Separated stems with bleed: MUSDB vocals are true stems. The "is there room" test uses the vocal's loudness.
- Times of `(x2)`, credits and header clean-up rules: only today's behaviour was run, no clean-up was built.

## Run again

`hear.ts <ids>` (model, CPU), `APP=1 GROUP=en-held bun eval.ts en`, `APP=1 GROUP=en-tune bun eval.ts en`, `bun eval.ts ja`, `PLAIN=1` for the baseline, `"minHeard=0"` / `"repeatGuard=0"` as second argument, `logits.ts` (model, GPU), `APP=1 bun solve.ts <shard> 7`, `bun solve_report.ts 1`, `bun today.ts`. Outputs: `results.*.txt`, `plain.*.txt`, `noguard.*.txt`, `nominheard.*.txt`. (`fix_names.ts` was a one-time repair of a key name in `solve.*.json`; `solve.ts` is corrected.)
