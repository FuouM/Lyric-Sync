# Drafting lyrics from the vocal, and comparing yours with it

The lyrics step of the New Song wizard can listen to the vocal stem. Without lyrics, **Draft from vocal** writes down the words it hears, so you correct a text instead of typing one. With lyrics in the editor, the button reads **Compare with vocal** and checks them ([below](#comparing-lyrics-you-have)). Both work for English and Japanese (in romaji). A draft is a starting point: the alignment needs the real lyrics, so listen and fix it before you go on.

## How well it does

Measured against the real lyrics, with no lyrics or times given to it:

| Songs | Words wrong or missing | Words added |
|---|---|---|
| 2 synthesised songs (*breaked*, *breaked_retro*) | 26% | 1.5% |
| 45 MUSDB songs (real singers, separated vocals) | 26% | 6% |

Typical mistakes: words that sound alike ("walks" for "walls"), invented names, and words left out where the singing is fast or layered.

Japanese is counted in morae (single sounds), after the conversion to romaji:

| Songs | Morae wrong or missing | Morae added |
|---|---|---|
| *suika_retro* | 27% | 3% |
| 10 songs of the Namine Ritsu database (one clean voice) | 12–32% per song | 1–4% per song |
| All 11 | 18.5% | 2% |

Typical mistakes there: kanji of another word that sounds similar, and lines skipped where the melody stretches the syllables. Reading kanji as romaji adds a few more: names, and words with several readings.

## How it works

`draftLyrics` in `src/draft.ts`:

1. **Pieces.** The song is cut into pieces of at most 24 s, each at the quietest moment of its last 10 s. Silent pieces are skipped.
2. **Words.** [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) hears each piece: the English part of its `en-es-it-pt` pack (`models/lyrics-draft/`) or its `ja` pack (`models/lyrics-draft-ja/`). It runs on the CPU, where a song takes about 10 s; a GPU is slower here, because it prepares itself anew for each length of piece.
3. **Lines.** A new line starts where the time since the last word started is over both 0.9 s and 2.5 times the song's usual time between words; before a word with a capital letter the time counts 1.3 times. Over 4 s starts a new stanza. Japanese uses the 0.9 s alone, and punctuation in place of capital letters.
4. **Romaji** (Japanese). The lines go through the same converter as "Convert from Japanese text" ([Mecari](https://github.com/google/mecari)).

The line rule was chosen on 23 of the MUSDB songs. On the other 22 it places line breaks with an F1 of 66 and writes 1.4 times as many lines as the real lyrics have, so expect to join some. The Japanese rule was chosen on 6 of the 11 songs (F1 62); on the other 5 it has an F1 of 67 and writes 1.4 times as many lines. Sections are not guessed.

The models (70 MB for English, 82 MB for Japanese) come with `bun run fetch-models`. They are optional: without them the listening button reports the missing file and the rest of the wizard works.

## Comparing lyrics you have

Paste the lyrics, press **Clean Up** if they come from a website, convert Japanese text to romaji, then press **Compare with vocal**. The text is not changed. The side panel shows:

- **How many lines were found.** The build takes roughly where each of them starts (within 3 s, up to 8 s before when its first word was not heard) as a hint for the aligners, like a time on a section header. A time you wrote on a header wins. A line that fits two places, such as a chorus of which one copy is missing, gets no hint.
- **Missing singing**, with Play, and Insert, which adds the lines where they are sung: in your own words where the passage repeats lines you have, in the heard words elsewhere.
- **Lines that are perhaps not sung**, with "Comment out". It is a hint: nothing is removed by itself. When less than 30% of the lyrics was heard, no line is called unsung.

The findings follow every change of the text. The heard words are kept in the song folder (`generated/heard.json`, with the hash of the vocal stem), so Edit Lyrics finds the rough starts again without listening again.

Measured on lyrics made from the real ones: a passage of about 20 words left out, or lines of another song added. The rules were chosen on 23 other English songs, except that 30% limit, which one of these songs showed the need for:

| | 22 English songs (MUSDB18 test) | 12 Japanese songs (10 of one voice) |
|---|---|---|
| Complete lyrics: lines with a right / wrong / no hint | 428 / 7 / 63 | 378 / 0 / 73 |
| Left-out passages found | 92 of 95 | 41 of 42 |
| Lines of an added verse found | 69 of 92 | 95 of 98 |
| Sung lines called unsung, complete lyrics | 1 of 511 | 1 of 451 |

What the hints do for the timing, English, with nothing pinned: lines over 2 s / over 5 s off with a passage left out go from 162 / 119 to 105 / 64 of 2157 (with the true starts as hints: 64 / 21), and with complete lyrics from 21 / 14 to 15 / 11 of 498. The effect on Japanese timing is not measured, nor are lyrics whose wording differs from the recording.

How it works (`src/lyrics/match-heard.ts`): both sides are words (Japanese: morae) as phones, aligned in order by a model that allows for misheard words and for whole passages that only one side has. The sum over all alignments says how sure a line's place is; the best one gives the missing and the unsung passages. `src/lyrics/compare.ts` turns that into the findings and the hints.

## Clean Up

For lyrics copied from a website or an .lrc file (`src/lyrics/cleanup.ts`). One undoable edit, and the side panel lists each change:

- `Chorus:`, `Verse 2` alone on a line and `【サビ】` become `[Section]` headers;
- `(x2)`, `[Chorus x2]` and `(Repeat chorus)` are written out; a repeat of a section that is not in the text becomes a comment;
- timestamps, file tags and the website's own words ("12 Contributors", "You might also like", "Embed") go;
- credits become `#` comments;
- typographic quotes, dashes, full-width spaces and symbols such as ♪ become plain text.

What may be sung stays: "hook" alone on a line, "(oh)", "music by the river".
