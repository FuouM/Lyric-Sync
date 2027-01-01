# Drafting lyrics from the vocal

"Draft from vocal" in the New Song wizard's lyrics step writes down the words it hears in the vocal stem, so you correct a text instead of typing one. It works for English and Japanese, which it writes in romaji. It is a starting point: the alignment needs the real lyrics, so listen and fix the draft before you go on.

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

The models (70 MB for English, 82 MB for Japanese) come with `bun run fetch-models`. They are optional: without them the button reports the missing file and the rest of the wizard works.
