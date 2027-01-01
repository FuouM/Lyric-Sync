# Drafting lyrics from the vocal

"Draft from vocal" in the New Song wizard's lyrics step writes down the words it hears in the vocal stem, so you correct a text instead of typing one. English only. It is a starting point: the alignment needs the real lyrics, so listen and fix the draft before you go on.

## How well it does

Measured against the real lyrics, with no lyrics or times given to it:

| Songs | Words wrong or missing | Words added |
|---|---|---|
| 2 synthesised songs (*breaked*, *breaked_retro*) | 26% | 1.5% |
| 45 MUSDB songs (real singers, separated vocals) | 26% | 6% |

Typical mistakes: words that sound alike ("walks" for "walls"), invented names, and words left out where the singing is fast or layered.

## How it works

`draftLyrics` in `src/draft.ts`:

1. **Pieces.** The song is cut into pieces of at most 24 s, each at the quietest moment of its last 10 s. Silent pieces are skipped.
2. **Words.** [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR)'s `en-es-it-pt` pack, its English part, hears each piece (`models/lyrics-draft/`). Its encoder runs on the chosen device, the two small networks that pick the words on the CPU.
3. **Lines.** A new line starts where the time since the last word started is over both 0.9 s and 2.5 times the song's usual time between words; before a word with a capital letter the time counts 1.3 times. Over 4 s starts a new stanza.

The line rule was chosen on 23 of the MUSDB songs. On the other 22 it places line breaks with an F1 of 66 and writes 1.4 times as many lines as the real lyrics have, so expect to join some. Sections are not guessed.

The models (70 MB) come with `bun run fetch-models`. They are optional: without them the button reports the missing file and the rest of the wizard works.
