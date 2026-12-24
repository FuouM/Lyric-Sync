// src/sheet/index.ts
// `lyricsync sheet`: a song folder as text, a line per bar, for a reader that cannot hear it. See docs/sheet.md.
import * as fs from 'node:fs';
import * as path from 'node:path';
import { readFeatures, readLeadLyrics, readTimingAi, readTranscription, songFolderPaths } from '../song-folder.ts';
import { buildSheet, type SongSheet } from './sheet.ts';

export { buildSheet, type SheetBar, type SheetChord, type SheetHit, type SheetInput, type SheetNote, type SheetPianoNote, type SheetSection, type SheetSyllable, type SheetVocalNote, type SongSheet } from './sheet.ts';
export type { Bar } from './bars.ts';
export type { Key } from './harmony.ts';
export { formatSheet, type SheetTextOptions } from './text.ts';

/** The sheet of the song folder `dir`. Needs generated/timing.ai.json; every other file is used when it is there. */
export function songSheet(dir: string): SongSheet {
  return buildSheet({
    title: path.basename(path.resolve(dir)),
    timing: readTimingAi(dir),
    transcription: readTranscription(dir),
    lyrics: readLeadLyrics(dir),
    features: fs.existsSync(songFolderPaths(dir).featuresFile) ? readFeatures(dir) : null,
  });
}
