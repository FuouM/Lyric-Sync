// src/grid-song.ts
// `lyricsync grid`: writes generated/timing.ai.json of a song whose prompt.yaml says `grid: fixed` (see fixed-grid.ts).
import * as fs from 'node:fs';
import * as path from 'node:path';
import { loadAudioFile } from './audio/audio.ts';
import { fixedBeatGrid, midiMeter, type MeterChange } from './fixed-grid.ts';
import { parseMidi } from './formats/midi.ts';
import { backupSongFiles } from './song-backups.ts';
import { readSongPrompt, songFolderPaths, withTimeSignatures, type SongPrompt } from './song-folder.ts';
import type { BeatsDocument } from './workspace/session.ts';

/** The fixed grid of the mix in `prompt`: nearest_bpm, first_downbeat_s (0 when absent), time_signatures and the duration of the mix. */
export async function fixedGridOfPrompt(prompt: Pick<SongPrompt, 'mixPath' | 'nearestBpm' | 'firstDownbeat' | 'timeSignatures'>): Promise<BeatsDocument> {
  if (prompt.nearestBpm === null) throw new Error('grid: fixed needs nearest_bpm in prompt.yaml.');
  const audio = await loadAudioFile(prompt.mixPath, 44100);
  return fixedBeatGrid(prompt.nearestBpm, prompt.firstDownbeat ?? 0, audio.length / 44100, prompt.timeSignatures);
}

export interface GridResult {
  file: string;
  doc: BeatsDocument;
  timeSignatures: MeterChange[];
}

/**
 * Writes generated/timing.ai.json (and the workspace's evidence/beats.json when it exists) of the song folder `dir`. Needs `grid: fixed`.
 * With `midiFile` (MIDI or VSQ), its time signatures first replace `time_signatures` in prompt.yaml. Its bar 1 is bar 1 of the song.
 */
export async function writeFixedGrid(dir: string, midiFile?: string): Promise<GridResult> {
  const prompt = readSongPrompt(dir);
  if (prompt.grid !== 'fixed') throw new Error('grid needs "grid: fixed" in user_input/prompt.yaml (other songs get their beats from the editor or the wizard).');
  const paths = songFolderPaths(dir);
  if (midiFile !== undefined) {
    try {
      prompt.timeSignatures = midiMeter(parseMidi(new Uint8Array(fs.readFileSync(midiFile))));
    } catch (e) {
      throw new Error(`${midiFile}: ${e instanceof Error ? e.message : String(e)}`);
    }
  }
  const doc = await fixedGridOfPrompt(prompt);
  if (midiFile !== undefined) {
    backupSongFiles(dir, ['user_input/prompt.yaml'], 'time-signatures');
    fs.writeFileSync(paths.promptFile, withTimeSignatures(fs.readFileSync(paths.promptFile, 'utf8'), prompt.timeSignatures), 'utf8');
  }
  fs.mkdirSync(path.dirname(paths.timingFile), { recursive: true });
  fs.writeFileSync(paths.timingFile, `${JSON.stringify(doc, null, 2)}\n`, 'utf8');
  const evidenceBeats = path.join(paths.workspaceDir, 'evidence', 'beats.json');
  if (fs.existsSync(evidenceBeats)) fs.writeFileSync(evidenceBeats, `${JSON.stringify(doc)}\n`, 'utf8');
  return { file: paths.timingFile, doc, timeSignatures: prompt.timeSignatures };
}
