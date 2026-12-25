// src/transcribe/index.ts
// `lyricsync transcribe`: the notes of a song's stems. Vocal: RMVPE, one note per syllable of the lyrics. Piano: Transkun. Bass: tsumugi.
// Drums: ADTOF, or rules on the spectrum. The "other" stem, only when asked for: dettato, if the user has it. See docs/transcribe.md.
import * as fs from 'node:fs';
import * as path from 'node:path';
import type { InferenceDevice } from 'beatsync';
import type { CalibrationDoc } from '../calibration-doc.ts';
import { writeMidi, type MidiOutGrid, type MidiOutTrack } from '../formats/midi-write.ts';
import { readLeadLyrics, readSongPrompt, readTimingAi, readTranscription, songFolderPaths } from '../song-folder.ts';
import { loadStereo, monoOf } from './audio.ts';
import { BASS_SAMPLE_RATE, transcribeBass } from './bass.ts';
import { DETTATO_SAMPLE_RATE, transcribeOther } from './dettato.ts';
import { DRUMS_SAMPLE_RATE, transcribeDrums } from './drums.ts';
import { PIANO_SAMPLE_RATE, transcribePiano } from './piano.ts';
import { DEFAULT_PARTS, PART_NAMES, round3, roundTime, type DrumKind, type DrumMethod, type PartName, type TranscribedNote, type Transcription } from './types.ts';
import { transcribeVocal } from './vocal.ts';

export { loadStereo, type StereoAudio } from './audio.ts';
export { transcribeBass } from './bass.ts';
export { dettatoNotes, transcribeOther, type DettatoOptions } from './dettato.ts';
export { transcribeDrums } from './drums.ts';
export { transcribePiano } from './piano.ts';
export { DEFAULT_PARTS, DRUM_KINDS, DRUM_METHODS, parseTranscription, PART_NAMES, type DrumMethod, type PartName } from './types.ts';
export { transcribeVocal } from './vocal.ts';

export interface TranscribeOptions {
  device?: InferenceDevice;
  onProgress?: (message: string) => void;
  /** The lyrics whose syllables give the vocal notes their rhythm. Null: RMVPE's own notes. */
  lyrics?: CalibrationDoc | null;
  /** What reads the drums (default `adtof`). `bands` needs no model and has no non-commercial part. */
  drumMethod?: DrumMethod;
  /** The dettato program that reads the "other" stem (default `dettato`, on PATH). */
  dettato?: string;
}

/** The files of each part; several files of one part are added together. */
export type PartFiles = Partial<Record<PartName, readonly string[]>>;

const rounded = <T extends TranscribedNote>(notes: readonly T[]): T[] =>
  notes.map((n) => ({ ...n, start: roundTime(n.start), end: roundTime(n.end), velocity: round3(n.velocity), ...('confidence' in n ? { confidence: round3(n.confidence as number) } : {}) }));

/** Transcribes the given stems. */
export async function transcribe(files: PartFiles, options: TranscribeOptions = {}): Promise<Transcription> {
  const { device = 'gpu', onProgress, lyrics = null, drumMethod = 'adtof', dettato } = options;
  const parts: Transcription['parts'] = {};
  // Every file is looked for before the first model runs.
  for (const f of Object.values(files).flat()) if (!fs.existsSync(f)) throw new Error(`Stem not found: ${f}`);
  // First, so that a missing dettato stops the run before the minutes of the other models.
  let other: Transcription['parts']['other'];
  if (files.other && files.other.length > 0) {
    const source = files.other.map((f) => path.basename(f));
    onProgress?.(`other: ${source.join(' + ')} (dettato; its first run downloads its models)`);
    const { tracks, notes } = await transcribeOther(loadStereo(files.other, DETTATO_SAMPLE_RATE), { command: dettato, device, onProgress });
    other = { source, method: 'dettato', tracks, notes: rounded(notes) };
  }
  for (const name of DEFAULT_PARTS) {
    const list = files[name];
    if (!list || list.length === 0) continue;
    const source = list.map((f) => path.basename(f));
    let shown = 0;
    const progress = (done: number, total: number): void => {
      const tenth = Math.floor((10 * done) / total);
      if (tenth > shown) onProgress?.(`${name}: ${tenth * 10}%`);
      shown = tenth;
    };
    onProgress?.(`${name}: ${source.join(' + ')}`);
    if (name === 'vocal') {
      const notes = await transcribeVocal(monoOf(loadStereo(list, 44100)), lyrics, device);
      parts.vocal = { source, method: lyrics ? 'rmvpe, one note per syllable' : 'rmvpe', notes: rounded(notes) };
    } else if (name === 'piano') {
      const { notes, pedals } = await transcribePiano(loadStereo(list, PIANO_SAMPLE_RATE), device, progress);
      parts.piano = { source, method: 'transkun 2.0', notes: rounded(notes), pedals: pedals.map((p) => ({ ...p, start: roundTime(p.start), end: roundTime(p.end) })) };
    } else if (name === 'bass') {
      parts.bass = { source, method: 'tsumugi bass_v2', notes: rounded(await transcribeBass(loadStereo(list, BASS_SAMPLE_RATE), device, progress)) };
    } else {
      const hits = await transcribeDrums(monoOf(loadStereo(list, DRUMS_SAMPLE_RATE)), drumMethod);
      parts.drums = { source, method: drumMethod === 'adtof' ? 'adtof' : 'band levels', hits: hits.map((h) => ({ ...h, time: roundTime(h.time), velocity: round3(h.velocity) })) };
    }
  }
  if (other) parts.other = other;
  return { v: 1, parts };
}

const DRUM_KEYS: Record<DrumKind, number> = { kick: 36, snare: 38, ghost: 38, tom: 47, hat: 42, crash: 49, cymbal: 49 };
/** MIDI channels of the instruments in the "other" stem. With more than 12 of them some share one. */
const OTHER_CHANNELS = [3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15];
/** Length of a drum note in the MIDI file. */
const DRUM_SECONDS = 0.05;

/** The transcription as a MIDI file: a track per part (per instrument in `other`), on the beats of `grid` (120 BPM without one). */
export function transcriptionMidi(doc: Transcription, grid: MidiOutGrid | null = null): Uint8Array {
  const { vocal, piano, bass, drums, other } = doc.parts;
  const tracks: MidiOutTrack[] = [];
  if (vocal) tracks.push({ name: 'Vocal', channel: 0, program: 53, notes: vocal.notes.map((n) => ({ ...n, ...(n.text === undefined ? {} : { lyric: n.text }) })) });
  if (piano) {
    const controls = piano.pedals.flatMap((p) => {
      const controller = p.pedal === 'sustain' ? 64 : 67;
      return [{ time: p.start, controller, value: 127 }, { time: p.end, controller, value: 0 }];
    });
    tracks.push({ name: 'Piano', channel: 1, program: 0, notes: piano.notes, controls });
  }
  if (bass) tracks.push({ name: 'Bass', channel: 2, program: 33, notes: bass.notes });
  if (drums) tracks.push({ name: 'Drums', channel: 9, notes: drums.hits.map((h) => ({ start: h.time, end: h.time + DRUM_SECONDS, pitch: DRUM_KEYS[h.drum], velocity: h.velocity })) });
  other?.tracks.forEach((t, i) => tracks.push({ name: `Other: ${t.name}`, channel: OTHER_CHANNELS[i % OTHER_CHANNELS.length]!, program: t.program, notes: other.notes.filter((n) => n.track === i) }));
  return writeMidi(tracks, grid);
}

/** Writes `<dir>/<name>.json` and `<dir>/<name>.mid`. */
export function writeTranscription(jsonFile: string, midiFile: string, doc: Transcription, grid: MidiOutGrid | null): void {
  fs.mkdirSync(path.dirname(jsonFile), { recursive: true });
  // One note per line: small enough to read, and a changed note is a one-line diff.
  const parts = Object.entries(doc.parts).map(([name, part]) => {
    const fields = Object.entries(part as object).map(([k, v]) =>
      Array.isArray(v) && typeof v[0] === 'object' ? `      ${JSON.stringify(k)}: [\n${v.map((n) => `        ${JSON.stringify(n)}`).join(',\n')}\n      ]` : `      ${JSON.stringify(k)}: ${JSON.stringify(v)}`,
    );
    return `    ${JSON.stringify(name)}: {\n${fields.join(',\n')}\n    }`;
  });
  fs.writeFileSync(jsonFile, `{\n  "v": 1,\n  "parts": {\n${parts.join(',\n')}\n  }\n}\n`, 'utf8');
  fs.writeFileSync(midiFile, transcriptionMidi(doc, grid));
}

export interface SongTranscription {
  doc: Transcription;
  jsonFile: string;
  midiFile: string;
  /** The parts that were transcribed now; the others were kept from the file. */
  done: PartName[];
  /** Parts without a stem in prompt.yaml. */
  missing: PartName[];
}

/**
 * Transcribes the stems of a song folder (files.stems of user_input/prompt.yaml: vocal, piano, bass, drums) into
 * generated/transcription.json and .mid. `only` names the parts to read instead, and is the only way to get `other`; the parts already in
 * the file stay. The vocal is the lead's (main_vocal), with the syllables of the lead's calibrated lyrics, or of the last solve
 * (generated/lyrics.json).
 */
export async function transcribeSong(dir: string, options: Omit<TranscribeOptions, 'lyrics'> & { only?: readonly PartName[] } = {}): Promise<SongTranscription> {
  const paths = songFolderPaths(dir);
  const { stems } = readSongPrompt(dir);
  const wanted = options.only ?? DEFAULT_PARTS;
  const all: Record<PartName, string[]> = { vocal: stems.mainVocal ? [stems.mainVocal] : [], piano: stems.piano, bass: stems.bass, drums: stems.drums, other: stems.other };
  const missing = wanted.filter((p) => all[p].length === 0);
  const done = PART_NAMES.filter((p) => wanted.includes(p) && all[p].length > 0);
  if (done.length === 0) throw new Error(`${paths.promptFile} names no stem for ${wanted.join(', ')} (files.stems).`);
  const lyrics = readLeadLyrics(dir);
  const before = readTranscription(dir);
  const timing = fs.existsSync(paths.timingFile) ? readTimingAi(dir) : null;
  const now = await transcribe(Object.fromEntries(done.map((p) => [p, all[p]])), { ...options, lyrics });
  const merged = { ...before?.parts, ...now.parts };
  const doc: Transcription = { v: 1, parts: Object.fromEntries(PART_NAMES.filter((p) => merged[p]).map((p) => [p, merged[p]])) };
  writeTranscription(paths.transcriptionFile, paths.transcriptionMidiFile, doc, timing);
  return { doc, jsonFile: paths.transcriptionFile, midiFile: paths.transcriptionMidiFile, done, missing };
}
