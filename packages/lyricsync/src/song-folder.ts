// src/song-folder.ts
// The song folder: the layout the New Song wizard writes, also the input of the pve video editor.
//   <dir>/project.json                       marks the folder as a song
//   <dir>/user_input/prompt.yaml             mix and stem file names, nearest_bpm, tempo_changes, beat_pins, first_downbeat_s
//   <dir>/user_input/lyrics.sync.json        the lyricsync lyrics contract; optional "unannotatedLines"
//   <dir>/user_input/lyrics.calibrated.json  the human calibration and the sections (lyrics editor); the lead singer's
//   <dir>/user_input/lyrics.calibrated.<id>.json  the calibration of singer <id> (not the lead)
//   <dir>/user_input/lyrics.txt, lyrics.<id>.txt  the lyrics of the lead singer / of singer <id> (UST import)
//   <dir>/user_input/singers.json            the singers: UST VoiceDir -> singer id, one lead
//   <dir>/user_input/ust/*.ust               the UTAU files of the rendered vocal tracks
//   <dir>/user_input/ust.map.json            the sung UST notes of each lane -> syllables of its singer's lyrics (written by hand)
//   <dir>/generated/timing.ai.json           the beat grid (beatsync)
//   <dir>/generated/features.json            audio feature envelopes (beatsync features)
//   <dir>/generated/renders/index.json       the rendered vocal tracks (UTAU renders, wav files beside it)
//   <dir>/user_input/placements.json         the clips of each rendered vocal track on the beat grid (lyrics editor)
//   <dir>/generated/lyrics.json              the last free solve
//   <dir>/generated/notes.json               every placed UST note on the song grid (lyricsync notes)
//   <dir>/generated/transcription.json, .mid  the notes of the vocal, piano, bass, drum and other stems (lyricsync transcribe)
//   <dir>/lyricsync/                         the lyricsync workspace (evidence cache, anchors, results)
// This module imports only node:fs, node:path, the guards and the browser-safe parsers, so other tools can import it without the models
// (subpath export "lyricsync/song-folder"). prompt.yaml is parsed with Bun.YAML, so the prompt readers need Bun.
import * as fs from 'node:fs';
import * as path from 'node:path';
import type { BeatPin, FeaturesDocument, TempoChange } from 'beatsync';
import { parseCalibrationDoc, type CalibrationDoc } from './calibration-doc.ts';
import type { MeterChange } from './fixed-grid.ts';
import { parseUst, type Ust } from './formats/ust.ts';
import { isNumber, isRecord } from './guards.ts';
import { parsePlacements, parseRenderIndex, type Placements, type RenderIndex } from './placements.ts';
import { calibratedFileFor, parseSingers, type Singers } from './singers.ts';
import { parseTranscription, type Transcription } from './transcribe/types.ts';
import type { Language } from './types.ts';
import { parseUstMap, type UstMap } from './ust-import.ts';

export type { CalibrationDoc, CalLine, CalSection, CalWord } from './calibration-doc.ts';
export type { PlacementClip, PlacementLane, Placements, RenderEntry, RenderIndex } from './placements.ts';
export { clipTickRange, defaultPlacements, parsePlacements, parseRenderIndex, splitClip } from './placements.ts';
export type { Singer, Singers } from './singers.ts';
export { calibratedFileFor, leadSinger, lyricsFileFor, parseSingers, SINGER_ID_RE, singerOfVoiceDir } from './singers.ts';
export type { MeterChange } from './fixed-grid.ts';
export type { Ust, UstNote } from './formats/ust.ts';
export { parseUst, UST_TICKS_PER_BEAT } from './formats/ust.ts';
export { beatAt, beatTime } from './beat-grid.ts';
export type { NotesFile, PlacedNote } from './placed-notes.ts';
export { placedNotes } from './placed-notes.ts';
export type { UstImportFile, UstImportGrid, UstImportInput, UstMap, UstMapEntry, UstMapIssue, UstMapSection } from './ust-import.ts';
export { checkUstMap, formatUstMapIssue, importUst, mapSections, parseUstMap } from './ust-import.ts';
export type { FeaturesDocument } from 'beatsync';
export type { BassPart, DrumHit, DrumKind, DrumMethod, DrumsPart, OtherNote, OtherPart, OtherTrack, PedalSpan, PianoPart, TranscribedNote, Transcription, VocalNote, VocalPart } from './transcribe/types.ts';

/** A valid song id (also the folder name). */
export const SONG_ID_RE = /^[a-z0-9][a-z0-9_-]*$/;

/** One songs folder or several, searched in order. The first one is where new songs go. */
export type SongsRoots = string | string[];

export interface SongFolderPaths {
  dir: string;
  projectFile: string;
  userInputDir: string;
  generatedDir: string;
  workspaceDir: string;
  promptFile: string;
  lyricsSyncFile: string;
  calibratedFile: string;
  timingFile: string;
  featuresFile: string;
  generatedLyricsFile: string;
  vocalFusedFile: string;
  rendersDir: string;
  renderIndexFile: string;
  placementsFile: string;
  singersFile: string;
  ustDir: string;
  ustMapFile: string;
  notesFile: string;
  transcriptionFile: string;
  transcriptionMidiFile: string;
}

/** Stem files from prompt.yaml, as absolute paths. A key without stems is an empty array. */
export interface SongStems {
  /** Every vocal file: the one file, or every value of the vocal mapping (main_vocal first). */
  vocal: string[];
  /** The lead vocal: the one file, or main_vocal of the mapping. Null when the mapping has no main_vocal. */
  mainVocal: string | null;
  drums: string[];
  bass: string[];
  /** Read by `lyricsync transcribe` only. */
  piano: string[];
  /** Read by `lyricsync transcribe --only other` only. */
  other: string[];
}

/** How the beat grid is made: by the beat tracker, or as a constant tempo (see fixed-grid.ts). */
export type GridMode = 'tracked' | 'fixed';

function gridMode(value: unknown, file: string): GridMode {
  if (value === undefined || value === null || value === 'tracked') return 'tracked';
  if (value === 'fixed') return 'fixed';
  throw new Error(`${file}: grid must be "tracked" or "fixed".`);
}

/** user_input/prompt.yaml, with file names resolved to absolute paths. Files are not checked for existence. */
export interface SongPrompt {
  projectCode: string | null;
  songName: string | null;
  /** The full mix (files.song). */
  mixPath: string;
  /** files.lyrics, when present. */
  lyricsTextPath: string | null;
  stemsDir: string;
  stems: SongStems;
  nearestBpm: number | null;
  /** tempo_changes: from each `at` seconds the tempo is `bpm`. Empty when the song has one tempo. */
  tempoChanges: TempoChange[];
  /** beat_pins: beat number `beat` (0 = the first beat) is at `at` seconds, set by dragging bar lines in the editor. Empty when none is fixed. */
  beatPins: BeatPin[];
  firstDownbeat: number | null;
  /** `grid` of prompt.yaml: "tracked" (default, the beat tracker) or "fixed" (a constant tempo from nearest_bpm and first_downbeat_s; tempo_changes and beat_pins are ignored). */
  grid: GridMode;
  /** time_signatures: from bar `bar` on, a bar has `beats` beats. Only the fixed grid uses it. Empty when the song is 4/4. */
  timeSignatures: MeterChange[];
}

/** generated/timing.ai.json (beatsync output). */
export interface TimingAi {
  v?: number;
  model?: string;
  duration: number;
  bpm: number;
  beat_period: number;
  beats: number[];
  downbeats: number[];
}

export interface PromptManifest {
  /** The full mix. */
  songPath: string;
  nearestBpm: number | null;
  /** Tempo changes after the start of the song (see SongPrompt.tempoChanges). */
  tempoChanges: TempoChange[];
  /** Fixed beats (see SongPrompt.beatPins). */
  beatPins: BeatPin[];
  firstDownbeat: number | null;
  grid: GridMode;
  timeSignatures: MeterChange[];
}

export interface SongInputs {
  id: string;
  dir: string;
  workspaceDir: string;
  lyricsFile: string;
  language: Language;
  /** generated/vocal_fused.wav when the song has one (main + chorus), else the main vocal stem named in prompt.yaml. */
  vocalPath: string;
  beatsFile: string;
}

export function toRoots(roots: SongsRoots): string[] {
  return Array.isArray(roots) ? roots : [roots];
}

const isAbsoluteAnywhere = (p: string) => path.isAbsolute(p.replace(/\\/g, '/')) || path.win32.isAbsolute(p);

/** Locates a song folder: an absolute path, a relative path from the working directory, or an id in one of the roots. */
export function findSongDir(roots: SongsRoots, id: string): string | null {
  if (isAbsoluteAnywhere(id)) {
    return fs.existsSync(id) ? path.resolve(id) : null;
  }
  if (fs.existsSync(path.resolve(id)) && (fs.existsSync(path.resolve(id, 'lyricsync')) || fs.existsSync(path.resolve(id, 'project.json')))) {
    return path.resolve(id);
  }
  for (const root of toRoots(roots)) {
    const candidate = path.join(root, id);
    if (fs.existsSync(candidate)) return candidate;
  }
  return null;
}

/** The folder of song `id`: the existing location if found, else a new folder inside the first root. */
export function songDir(roots: SongsRoots, id: string): string {
  const found = findSongDir(roots, id);
  if (found) return found;
  if (isAbsoluteAnywhere(id)) return path.resolve(id);
  const primary = toRoots(roots)[0] ?? 'songs';
  return path.join(primary, id);
}

function existingSongDir(roots: SongsRoots, id: string): string {
  const found = findSongDir(roots, id);
  if (!found) {
    throw new Error(`Song "${id}" not found in any known song directories (${toRoots(roots).join(', ')}).`);
  }
  return found;
}

/** Every file path of the song folder `dir`. Nothing is read. */
export function songFolderPaths(dir: string): SongFolderPaths {
  const userInputDir = path.join(dir, 'user_input');
  const generatedDir = path.join(dir, 'generated');
  return {
    dir,
    projectFile: path.join(dir, 'project.json'),
    userInputDir,
    generatedDir,
    workspaceDir: path.join(dir, 'lyricsync'),
    promptFile: path.join(userInputDir, 'prompt.yaml'),
    lyricsSyncFile: path.join(userInputDir, 'lyrics.sync.json'),
    calibratedFile: path.join(userInputDir, 'lyrics.calibrated.json'),
    timingFile: path.join(generatedDir, 'timing.ai.json'),
    featuresFile: path.join(generatedDir, 'features.json'),
    generatedLyricsFile: path.join(generatedDir, 'lyrics.json'),
    vocalFusedFile: path.join(generatedDir, 'vocal_fused.wav'),
    rendersDir: path.join(generatedDir, 'renders'),
    renderIndexFile: path.join(generatedDir, 'renders', 'index.json'),
    placementsFile: path.join(userInputDir, 'placements.json'),
    singersFile: path.join(userInputDir, 'singers.json'),
    ustDir: path.join(userInputDir, 'ust'),
    ustMapFile: path.join(userInputDir, 'ust.map.json'),
    notesFile: path.join(generatedDir, 'notes.json'),
    transcriptionFile: path.join(generatedDir, 'transcription.json'),
    transcriptionMidiFile: path.join(generatedDir, 'transcription.mid'),
  };
}

function readJsonFile(file: string, what: string): unknown {
  if (!fs.existsSync(file)) throw new Error(`${what} not found: ${file}`);
  try {
    return JSON.parse(fs.readFileSync(file, 'utf8'));
  } catch (e) {
    throw new Error(`${file} is not valid JSON: ${e instanceof Error ? e.message : String(e)}`);
  }
}

/** Reads and checks generated/renders/index.json of the song folder `dir`. Null when the file is absent. */
export function readRenderIndex(dir: string): RenderIndex | null {
  const file = songFolderPaths(dir).renderIndexFile;
  if (!fs.existsSync(file)) return null;
  return parseRenderIndex(readJsonFile(file, 'Render index'));
}

/** Reads and checks user_input/placements.json of the song folder `dir`, against the render index when there is one. Null when the file is absent. */
export function readPlacements(dir: string): Placements | null {
  const file = songFolderPaths(dir).placementsFile;
  if (!fs.existsSync(file)) return null;
  return parsePlacements(readJsonFile(file, 'Placements'), readRenderIndex(dir) ?? undefined);
}

/** Reads and checks user_input/singers.json of the song folder `dir`. Null when the file is absent. */
export function readSingers(dir: string): Singers | null {
  const file = songFolderPaths(dir).singersFile;
  if (!fs.existsSync(file)) return null;
  return parseSingers(readJsonFile(file, 'Singers'));
}

/** Reads user_input/ust/<name> of the song folder `dir` (`name` is a lane's `ust`). */
export function readUst(dir: string, name: string): Ust {
  const file = path.join(songFolderPaths(dir).ustDir, name);
  if (!fs.existsSync(file)) throw new Error(`UST not found: ${file}`);
  try {
    return parseUst(fs.readFileSync(file));
  } catch (e) {
    throw new Error(`${file}: ${e instanceof Error ? e.message : String(e)}`);
  }
}

/** Reads and checks the shape of user_input/ust.map.json of the song folder `dir`. Null when the file is absent. */
export function readUstMap(dir: string): UstMap | null {
  const file = songFolderPaths(dir).ustMapFile;
  if (!fs.existsSync(file)) return null;
  return parseUstMap(readJsonFile(file, 'UST map'));
}

function readPromptRecord(file: string): Record<string, unknown> {
  if (!fs.existsSync(file)) throw new Error(`Song manifest not found: ${file}`);
  if (typeof Bun === 'undefined') throw new Error(`Reading ${file} needs the Bun runtime (Bun.YAML).`);
  const parsed: unknown = Bun.YAML.parse(fs.readFileSync(file, 'utf8'));
  if (!isRecord(parsed)) throw new Error(`${file} must be a YAML mapping.`);
  return parsed;
}

function stemList(value: unknown, key: string, file: string): string[] {
  if (value === undefined || value === null) return [];
  if (typeof value === 'string') return [value];
  if (Array.isArray(value) && value.every((v) => typeof v === 'string')) return value;
  throw new Error(`${file}: files.stems.${key} must be a file name or a list of file names.`);
}

/** `time_signatures` of prompt.yaml: a list of `{ bar: bar number, beats: beats per bar from there on }` in bar order; absent means 4/4. */
function timeSignatures(value: unknown, file: string): MeterChange[] {
  if (value === undefined || value === null) return [];
  const isCount = (v: unknown): v is number => isNumber(v) && Number.isInteger(v) && v >= 1;
  if (!Array.isArray(value) || !value.every((c) => isRecord(c) && isCount(c.bar) && isCount(c.beats))) {
    throw new Error(`${file}: time_signatures must be a list of { bar: number, beats: number } (whole numbers from 1).`);
  }
  const meter = value.map((c: MeterChange): MeterChange => ({ bar: c.bar, beats: c.beats }));
  meter.forEach((c, k) => {
    if (k > 0 && c.bar <= meter[k - 1]!.bar) throw new Error(`${file}: time_signatures must be in bar order (bar ${c.bar} is after bar ${meter[k - 1]!.bar}).`);
  });
  return meter;
}

/** `beat_pins` of prompt.yaml: a list of `{ beat: beat number, at: seconds }`; absent means no beat is fixed. Order is checked by the beat tracker. */
function beatPins(value: unknown, file: string): BeatPin[] {
  if (value === undefined || value === null) return [];
  if (!Array.isArray(value) || !value.every((p) => isRecord(p) && isNumber(p.beat) && isNumber(p.at))) {
    throw new Error(`${file}: beat_pins must be a list of { beat: number, at: seconds }.`);
  }
  return value.map((p: { beat: number; at: number }) => ({ beat: p.beat, at: p.at }));
}

/** `tempo_changes` of prompt.yaml: a list of `{ at: seconds, bpm }`; absent means the song keeps nearest_bpm throughout. Order is checked by the beat tracker. */
function tempoChanges(value: unknown, file: string): TempoChange[] {
  if (value === undefined || value === null) return [];
  if (!Array.isArray(value) || !value.every((c) => isRecord(c) && isNumber(c.at) && isNumber(c.bpm))) {
    throw new Error(`${file}: tempo_changes must be a list of { at: seconds, bpm: number }.`);
  }
  return value.map((c: { at: number; bpm: number }) => ({ at: c.at, bpm: c.bpm }));
}

/** Reads and checks user_input/prompt.yaml of the song folder `dir`. Needs files.song. */
export function readSongPrompt(dir: string): SongPrompt {
  const { promptFile, userInputDir } = songFolderPaths(dir);
  const prompt = readPromptRecord(promptFile);
  const files = prompt.files;
  if (!isRecord(files) || typeof files.song !== 'string') throw new Error(`${promptFile} needs files.song.`);
  const stems = files.stems === undefined ? {} : files.stems;
  if (!isRecord(stems)) throw new Error(`${promptFile}: files.stems must be a mapping.`);
  const stemsDir = path.join(userInputDir, typeof stems.folder === 'string' ? stems.folder : 'stems');
  const inStems = (name: string) => path.join(stemsDir, name);

  let vocal: string[];
  let mainVocal: string | null;
  if (isRecord(stems.vocal)) {
    const entries = Object.entries(stems.vocal);
    if (!entries.every(([, v]) => typeof v === 'string')) throw new Error(`${promptFile}: every value of files.stems.vocal must be a file name.`);
    const main = stems.vocal.main_vocal;
    mainVocal = typeof main === 'string' ? inStems(main) : null;
    const names = entries.map(([, v]) => v as string);
    vocal = (typeof main === 'string' ? [main, ...names.filter((n) => n !== main)] : names).map(inStems);
  } else {
    vocal = stemList(stems.vocal, 'vocal', promptFile).map(inStems);
    mainVocal = vocal[0] ?? null;
  }

  return {
    projectCode: typeof prompt.project_code === 'string' ? prompt.project_code : null,
    songName: typeof prompt.song_name === 'string' ? prompt.song_name : null,
    mixPath: path.join(userInputDir, files.song),
    lyricsTextPath: typeof files.lyrics === 'string' ? path.join(userInputDir, files.lyrics) : null,
    stemsDir,
    stems: {
      vocal,
      mainVocal,
      drums: stemList(stems.drums, 'drums', promptFile).map(inStems),
      bass: stemList(stems.bass, 'bass', promptFile).map(inStems),
      piano: stemList(stems.piano, 'piano', promptFile).map(inStems),
      other: stemList(stems.other, 'other', promptFile).map(inStems),
    },
    nearestBpm: isNumber(prompt.nearest_bpm) ? prompt.nearest_bpm : null,
    tempoChanges: tempoChanges(prompt.tempo_changes, promptFile),
    beatPins: beatPins(prompt.beat_pins, promptFile),
    firstDownbeat: isNumber(prompt.first_downbeat_s) ? prompt.first_downbeat_s : null,
    grid: gridMode(prompt.grid, promptFile),
    timeSignatures: timeSignatures(prompt.time_signatures, promptFile),
  };
}

/** Reads and checks generated/timing.ai.json of the song folder `dir`. */
export function readTimingAi(dir: string): TimingAi {
  const file = songFolderPaths(dir).timingFile;
  const raw = readJsonFile(file, 'Beat grid');
  const isNumberArray = (v: unknown): v is number[] => Array.isArray(v) && v.every(isNumber);
  if (!isRecord(raw) || !isNumber(raw.duration) || !isNumber(raw.bpm) || !isNumber(raw.beat_period) || !isNumberArray(raw.beats) || !isNumberArray(raw.downbeats)) {
    throw new Error(`${file} needs duration, bpm, beat_period, beats[] and downbeats[].`);
  }
  return {
    ...(isNumber(raw.v) ? { v: raw.v } : {}),
    ...(typeof raw.model === 'string' ? { model: raw.model } : {}),
    duration: raw.duration,
    bpm: raw.bpm,
    beat_period: raw.beat_period,
    beats: raw.beats,
    downbeats: raw.downbeats,
  };
}

/**
 * Reads and checks a calibration file of the song folder `dir`: the file of singer `singerId` (user_input/singers.json), or without
 * it the lead singer's file, user_input/lyrics.calibrated.json (also the file of a song without singers.json).
 */
export function readCalibratedLyrics(dir: string, singerId?: string): CalibrationDoc {
  const paths = songFolderPaths(dir);
  let file = paths.calibratedFile;
  if (singerId !== undefined) {
    const singers = readSingers(dir);
    if (!singers) throw new Error(`Singer "${singerId}": ${paths.singersFile} not found.`);
    const singer = singers.singers.find((s) => s.id === singerId);
    if (!singer) throw new Error(`Singer "${singerId}" is not in ${paths.singersFile}.`);
    file = path.join(dir, calibratedFileFor(singer));
  }
  return parseCalibrationDoc(readJsonFile(file, 'Calibrated lyrics'));
}

/** Reads and checks lyrics with timed syllables: a lyrics.calibrated.json, or the lyrics.json of a solve. */
export function readTimedLyrics(file: string): CalibrationDoc {
  const raw = readJsonFile(file, 'Timed lyrics');
  // A solved lyrics.json has no sections until someone adds them.
  return parseCalibrationDoc(isRecord(raw) && !('sections' in raw) ? { ...raw, sections: [] } : raw);
}

/** The lead's timed syllables: the calibrated lyrics, or the last solve (generated/lyrics.json). Null when the song has neither. */
export function readLeadLyrics(dir: string): CalibrationDoc | null {
  const { calibratedFile, generatedLyricsFile } = songFolderPaths(dir);
  const file = [calibratedFile, generatedLyricsFile].find((f) => fs.existsSync(f));
  return file === undefined ? null : readTimedLyrics(file);
}

const MIX_ENVELOPES = ['rms', 'low', 'mid', 'high'] as const;
const FEATURE_KEY_RE = /^[a-z][a-z0-9_]*$/;

/**
 * Reads and checks generated/features.json of the song folder `dir` (v1). The mix envelopes must be present.
 * Stem envelopes and onset keys are present only when the song had that stem or detector. All envelopes have the same length.
 */
export function readFeatures(dir: string): FeaturesDocument {
  const file = songFolderPaths(dir).featuresFile;
  const raw = readJsonFile(file, 'Audio features');
  if (!isRecord(raw) || raw.v !== 1 || !isNumber(raw.fps) || !isRecord(raw.envelopes) || !isRecord(raw.onsets)) {
    throw new Error(`${file} must be features v1: { v: 1, fps, envelopes, onsets }.`);
  }
  const { envelopes, onsets } = raw;
  let length = -1;
  for (const [key, env] of Object.entries(envelopes)) {
    if (!FEATURE_KEY_RE.test(key)) throw new Error(`${file}: invalid envelope key "${key}".`);
    if (!Array.isArray(env) || !env.every((v) => isNumber(v) && v >= 0 && v <= 1)) throw new Error(`${file}: envelopes.${key} must be numbers in 0..1.`);
    if (length !== -1 && env.length !== length) throw new Error(`${file}: envelopes.${key} has ${env.length} frames, the others ${length}.`);
    length = env.length;
  }
  for (const key of MIX_ENVELOPES) if (!(key in envelopes)) throw new Error(`${file}: envelopes.${key} is missing.`);
  for (const [key, list] of Object.entries(onsets)) {
    if (!FEATURE_KEY_RE.test(key)) throw new Error(`${file}: invalid onset key "${key}".`);
    if (!Array.isArray(list) || !list.every((o) => Array.isArray(o) && o.length === 2 && isNumber(o[0]) && isNumber(o[1]) && o[1] >= 0 && o[1] <= 1)) {
      throw new Error(`${file}: onsets.${key} must be [time s, strength 0..1] pairs.`);
    }
  }
  // Every field was checked above.
  return raw as unknown as FeaturesDocument;
}

/** Reads and checks generated/transcription.json of the song folder `dir` (lyricsync transcribe). Null when the file is absent. */
export function readTranscription(dir: string): Transcription | null {
  const file = songFolderPaths(dir).transcriptionFile;
  if (!fs.existsSync(file)) return null;
  return parseTranscription(readJsonFile(file, 'Transcription'));
}

/** The mix and tempo hints of song `id`. The mix must exist. */
export function readPromptManifest(roots: SongsRoots, id: string): PromptManifest {
  const prompt = readSongPrompt(existingSongDir(roots, id));
  if (!fs.existsSync(prompt.mixPath)) throw new Error(`Full mix not found: ${prompt.mixPath}`);
  return { songPath: prompt.mixPath, nearestBpm: prompt.nearestBpm, tempoChanges: prompt.tempoChanges, beatPins: prompt.beatPins, firstDownbeat: prompt.firstDownbeat, grid: prompt.grid, timeSignatures: prompt.timeSignatures };
}

/** The lyricsync inputs of song `id`: lyrics contract, language, vocal and beat grid. */
export function songInputs(roots: SongsRoots, id: string): SongInputs {
  const dir = existingSongDir(roots, id);
  const paths = songFolderPaths(dir);
  const prompt = readSongPrompt(dir);
  const lyrics = readJsonFile(paths.lyricsSyncFile, 'Lyrics contract');
  if (!isRecord(lyrics) || (lyrics.language !== 'en' && lyrics.language !== 'ja')) throw new Error(`${paths.lyricsSyncFile} must declare "language": "en" or "ja".`);
  let vocalPath = paths.vocalFusedFile;
  if (!fs.existsSync(vocalPath)) {
    if (prompt.stems.mainVocal === null) throw new Error(`${paths.promptFile} needs files.stems.vocal (a file name, or a mapping with main_vocal).`);
    vocalPath = prompt.stems.mainVocal;
  }
  if (!fs.existsSync(vocalPath)) throw new Error(`Vocal stem not found: ${vocalPath}`);
  return {
    id,
    dir,
    workspaceDir: paths.workspaceDir,
    lyricsFile: paths.lyricsSyncFile,
    language: lyrics.language,
    vocalPath,
    beatsFile: paths.timingFile,
  };
}

/** Removes the top-level `key` of prompt.yaml, with its block, from `lines`. */
function removeKey(lines: string[], key: string): void {
  const start = lines.findIndex((l) => new RegExp(`^${key}\\s*:`).test(l));
  if (start === -1) return;
  let end = start + 1;
  while (end < lines.length && (/^\s+\S/.test(lines[end]!) || /^-\s/.test(lines[end]!))) end++;
  lines.splice(start, end - start);
}

/**
 * `prompt` (the text of user_input/prompt.yaml) with its `time_signatures` block set after `grid`, which it must have; an empty
 * `meter` (4/4) removes the block. Every other line stays.
 */
export function withTimeSignatures(prompt: string, meter: readonly MeterChange[]): string {
  const eol = prompt.includes('\r\n') ? '\r\n' : '\n';
  const lines = prompt.split(/\r?\n/);
  removeKey(lines, 'time_signatures');
  const block = meter.length > 0 ? ['time_signatures:', ...meter.flatMap((c) => [`  - bar: ${c.bar}`, `    beats: ${c.beats}`])] : [];
  lines.splice(lines.findIndex((l) => /^grid\s*:/.test(l)) + 1, 0, ...block);
  return lines.join(eol);
}

/**
 * `prompt` (the text of user_input/prompt.yaml) with its beat map set: `nearest_bpm` is the tempo at the start, `changes` the
 * `tempo_changes` block and `pins` the `beat_pins` block after it (and after `first_downbeat_s` when there is one); none removes
 * the block. Every other line stays.
 */
export function withBeatMap(prompt: string, nearestBpm: number, changes: readonly TempoChange[], pins: readonly BeatPin[]): string {
  const eol = prompt.includes('\r\n') ? '\r\n' : '\n';
  const lines = prompt.split(/\r?\n/);
  const num = (v: number): string => String(Number(v.toFixed(3)));

  removeKey(lines, 'tempo_changes');
  removeKey(lines, 'beat_pins');

  const bpmLine = `nearest_bpm: ${num(nearestBpm)}`;
  const bpmAt = lines.findIndex((l) => /^nearest_bpm\s*:/.test(l));
  if (bpmAt === -1) lines.unshift(bpmLine);
  else lines[bpmAt] = bpmLine;

  const blocks = [
    ...(changes.length > 0 ? ['tempo_changes:', ...changes.flatMap((c) => [`  - at: ${num(c.at)}`, `    bpm: ${num(c.bpm)}`])] : []),
    ...(pins.length > 0 ? ['beat_pins:', ...pins.flatMap((p) => [`  - beat: ${p.beat}`, `    at: ${num(p.at)}`])] : []),
  ];
  if (blocks.length > 0) {
    const downbeatAt = lines.findIndex((l) => /^first_downbeat(_s)?\s*:/.test(l));
    const after = Math.max(lines.findIndex((l) => /^nearest_bpm\s*:/.test(l)), downbeatAt);
    lines.splice(after + 1, 0, ...blocks);
  }
  return lines.join(eol);
}

/**
 * `prompt` (the text of user_input/prompt.yaml) with its `grid` set: an existing `grid:` line is replaced; without one, "fixed" adds
 * `grid: fixed` after `nearest_bpm` (or at the top) and "tracked" (the default) leaves the text as it is. Every other line stays.
 */
export function withGridMode(prompt: string, grid: GridMode): string {
  const eol = prompt.includes('\r\n') ? '\r\n' : '\n';
  const lines = prompt.split(/\r?\n/);
  const at = lines.findIndex((l) => /^grid\s*:/.test(l));
  if (at !== -1) lines[at] = `grid: ${grid}`;
  else if (grid === 'fixed') lines.splice(lines.findIndex((l) => /^nearest_bpm\s*:/.test(l)) + 1, 0, 'grid: fixed');
  return lines.join(eol);
}
