// packages/lyricsync/web/server/wizard.ts
// New-song wizard backend (local dev server): turns raw inputs into a song folder the editor opens, in the song-folder layout
// (src/song-folder.ts; the same as probable-video-editor projects, so its project scripts work on it too).
//
// <songs>/<id>/
//   project.json                       video project with only the song asset (assets.song.src = the mix)
//   user_input/prompt.yaml             song and stem names, nearest_bpm, grid (fixed = exact BPM), tempo_changes, beat_pins, first_downbeat_s
//   user_input/<mix>, user_input/stems/<vocal>
//   user_input/lyrics.txt              the lyrics as typed;  user_input/lyrics.sync.json  the parsed lyrics contract
//   generated/timing.ai.json           beat grid (beatsync)
//   generated/features.json            audio feature envelopes (beatsync features), the input of the pve video editor
//   lyricsync/                         workspace: init + prepare (evidence), free solve -> out/lyrics.json
//   generated/lyrics.json              copy of the solver's out/lyrics.json (system generated)
//   generated/heard.json               the words heard in the vocal stem, when the wizard listened to it: they say roughly where each line starts
//   user_input/lyrics.calibrated.json  start of the human calibration: the free solve, nothing pinned
//
// The build is a pipeline of stages; a stage whose result exists is skipped, so a failed build resumes where it stopped.
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";
import { checkBeatPins, checkTempoChanges, computeFeatures, type BeatPin, type TempoChange } from "../../../beatsync/src/index.ts";
import { songBeatsDocument } from "./beats.ts";
import { inferenceDevice } from "./device.ts";
import {
  emptyAnchors,
  lintLyricsText,
  lyricsSectionOutline,
  parseLyricsText,
  pronunciationKey,
  readLyricsFile,
  scanLyricLines,
  Session,
  type AutoSplitNote,
  type Language,
  type LyricsDefinition,
  type LyricsIssue,
  type ParsedLyrics,
  type Pronunciations,
  type SectionOutline,
  type SylJoins,
} from "../../src/index.ts";
import type { BeatsDocument, ConsensusLine } from "../../src/index.ts";
import { isRecord, isStringArray } from "../../src/guards.ts";
import { parseWav, resample, toMono } from "../../src/audio/audio.ts";
import { draftLyrics, type LyricsDraft } from "../../src/draft.ts";
import { addHeardStarts, parseHeardSong, type HeardSong } from "../../src/lyrics/compare.ts";
import { dictionaryG2P, japaneseLyricsToRomaji, type KanaConversion } from "../../src/lyrics/index.ts";
import { findSongDir, readPromptManifest, readSongPrompt, SONG_ID_RE, songDir, songFolderPaths, songInputs, withBeatMap, type GridMode, type SongsRoots } from "../../src/song-folder.ts";

export interface WizardJob {
  project: string;
  state: "running" | "done" | "error";
  log: string[];
  error?: string;
}

let job: WizardJob | null = null;

export function currentJob(): WizardJob | null {
  return job;
}

export interface LyricsCheckResult {
  ok: boolean;
  issues: LyricsIssue[];
  lines: number;
  syllables: number;
  sections: SectionOutline[];
  autoSplit: AutoSplitNote[];
  error?: string;
}

/** Lints the lyrics (every unknown word at once); counts lines, syllables and sections live. */
export function checkLyrics(text: string, language: Language, pronunciations: Pronunciations): LyricsCheckResult {
  let issues: LyricsIssue[] = [];
  try {
    issues = lintLyricsText(text, language, pronunciations);
  } catch (e: unknown) {
    issues = [{ line: 0, word: "", message: e instanceof Error ? e.message : String(e), unknown: false }];
  }

  const sections = lyricsSectionOutline(text);
  let linesCount = 0;
  let syllablesCount = 0;
  let autoSplit: AutoSplitNote[] = [];

  try {
    const parsed = parseLyricsText(text, language, pronunciations);
    linesCount = parsed.definition.lines.length;
    syllablesCount = parsed.definition.lines.reduce((n, l) => n + l.words.reduce((m, w) => m + w.syllables.length, 0), 0);
    autoSplit = parsed.autoSplit;
  } catch {
    for (const l of scanLyricLines(text)) {
      linesCount++;
      for (const tok of l.tokens) syllablesCount += tok.word.split(language === "ja" ? /[|+]/ : "|").length;
    }
  }

  return {
    ok: issues.length === 0,
    issues,
    lines: linesCount,
    syllables: syllablesCount,
    sections,
    autoSplit,
    error: issues.length > 0 && issues[0] && !issues[0].unknown ? issues[0].message : undefined,
  };
}

/** Validates hand-added pronunciations: keys as pronunciationKey makes them, phones from the dictionary's inventory. */
export type JapaneseConversionResult = ({ ok: true } & KanaConversion) | { ok: false; error: string };

/** Hears the words of a vocal stem (WAV): `text` is the "Draft from vocal" (Japanese in romaji), `heard` what "Compare with vocal" needs. */
export async function hearVocal(vocal: File, language: Language): Promise<Pick<LyricsDraft, "text" | "heard">> {
  const { samples, channels, sampleRate } = parseWav(await vocal.arrayBuffer());
  const mono = toMono(samples, channels);
  const { text, heard } = await draftLyrics(sampleRate === 44100 ? mono : resample(mono, sampleRate, 44100), { language });
  if (text === "") throw new Error("No words were heard in the vocal stem.");
  return { text, heard };
}

const fileHash = (file: string) => crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex");

/** The words heard in the song's vocal stem (generated/heard.json), or null when there are none or the stem is another file now. */
export function readHeardSong(songFolder: string, vocalPath: string): HeardSong | null {
  const file = path.join(songFolder, "generated", "heard.json");
  if (!fs.existsSync(file)) return null;
  const raw: unknown = JSON.parse(fs.readFileSync(file, "utf8"));
  return isRecord(raw) && raw.vocalSha256 === fileHash(vocalPath) ? parseHeardSong(raw) : null;
}

// "Convert from Japanese text": kanji/kana lines -> romaji the wizard can check (src/lyrics/kana.ts, Mecari's WebAssembly
// build). Lines already in romaji, comments, [Sections] and @pronunciations are kept as they are.
export async function convertJapanese(text: string): Promise<JapaneseConversionResult> {
  try {
    return { ok: true, ...(await japaneseLyricsToRomaji(text)) };
  } catch (e: unknown) {
    const msg = e instanceof Error ? e.message : String(e);
    const missing = /Model file is missing|ENOENT|Cannot find module/i.test(msg);
    return { ok: false, error: missing ? `The Japanese reader (Mecari) isn't downloaded yet: run "bun run fetch-models" at the repository root, then try again.` : msg };
  }
}

export function parsePronunciations(raw: unknown, language: Language): Pronunciations {
  if (!isRecord(raw)) throw new Error("Pronunciations must be an object of word -> phones.");
  const inventory = dictionaryG2P(language).phoneSet();
  const out: Pronunciations = {};
  for (const [word, phones] of Object.entries(raw)) {
    if (!isStringArray(phones) || phones.length === 0 || !phones.every((p) => inventory.has(p))) {
      throw new Error(`The pronunciation of "${word}" must be phones of the ${language} dictionary.`);
    }
    out[pronunciationKey(word)] = phones;
  }
  return out;
}

export interface CreateInput {
  id: string;
  language: Language;
  bpm: number;
  /** Tempo changes after the start of the song, increasing in time. */
  tempoChanges: TempoChange[];
  /** Beats fixed by tapping along (see SongPrompt.beatPins); empty when none is. */
  beatPins: BeatPin[];
  firstDownbeat: number | null;
  /** "fixed": exact BPM, beats at first downbeat + k * 60 / bpm without the beat tracker (tempo changes are kept but ignored). */
  grid: GridMode;
  lyrics: string;
  pronunciations: Pronunciations;
  mix: File;
  vocal: File;
  /** The words heard in `vocal`, when the wizard listened to it. */
  heard: HeardSong | null;
}

const yamlString = (s: string) => JSON.stringify(s);
const safeName = (name: string, what: string) => {
  const base = path.basename(name);
  if (!/\.wav$/i.test(base)) throw new Error(`The ${what} must be a .wav file, got "${name}".`);
  return base;
};

/** The `lines` of user_input/lyrics.sync.json: the definition, plus the `+` joins of the text (display only; the solver reads the syllables). */
export function syncLines(parsed: ParsedLyrics) {
  return parsed.definition.lines.map((l, li) => ({
    ...(l.section ? { section: l.section } : {}),
    ...(l.startsIn ? { startsIn: l.startsIn } : {}),
    text: l.text,
    words: l.words.map((w, wi) => {
      const join = parsed.sylJoin[li]![wi];
      return { w: w.w, syllables: w.syllables, ...(w.phones ? { phones: w.phones } : {}), ...(join ? { sylJoin: join } : {}) };
    }),
  }));
}

/** Validates everything that can be checked up front, writes the inputs, then starts the build. */
export async function createSong(songsRoot: string, input: CreateInput): Promise<void> {
  if (job?.state === "running") throw new Error(`A build is already running (${job.project}). Wait for it to finish.`);
  if (!SONG_ID_RE.test(input.id)) throw new Error("The song id must be lowercase letters, digits, - or _, starting with a letter or digit.");
  if (!Number.isFinite(input.bpm) || input.bpm < 40 || input.bpm > 260) throw new Error("The tempo must be between 40 and 260 BPM.");
  if (input.firstDownbeat !== null && !(input.firstDownbeat >= 0)) throw new Error("The first downbeat must be a time in seconds, 0 or more.");
  checkTempoChanges(input.bpm, input.tempoChanges);
  for (const c of input.tempoChanges) if (c.bpm < 40 || c.bpm > 260) throw new Error(`The tempo from ${c.at} s must be between 40 and 260 BPM.`);
  checkBeatPins(input.beatPins);
  const dir = songDir(songsRoot, input.id);
  if (fs.existsSync(dir)) throw new Error(`${dir} already exists. Choose another id, or resume its build.`);
  const check = checkLyrics(input.lyrics, input.language, input.pronunciations);
  if (!check.ok) throw new Error(check.error ?? `The lyrics have ${check.issues.length} problem(s), e.g. ${check.issues[0]!.message}`);
  const mixName = safeName(input.mix.name, "mix");
  const vocalName = safeName(input.vocal.name, "vocal stem");

  fs.mkdirSync(path.join(dir, "user_input", "stems"), { recursive: true });
  await Bun.write(path.join(dir, "user_input", mixName), input.mix);
  await Bun.write(path.join(dir, "user_input", "stems", vocalName), input.vocal);
  fs.writeFileSync(path.join(dir, "user_input", "lyrics.txt"), input.lyrics.endsWith("\n") ? input.lyrics : `${input.lyrics}\n`, "utf8");
  const prompt = [
    `project_code: ${input.id}`,
    `song_name: ${yamlString(input.id)}`,
    "timing_mode: ai",
    `nearest_bpm: ${input.bpm}`,
    ...(input.grid === "fixed" ? ["grid: fixed"] : []),
    ...(input.firstDownbeat === null ? [] : [`first_downbeat_s: ${input.firstDownbeat}`]),
    "files:",
    `  song: ${yamlString(mixName)}`,
    "  lyrics: lyrics.txt",
    "  stems:",
    "    folder: stems",
    `    vocal: ${yamlString(vocalName)}`,
    "",
  ].join("\n");
  fs.writeFileSync(path.join(dir, "user_input", "prompt.yaml"), withBeatMap(prompt, input.bpm, input.tempoChanges, input.beatPins), "utf8");
  const parsed = parseLyricsText(input.lyrics, input.language, input.pronunciations);
  if (input.heard) {
    const vocalSha256 = fileHash(path.join(dir, "user_input", "stems", vocalName));
    fs.mkdirSync(path.join(dir, "generated"), { recursive: true });
    fs.writeFileSync(path.join(dir, "generated", "heard.json"), `${JSON.stringify({ vocalSha256, ...input.heard })}\n`, "utf8");
    addHeardStarts(parsed.definition, input.lyrics, input.pronunciations, input.heard);
  }
  writeJson(path.join(dir, "user_input", "lyrics.sync.json"), { language: parsed.definition.language, lines: syncLines(parsed) });
  writeJson(path.join(dir, "project.json"), {
    v: 1,
    id: input.id,
    engine: "0.1",
    fps: 60,
    output: { size: [1920, 1080], fit: "contain" },
    assets: { song: { kind: "audio", src: `user_input/${mixName}` } },
    markers: {},
    tracks: [],
  });
  startBuild(songsRoot, input.id);
}

/** (Re)starts the build of an existing wizard project; finished stages are skipped. */
export function resumeSong(roots: SongsRoots, id: string): void {
  if (job?.state === "running") throw new Error(`A build is already running (${job.project}). Wait for it to finish.`);
  const dir = findSongDir(roots, id);
  if (!dir || !fs.existsSync(path.join(dir, "user_input", "prompt.yaml"))) {
    throw new Error(`Song ${id} has no user_input/prompt.yaml; it was not made by the wizard.`);
  }
  startBuild(roots, id);
}

function writeJson(file: string, value: unknown): void {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, `${JSON.stringify(value, null, 2)}\n`, "utf8");
}

function startBuild(roots: SongsRoots, id: string): void {
  const current: WizardJob = { project: id, state: "running", log: [] };
  job = current;
  const say = (m: string) => current.log.push(m);
  build(roots, id, say).then(
    () => {
      current.state = "done";
      say("Done. Open the song to start calibrating.");
    },
    (e: unknown) => {
      current.state = "error";
      current.error = e instanceof Error ? e.message : String(e);
    }
  );
}

async function build(roots: SongsRoots, id: string, say: (m: string) => void): Promise<void> {
  const dir = songDir(roots, id);
  const beatsFile = path.join(dir, "generated", "timing.ai.json");

  if (fs.existsSync(beatsFile)) say("Beats: generated/timing.ai.json exists, kept.");
  else {
    const prompt = readPromptManifest(roots, id);
    if (prompt.nearestBpm === null) throw new Error("prompt.yaml has no nearest_bpm.");
    if (prompt.grid === "fixed") say(`Exact grid on ${path.basename(prompt.songPath)}: ${prompt.nearestBpm} BPM, bar 1 at ${prompt.firstDownbeat ?? 0} s (no beat tracking)…`);
    else {
      const changes = prompt.tempoChanges.map((c) => `${c.bpm} BPM from ${c.at} s`);
      say(`Tracking beats on ${path.basename(prompt.songPath)} (tempo prior ${[`${prompt.nearestBpm} BPM`, ...changes].join(", then ")})…`);
    }
    const doc = await songBeatsDocument(dir, prompt);
    writeJson(beatsFile, doc);
    say(`  ${doc.beats.length} beats, ${doc.downbeats.length} bars, ${doc.bpm} BPM.`);
  }

  const featuresFile = songFolderPaths(dir).featuresFile;
  if (fs.existsSync(featuresFile)) say("Audio features: generated/features.json exists, kept.");
  else {
    const prompt = readSongPrompt(dir);
    say(`Computing audio features (envelopes at 100 fps) from ${path.basename(prompt.mixPath)} and the stems…`);
    // Compact JSON: each envelope has 100 values per second of audio.
    const { vocal, drums, bass, other } = prompt.stems;
    fs.writeFileSync(featuresFile, JSON.stringify(await computeFeatures(prompt.mixPath, { vocal, drums, bass, other })), "utf8");
    say("  Wrote generated/features.json.");
  }

  const inputs = songInputs(roots, id);
  let session: Session;
  if (fs.existsSync(path.join(inputs.workspaceDir, "lyricsync.json"))) session = Session.open(inputs.workspaceDir);
  else {
    const created = Session.init({
      dir: inputs.workspaceDir,
      vocalPath: inputs.vocalPath,
      lyricsPath: inputs.lyricsFile,
      language: inputs.language,
      beats: { kind: "file", path: inputs.beatsFile },
    });
    session = created.session;
    say(`Workspace created (vocal ${path.basename(inputs.vocalPath)}).`);
  }

  say("Preparing audio evidence (pitch, alignment, boundary model). This takes a few minutes…");
  const t0 = Date.now();
  const prepared = await session.prepare({ onProgress: (m) => say(`  ${m}`), device: inferenceDevice() });
  say(prepared.skipped ? "Evidence is up to date." : `Evidence ready in ${((Date.now() - t0) / 1000).toFixed(0)} s.`);

  const calibrated = path.join(dir, "user_input", "lyrics.calibrated.json");
  if (fs.existsSync(calibrated)) {
    say("user_input/lyrics.calibrated.json exists, kept.");
    return;
  }
  say("Solving (nothing pinned yet)…");
  const result = await session.solve({ anchors: emptyAnchors(), device: inferenceDevice() });
  fs.mkdirSync(path.join(dir, "generated"), { recursive: true });
  fs.copyFileSync(session.paths.lyricsOut, path.join(dir, "generated", "lyrics.json"));
  const beats: unknown = JSON.parse(fs.readFileSync(inputs.beatsFile, "utf8"));
  const songEnd = typeof beats === "object" && beats !== null && "duration" in beats && typeof beats.duration === "number" ? beats.duration : result.lyrics.lines.at(-1)!.end;
  const outline = lyricsSectionOutline(fs.readFileSync(path.join(dir, "user_input", "lyrics.txt"), "utf8"));
  const sylJoin = readLyricsFile(inputs.lyricsFile, inputs.language).sylJoin;
  writeJson(calibrated, calibrationFromSolve(session.definition, result.lyrics.lines, outline, songEnd, sylJoin));
  say(`Wrote user_input/lyrics.calibrated.json (${result.lyrics.lines.length} lines, mean expected error ${result.meanExpectedErrorMs.toFixed(0)} ms).`);
}

/**
 * The project calibration file for a free solve: solver times, no pins, sections from the lyrics' headers (sectionsFromOutline).
 * `sylJoin` (from the lyrics text) is display only: the syllables stay the solver's.
 */
export function calibrationFromSolve(def: LyricsDefinition, solved: ConsensusLine[], outline: SectionOutline[], songEnd: number, sylJoin: SylJoins) {
  if (solved.length !== def.lines.length) throw new Error(`The solver returned ${solved.length} lines for ${def.lines.length} lyric lines.`);
  const lines = def.lines.map((l, i) => {
    const s = solved[i]!;
    return {
      i,
      text: l.text,
      start: s.start,
      end: s.end,
      words: l.words.map((w, wi) => {
        const sw = s.words[wi];
        if (!sw?.syl || sw.syl.length !== w.syllables.length) throw new Error(`The solver returned no syllable times for "${w.w}" in line ${i}.`);
        const join = sylJoin[i]?.[wi];
        return { w: w.w, start: sw.start, end: sw.end, syl: sw.syl, sylText: w.syllables, ...(join ? { sylJoin: join } : {}) };
      }),
    };
  });
  return { format: "words", fps: 60, method: "lyricsync", sections: sectionsFromOutline(outline, lines, songEnd), lines };
}

/**
 * One section per `[Section]` header, tiling the song. A section with lines starts at its first line (the first section at 0).
 * Sections without lines (instrumental: intro, interlude, outro) lie in the gap between the lines around them: one with a rough time on its
 * header that is inside the gap starts there, the others share what is left between those times evenly.
 * `lines` are the song's lyric lines in order; lines before the first header belong to no section.
 */
export function sectionsFromOutline(outline: SectionOutline[], lines: Array<{ start: number; end: number }>, songEnd: number) {
  const entries: Array<{ name: string; first: number; count: number; at?: number }> = [];
  let next = lines.length - outline.reduce((n, o) => n + o.lines, 0);
  for (const o of outline) {
    entries.push({ name: o.name, first: next, count: o.lines, at: o.at });
    next += o.lines;
  }
  const starts = entries.map((e, k) => (e.count > 0 ? (k === 0 ? 0 : lines[e.first]!.start) : Number.NaN));
  for (let k = 0; k < entries.length; ) {
    if (entries[k]!.count > 0) {
      k++;
      continue;
    }
    let j = k;
    while (j < entries.length && entries[j]!.count === 0) j++;
    const prev = entries[k - 1];
    const gapStart = prev ? lines[prev.first + prev.count - 1]!.end : 0;
    const gapEnd = j < entries.length ? lines[entries[j]!.first]!.start : songEnd;
    starts[k] = gapStart;
    let from = k;
    for (let m = k; m <= j; m++) {
      // The song's first section starts at 0 whatever its header says.
      const at = m === j ? gapEnd : m === 0 ? undefined : entries[m]!.at;
      if (at === undefined || at < starts[from]! || (m < j && at >= gapEnd)) continue;
      for (let i = from + 1; i < m; i++) starts[i] = starts[from]! + ((at - starts[from]!) * (i - from)) / (m - from);
      if (m < j) starts[m] = at;
      from = m;
    }
    k = j;
  }
  const round = (t: number) => Number(t.toFixed(3));
  return entries.map((e, k) => ({
    id: `${e.name.toLowerCase().replace(/[^a-z0-9]+/g, "_")}_${k}`,
    name: e.name,
    start: round(starts[k]!),
    end: round(k + 1 < entries.length ? starts[k + 1]! : songEnd),
  }));
}
