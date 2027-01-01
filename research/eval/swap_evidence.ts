// Which part of the evidence makes the free solve better or worse: the evidence of two prepared copies of the same songs (reprepare.ts), with one
// part at a time taken from the second. Annotated songs and the tuning half of the MUSDB songs; mean error in ms of the word starts, each capped at 1 s.
// "no harmoNotes", "no harmoNotes+swiftNotes" as a setting: the current evidence with these notes left out; "all new, no ..." the same for the new.
// usage: bun research/eval/swap_evidence.ts <copy name> [<musdb songs>] [<solver constant, or soften>=<value>,... ...]
import * as fs from 'node:fs';
import * as path from 'node:path';
import { parseWav, toMono } from '../../packages/lyricsync/src/audio/audio.ts';
import { boundaryGuide, solveGuided } from '../../packages/lyricsync/src/engine/guided.ts';
import { dictionaryG2P } from '../../packages/lyricsync/src/lyrics/dictionary.ts';
import type { ConsensusLine, SongEvidence } from '../../packages/lyricsync/src/types.ts';
import { readTrainingManifest } from '../../packages/lyricsync/src/train/songs.ts';
import { emptyAnchors } from '../../packages/lyricsync/src/workspace/anchors.ts';
import { loadEvidence } from '../../packages/lyricsync/src/evidence/index.ts';
import { Session } from '../../packages/lyricsync/src/workspace/session.ts';

const [name, count = '99', ...settings] = process.argv.slice(2);
if (!name) throw new Error('usage: swap_evidence.ts <copy name> [<musdb songs>]');
const MUSDB = '.cache/musdb';
const PARTS: Record<string, ReadonlyArray<keyof SongEvidence>> = {
  'full-song alignment': ['fullBase', 'fullCombined'],
  'phones': ['posteriors'],
  'phone edges': ['edgeSets'],
  'breaths': ['breaths'],
  'boundary model': ['boundary'],
};
const all = Object.values(PARTS).flat();
const variants: Record<string, ReadonlyArray<keyof SongEvidence>> = { current: [], ...PARTS, 'all new': all };
for (const [k, v] of Object.entries(PARTS)) variants[`all new but ${k}`] = all.filter((p) => !v.includes(p));
// With settings (nucleusWeight=4,phoneFloor=0.15 ...) only these run: the current evidence, and all the new evidence under each setting.
const constants: Record<string, Record<string, number>> = {};
const dropped: Record<string, string[]> = {};
if (settings.length > 0) {
  for (const k of Object.keys(variants)) if (k !== 'current' && k !== 'all new') delete variants[k];
  for (const s of settings) {
    const no = /^(all new, )?no (.+)$/.exec(s);
    if (no) {
      variants[s] = no[1] ? all : [];
      dropped[s] = no[2]!.split('+');
      continue;
    }
    if (PARTS[s] || s.startsWith('all new but ')) {
      variants[s] = PARTS[s] ?? all.filter((p) => !PARTS[s.slice('all new but '.length)]!.includes(p));
      continue;
    }
    variants[s] = all;
    constants[s] = Object.fromEntries(s.split(',').map((kv) => [kv.split('=')[0]!, Number(kv.split('=')[1])]));
  }
}

// HELD=1: only the other half of the MUSDB songs, which no constant was chosen on.
const HELD = process.env.HELD === '1';
// Read directly, not with loadTrainingSongs: that refuses evidence of other models than the installed ones, which is what is compared here.
const annotated = HELD ? [] : readTrainingManifest('.cache/anno/three.json').map((s) => {
  const { lines }: { lines: ConsensusLine[] } = JSON.parse(fs.readFileSync(s.calibrated, 'utf8'));
  let k = 0;
  return { id: s.id, truth: Session.open(s.workspace).definition.lines.map((l) => (s.skipLines.includes(l.index) ? null : lines[k++]!)) };
});
const offsets: Record<string, number> = JSON.parse(fs.readFileSync(path.join(MUSDB, 'phone_offsets.json'), 'utf8'));
const g2p = dictionaryG2P('en');
interface Job { id: string; before: string; after: string; truth(session: Session): Array<[number, number, number]>; beats: boolean }
const jobs: Job[] = (HELD ? [] : ['breaked', 'breaked_retro']).map((id) => ({
  id,
  before: `.cache/anno/${id}`,
  after: `.cache/anno/${id}.${name}`,
  beats: true,
  truth: () => {
    const lines = annotated.find((s) => s.id === id)!.truth;
    const calibratedOnly = lines.some((l) => l?.words.some((w) => w.sylCalibrated?.some((c) => !c)));
    return lines.flatMap((l, i) => (l?.words ?? []).flatMap((w, j): Array<[number, number, number]> => (w.syl && (!calibratedOnly || w.sylCalibrated?.[0]) ? [[i, j, w.syl[0]![0]]] : [])));
  },
}));
const ids: string[] = JSON.parse(fs.readFileSync(path.join(MUSDB, 'songs.json'), 'utf8'));
for (const id of ids.filter((_, i) => i % 2 === (HELD ? 1 : 0)).slice(0, Number(count))) {
  jobs.push({
    id,
    before: path.join(MUSDB, 'songs', id, 'ws'),
    after: path.join(MUSDB, 'songs', id, `ws.${name}`),
    beats: false,
    truth: (session) => {
      const truth: Array<[number, number, number]> = JSON.parse(fs.readFileSync(path.join(MUSDB, 'songs', id, 'truth.json'), 'utf8'));
      return truth.map(([l, w, t]) => [l, w, t + (offsets[g2p.getPhones(session.definition.lines[l]!.words[w]!.w)?.[0] ?? ''] ?? offsets['*']!)]);
    },
  });
}
/** The phone posteriors to the power `soften` (1 = as they are, 0 = every phone alike), renormalised per frame. */
function softened(p: SongEvidence['posteriors'], soften: number): SongEvidence['posteriors'] {
  const power = Float64Array.from({ length: 256 }, (_, v) => Math.max(v, 0.25) ** soften);
  const data = new Uint8Array(p.data.length);
  for (let t = 0; t < p.frames; t++) {
    let sum = 0;
    for (let v = 0; v < p.vocabSize; v++) sum += power[p.data[t * p.vocabSize + v]!]!;
    for (let v = 0; v < p.vocabSize; v++) data[t * p.vocabSize + v] = Math.round((255 * power[p.data[t * p.vocabSize + v]!]!) / sum);
  }
  return { ...p, data };
}
/** GATE=<dB>: phone posteriors of frames that stay this far below the song's loudest 50 ms are set to silence, in both copies. */
const GATE = process.env.GATE === undefined ? undefined : Number(process.env.GATE);
function gated(p: SongEvidence['posteriors'], x: Float32Array, rate: number, db: number): SongEvidence['posteriors'] {
  const hop = x.length / p.frames;
  const level = Float64Array.from({ length: p.frames }, (_, t) => {
    const from = Math.max(0, Math.round((t + 0.5) * hop - 0.025 * rate)), to = Math.min(x.length, Math.round((t + 0.5) * hop + 0.025 * rate));
    let sum = 0;
    for (let i = from; i < to; i++) sum += x[i]! * x[i]!;
    return sum / Math.max(1, to - from);
  });
  const floor = level.reduce((a, b) => Math.max(a, b), 0) * 10 ** (db / 10);
  const data = p.data.slice();
  for (let t = 0; t < p.frames; t++) if (level[t]! < floor) data.fill(0, t * p.vocabSize, (t + 1) * p.vocabSize).fill(255, t * p.vocabSize + p.silenceId, t * p.vocabSize + p.silenceId + 1);
  return { ...p, data };
}
const mean = (xs: number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length;
const totals = new Map<string, { anno: number[]; musdb: number[]; signed: number[] }>();
const table: string[] = [];
const perSong = new Map<string, Array<{ sum: number; n: number }>>();
for (const job of jobs) {
  const session = Session.open(job.before);
  const vocal = path.resolve(job.before, session.manifest.vocal);
  const a = await loadEvidence(path.join(job.before, 'evidence'), vocal);
  const b = await loadEvidence(path.join(job.after, 'evidence'), vocal);
  if (GATE !== undefined) {
    const { samples, channels, sampleRate } = parseWav(await Bun.file(vocal).arrayBuffer());
    const mono = toMono(samples, channels);
    for (const e of [a, b]) e.posteriors = gated(e.posteriors, mono, sampleRate, GATE);
  }
  const truth = job.truth(session);
  const row: string[] = [];
  for (const [k, parts] of Object.entries(variants)) {
    const { soften, ...solver } = constants[k] ?? {};
    const evidence: SongEvidence = { ...a, ...Object.fromEntries(parts.map((p) => [p, b[p]])), ...Object.fromEntries((dropped[k] ?? []).map((p) => [p, []])) };
    if (soften !== undefined) evidence.posteriors = softened(evidence.posteriors, soften);
    const { lines } = solveGuided({ evidence, anchors: emptyAnchors(), sliced: {}, guide: boundaryGuide(evidence.boundary), design: { ...solver, ...(job.beats ? {} : { beatSnapSec: 0, beatVote: 0, eighthVote: 0, phaseWeight: 0 }) }, align: solver });
    const signed = truth.map(([l, w, t]) => 1000 * (lines[l]!.words[w]!.syl![0]![0] - t));
    const errors = signed.map((d) => Math.min(1000, Math.abs(d)));
    const t = totals.get(k) ?? { anno: [], musdb: [], signed: [] };
    t[job.beats ? 'anno' : 'musdb'].push(...errors);
    if (!job.beats) t.signed.push(...signed);
    totals.set(k, t);
    row.push(mean(errors).toFixed(0));
    if (!job.beats) perSong.set(k, [...(perSong.get(k) ?? []), { sum: errors.reduce((x, y) => x + y, 0), n: errors.length }]);
  }
  table.push(`| ${job.id.slice(0, 28)} | ${row.join(' | ')} |`);
}
console.log(`| song | ${Object.keys(variants).join(' | ')} |\n|${'---|'.repeat(Object.keys(variants).length + 1)}`);
for (const r of table) console.log(r);
console.log('\n| new parts | annotated ms | MUSDB tuning ms | MUSDB median shift ms | over 300 ms |\n|---|---|---|---|---|');
for (const [k, t] of totals) {
  const sorted = t.signed.toSorted((x, y) => x - y);
  console.log(`| ${k} | ${mean(t.anno).toFixed(1)} | ${mean(t.musdb).toFixed(1)} | ${(sorted[sorted.length >> 1] ?? 0).toFixed(1)} | ${((100 * t.musdb.filter((x) => x > 300).length) / t.musdb.length).toFixed(1)}% |`);
}
// Change per word against the current evidence, songs resampled.
console.log('\n| MUSDB songs | change ms (95%) | songs better / worse |\n|---|---|---|');
for (const [k, songs] of perSong) {
  if (k === 'current') continue;
  const d = songs.map((s, i) => ({ sum: s.sum - perSong.get('current')![i]!.sum, n: s.n }));
  const ratio = (r: typeof d): number => r.reduce((x, v) => x + v.sum, 0) / r.reduce((x, v) => x + v.n, 0);
  let seed = 1;
  const rand = (): number => (seed = (seed * 48271) % 2147483647) / 2147483647;
  const boot = Array.from({ length: 4000 }, () => ratio(d.map(() => d[Math.floor(rand() * d.length)]!))).sort((x, y) => x - y);
  console.log(`| ${k} | ${ratio(d).toFixed(1)} (${boot[100]!.toFixed(1)} to ${boot[3899]!.toFixed(1)}) | ${d.filter((v) => v.sum / v.n < -0.3).length} / ${d.filter((v) => v.sum / v.n > 0.3).length} |`);
}
