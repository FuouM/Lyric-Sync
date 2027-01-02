// Pinned lines under another encoder, on the 45 MUSDB songs and the songs of a training manifest: both ends of every line pinned, the starts of the
// syllables (MUSDB: words) inside the lines scored, mean error in ms, each capped at 1 s. Needs the evidence of quick_evidence.ts for the copy.
//   make <copy name>   cuts and aligns the pinned lines with the encoder now in packages/lyricsync/models, into <workspace>.<copy name>/sliced.json
//   score <name>...    solves; the name "shipped" takes the evidence of the workspace itself and the lines of `make shipped`
// DEVICE=cpu: leave the GPU alone.
// usage: bun research/eval/pinned_lines.ts make <copy name> <manifest.json>     bun research/eval/pinned_lines.ts score <manifest.json> <name>...
import * as fs from 'node:fs';
import * as path from 'node:path';
import { boundaryGuide, solveGuided } from '../../packages/lyricsync/src/engine/guided.ts';
import { alignAnchoredLines, loadEvidence } from '../../packages/lyricsync/src/evidence/index.ts';
import { dictionaryG2P } from '../../packages/lyricsync/src/lyrics/dictionary.ts';
import { readTrainingManifest } from '../../packages/lyricsync/src/train/songs.ts';
import type { ConsensusLine, SlicedAlignment } from '../../packages/lyricsync/src/types.ts';
import { emptyAnchors, importCalibrated, setLineBounds } from '../../packages/lyricsync/src/workspace/anchors.ts';
import { Session } from '../../packages/lyricsync/src/workspace/session.ts';
import oovPhones from './musdb_oov.json' with { type: 'json' };

interface Pin { start: number; end: number }
/** `truth`: [line, word, syllable, seconds] of every scored start. */
interface Song { id: string; group: string; ws: string; pins: Record<number, Pin>; truth: Array<[number, number, number, number]> }

const MUSDB = '.cache/musdb';
const NO_BEATS = { beatSnapSec: 0, beatVote: 0, eighthVote: 0, phaseWeight: 0 };
const [mode, ...rest] = process.argv.slice(2);
if ((mode !== 'make' && mode !== 'score') || rest.length < 2) throw new Error('usage: pinned_lines.ts make <copy name> <manifest.json> | score <manifest.json> <name>...');
const manifest = mode === 'make' ? rest[1]! : rest[0]!;
const names = mode === 'make' ? [rest[0]!] : rest.slice(1);
const device = process.env.DEVICE === 'cpu' ? 'cpu' : 'gpu';
const offsets: Record<string, number> = JSON.parse(fs.readFileSync(path.join(MUSDB, 'phone_offsets.json'), 'utf8'));
const ids: string[] = JSON.parse(fs.readFileSync(path.join(MUSDB, 'songs.json'), 'utf8'));
const oov = new Map(Object.entries(oovPhones));
const g2p = dictionaryG2P('en');

const songs: Song[] = [];
for (const [i, id] of ids.entries()) {
  const ws = path.join(MUSDB, 'songs', id, 'ws');
  const { lines } = Session.open(ws).definition;
  const pins: Record<number, Pin> = {};
  for (const f of fs.readdirSync(path.join(ws, 'sliced'))) {
    const { start, end }: Pin = JSON.parse(fs.readFileSync(path.join(ws, 'sliced', f), 'utf8'));
    pins[Number(path.basename(f, '.json'))] = { start, end };
  }
  const labels: Array<[number, number, number]> = JSON.parse(fs.readFileSync(path.join(MUSDB, 'songs', id, 'truth.json'), 'utf8'));
  const truth = labels.filter(([l, w]) => w > 0 && pins[l] !== undefined).map(([l, w, t]): [number, number, number, number] => {
    const text = lines[l]!.words[w]!.w;
    const phone = (oov.get(text)?.split(' ') ?? g2p.getPhones(text))?.[0] ?? '';
    return [l, w, 0, t + (offsets[phone] ?? offsets['*']!)];
  });
  songs.push({ id, group: i % 2 === 1 ? 'MUSDB held-out' : 'MUSDB tuning', ws, pins, truth });
}
for (const s of readTrainingManifest(manifest)) {
  const { definition } = Session.open(s.workspace);
  const calibrated: { lines: ConsensusLine[] } = JSON.parse(fs.readFileSync(s.calibrated, 'utf8'));
  const anchors = emptyAnchors();
  importCalibrated(anchors, definition, calibrated, { level: 'line', skipDefinitionLines: s.skipLines });
  const pins: Record<number, Pin> = {};
  const truth: Song['truth'] = [];
  let k = 0;
  for (const line of definition.lines) {
    if (s.skipLines.includes(line.index)) continue;
    const a = anchors.lines[String(line.index)]!;
    pins[line.index] = { start: a.start!, end: a.end! };
    calibrated.lines[k++]!.words.forEach((w, j) => w.syl!.forEach((x, n) => {
      if ((j > 0 || n > 0) && w.sylCalibrated?.[n] !== false) truth.push([line.index, j, n, x[0]]);
    }));
  }
  songs.push({ id: s.id, group: s.id, ws: s.workspace, pins, truth });
}

const errors = new Map<string, Map<string, number[]>>();
const t0 = performance.now();
for (const song of songs) {
  const session = Session.open(song.ws);
  for (const name of names) {
    const copy = `${song.ws}.${name}`;
    const evidence = await loadEvidence(path.join(name === 'shipped' ? song.ws : copy, 'evidence'), path.resolve(song.ws, session.manifest.vocal));
    const file = path.join(copy, 'sliced.json');
    if (mode === 'make') {
      const t = performance.now();
      fs.mkdirSync(copy, { recursive: true });
      fs.writeFileSync(file, JSON.stringify(await alignAnchoredLines(evidence, session.definition, song.pins, undefined, device)));
      console.log(`${song.id}: ${Object.keys(song.pins).length} lines in ${((performance.now() - t) / 1000).toFixed(1)} s`);
      continue;
    }
    const sliced: Record<number, SlicedAlignment> = JSON.parse(fs.readFileSync(file, 'utf8'));
    const anchors = emptyAnchors();
    for (const [l, p] of Object.entries(song.pins)) setLineBounds(anchors, session.definition, Number(l), p.start, p.end);
    const { lines } = solveGuided({ evidence, anchors, sliced, guide: boundaryGuide(evidence.boundary), design: NO_BEATS });
    const e = song.truth.map(([l, w, n, t]) => Math.min(1000, 1000 * Math.abs(lines[l]!.words[w]!.syl![n]![0] - t)));
    const byGroup = errors.get(song.group) ?? new Map<string, number[]>();
    byGroup.set(name, [...(byGroup.get(name) ?? []), ...e]);
    errors.set(song.group, byGroup);
  }
}
if (mode === 'make') console.log(`${songs.length} songs in ${((performance.now() - t0) / 1000).toFixed(0)} s`);
else {
  console.log(`| pinned lines | starts | ${names.join(' | ')} |\n|${'---|'.repeat(names.length + 2)}`);
  for (const [group, byName] of errors) {
    console.log(`| ${group} | ${byName.get(names[0]!)!.length} | ${names.map((n) => {
      const e = byName.get(n)!;
      return (e.reduce((a, b) => a + b, 0) / e.length).toFixed(1);
    }).join(' | ')} |`);
  }
}
