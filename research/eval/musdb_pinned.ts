// Pinned lines on the MUSDB18 test songs: every line whose first word and whose next line's first word are labelled gets both ends pinned, and
// the starts of its other words are scored (the first one is given away by the pin). Labels mark a word's first consonant: the median offset per
// first phone comes from a free solve of the tuning songs, as in musdb_bench.ts, and moves the pins to the vowel too. The labels have no line ends:
// a line ends at the next line's start, or END_SEC after its last word starts.
// usage: bun research/eval/musdb_pinned.ts <root> <label> <guide dir>... [--out <json>]     (prepare first: musdb_bench.ts prepare)
import * as fs from 'node:fs';
import * as path from 'node:path';
import { boundaryGuide, solveGuided } from '../../packages/lyricsync/src/engine/guided.ts';
import { dictionaryG2P } from '../../packages/lyricsync/src/lyrics/dictionary.ts';
import { emptyAnchors, setLineBounds } from '../../packages/lyricsync/src/workspace/anchors.ts';
import { Session } from '../../packages/lyricsync/src/workspace/session.ts';
import { loadGuideExport } from '../boundary/guide.ts';
import oovPhones from './musdb_oov.json' with { type: 'json' };

const END_SEC = 1.2;
const NO_BEATS = { beatSnapSec: 0, beatVote: 0, eighthVote: 0, phaseWeight: 0 };
const args = process.argv.slice(2);
const outAt = args.indexOf('--out');
const out = outAt < 0 ? undefined : args.splice(outAt, 2)[1];
const [rootArg, label, ...guides] = args;
if (!rootArg || !label || guides.length === 0) throw new Error('usage: musdb_pinned.ts <root> <label> <guide dir>... [--out <json>]');
const root = path.resolve(rootArg);
const ids: string[] = JSON.parse(fs.readFileSync(path.join(root, 'songs.json'), 'utf8'));
const g2p = dictionaryG2P('en');
const oov = new Map(Object.entries(oovPhones));
const median = (xs: number[]): number => xs.toSorted((a, b) => a - b)[xs.length >> 1]!;
const mean = (xs: number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length;

const open = async (id: string) => {
  const ws = path.join(root, 'songs', id, process.env.WS ? `ws.${process.env.WS}` : 'ws');
  const session = Session.open(ws);
  const truth: Array<[number, number, number]> = JSON.parse(fs.readFileSync(path.join(root, 'songs', id, 'truth.json'), 'utf8'));
  const phone = (l: number, w: number): string => {
    const text = session.definition.lines[l]!.words[w]!.w;
    return (oov.get(text)?.split(' ') ?? g2p.getPhones(text))?.[0] ?? '';
  };
  return { ws, session, truth, phone, evidence: await session.loadEvidence() };
};

const offsetFile = path.join(root, 'phone_offsets.json');
if (!fs.existsSync(offsetFile)) {
  const byPhone = new Map<string, number[]>();
  for (const id of ids.filter((_, i) => i % 2 === 0)) {
    const { truth, phone, evidence } = await open(id);
    const { lines } = solveGuided({ evidence, anchors: emptyAnchors(), sliced: {}, guide: boundaryGuide(evidence.boundary), design: NO_BEATS });
    for (const [l, w, t] of truth) byPhone.set(phone(l, w), [...(byPhone.get(phone(l, w)) ?? []), lines[l]!.words[w]!.syl![0]![0] - t]);
  }
  const all = median([...byPhone.values()].flat());
  fs.writeFileSync(offsetFile, JSON.stringify({ '*': all, ...Object.fromEntries([...byPhone].filter(([, d]) => d.length >= 20).map(([p, d]) => [p, median(d)])) }));
}
const offsets: Record<string, number> = JSON.parse(fs.readFileSync(offsetFile, 'utf8'));

const errors: Record<string, number[][]> = Object.fromEntries(guides.map((g) => [g, []]));
let pinned = 0;
for (const id of ids) {
  const { ws, session, truth, phone, evidence } = await open(id);
  const vowel = new Map(truth.map(([l, w, t]) => [`${l}:${w}`, t + (offsets[phone(l, w)] ?? offsets['*']!)]));
  const anchors = emptyAnchors();
  session.definition.lines.forEach((line, l) => {
    const start = vowel.get(`${l}:0`);
    const next = vowel.get(`${l + 1}:0`);
    const last = vowel.get(`${l}:${line.words.length - 1}`);
    if (start === undefined || next === undefined || last === undefined || line.words.length < 2) return;
    const end = Math.min(next, last + END_SEC);
    if (end - last < 0.1 || last <= start) return;
    setLineBounds(anchors, session.definition, l, start, end);
    pinned++;
  });
  const sliced = await session.alignAnchored(anchors, evidence, () => {});
  for (const g of guides) {
    const boundary = g === 'shipped' ? evidence.boundary : loadGuideExport(ws, g);
    const { lines } = solveGuided({ evidence: { ...evidence, boundary }, anchors, sliced, guide: boundaryGuide(boundary), design: NO_BEATS });
    errors[g]!.push(truth.filter(([l, w]) => w > 0 && anchors.lines[String(l)] !== undefined).map(([l, w]) => Math.min(1000, 1000 * Math.abs(lines[l]!.words[w]!.syl![0]![0] - vowel.get(`${l}:${w}`)!))));
  }
}
if (out) fs.writeFileSync(out, JSON.stringify({ ids, errors }));
for (const g of guides) {
  const all = errors[g]!.flat();
  const held = errors[g]!.filter((_, i) => i % 2 === 1).flat();
  console.log(`| ${label} | ${g} | ${pinned} lines | ${all.length} words | mean ${mean(all).toFixed(1)} ms | held-out songs ${mean(held).toFixed(1)} ms | within 50 ms ${((100 * all.filter((x) => x <= 50).length) / all.length).toFixed(1)}% | over 300 ms ${((100 * all.filter((x) => x > 300).length) / all.length).toFixed(2)}% |`);
}
