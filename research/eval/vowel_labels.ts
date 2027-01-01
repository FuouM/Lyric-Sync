// Vowel labels for boundary/probe_tinyasr.py, written to <musdb root>/vowels.json. usage: bun research/eval/vowel_labels.ts   (from a checkout with .cache/musdb prepared)
// Dictionary vowel of every labelled word's first syllable, over the middle of that syllable as solved, where the solved start is within 80 ms of the label.
import * as fs from 'node:fs'; import * as path from 'node:path';
import { boundaryGuide, solveGuided } from '../../packages/lyricsync/src/engine/guided.ts';
import { dictionaryG2P } from '../../packages/lyricsync/src/lyrics/dictionary.ts';
import { emptyAnchors } from '../../packages/lyricsync/src/workspace/anchors.ts';
import { Session } from '../../packages/lyricsync/src/workspace/session.ts';
import { loadGuideExport } from '../boundary/guide.ts';
const R = '.cache/musdb'; const ids: string[] = JSON.parse(fs.readFileSync(`${R}/songs.json`, 'utf8'));
const off: Record<string, number> = JSON.parse(fs.readFileSync(`${R}/phone_offsets.json`, 'utf8'));
const g2p = dictionaryG2P('en'); const out: Record<string, Array<[number, number, string]>> = {}; let n = 0;
for (const id of ids) {
  const ws = path.join(R, 'songs', id, 'ws'); const s = Session.open(ws); const e = await s.loadEvidence(); const b = loadGuideExport(ws, 'gx_app');
  const { lines } = solveGuided({ evidence: { ...e, boundary: b }, anchors: emptyAnchors(), sliced: {}, guide: boundaryGuide(b), design: { beatSnapSec: 0, beatVote: 0, eighthVote: 0, phaseWeight: 0 }, align: { phoneFloor: 0.05 } });
  out[id] = [];
  for (const [l, w, t] of JSON.parse(fs.readFileSync(path.join(R, 'songs', id, 'truth.json'), 'utf8')) as Array<[number, number, number]>) {
    const ph = g2p.getPhones(s.definition.lines[l]!.words[w]!.w); const v = ph?.find((p) => /^(en\/)?(aa|ae|ah|ao|aw|ay|eh|er|ey|ih|iy|ow|oy|uh|uw|ax)\d?$/i.test(p));
    const [a, z] = lines[l]!.words[w]!.syl![0]!;
    if (!v || Math.abs(a - t - (off[ph![0]!] ?? off['*']!)) > 0.08 || z - a < 0.1) continue;
    const d = z - a; out[id]!.push([a + 0.2 * d, a + Math.min(0.6 * d, 0.3), v.replace(/^en\//, '').toLowerCase()]); n++;
  }
}
fs.writeFileSync('.cache/musdb/vowels.json', JSON.stringify(out)); console.log(n, 'vowels', [...new Set(Object.values(out).flat().map((x) => x[2]))].join(' '));
