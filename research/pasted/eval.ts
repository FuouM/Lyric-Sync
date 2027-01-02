// Measures matcher.ts on pasted lyrics made from the true ones. Saved files only.
// usage: bun eval.ts [en|ja|all] [<matcher constant>=<value>,...] ; GROUP=en-tune: only these songs, IDS=a,b: these; PLAIN=1: baseline.ts instead; APP=1: heard/ where there is one; SHOW=1: every mistake
import { plainMatch } from './baseline.ts';
import { matchPasted, MATCHER, type Matching, type PastedLine } from './matcher.ts';
import { likeness, makeCases } from './cases.ts';
import { HERE, loadSongs, type Song, type SongLine } from './lib.ts';
import * as fs from 'node:fs';

const [which = 'all', setting = ''] = process.argv.slice(2);
const options = Object.fromEntries(setting.split(',').filter(Boolean).map((kv) => [kv.split('=')[0]!, Number(kv.split('=')[1])]));
for (const k of Object.keys(options)) if (!(k in MATCHER)) throw new Error(`unknown constant ${k}`);
const SHOW = process.env.SHOW === '1';
const songs = (await loadSongs(which as 'en')).filter((s) => (!process.env.GROUP || s.group === process.env.GROUP) && (!process.env.IDS || process.env.IDS.split(',').includes(s.id)));

const cases = makeCases(songs);

/** Runs at a time where the reference text has under half as many phones as were heard: the reference itself lacks them. */
function referenceLacks(s: Song, m: Matching["missing"][number]): boolean {
  // Words without a time count when they lie between words that could be in the run.
  const from = s.truth.findLastIndex((t) => t.at !== null && t.at <= m.start - 0.7) + 1;
  const next = s.truth.findIndex((t) => t.at !== null && t.at >= m.end + 0.7);
  const n = s.truth.slice(from, next < 0 ? undefined : next).reduce((k, t) => k + t.phones, 0);
  return n < 0.5 * s.heard.slice(m.from, m.to).reduce((k, h) => k + h.sounds.length, 0);
}
/** Words (Japanese: morae) to change, add or remove to make `b` into `a`. */
function edits(a: readonly string[], b: readonly string[]): number {
  let prev = Int32Array.from({ length: b.length + 1 }, (_, j) => j);
  a.forEach((x, i) => { const cur = new Int32Array(b.length + 1); cur[0] = i + 1; b.forEach((y, j) => (cur[j + 1] = Math.min(prev[j]! + (x === y ? 0 : 1), prev[j + 1]! + 1, cur[j]! + 1))); prev = cur; });
  return prev[b.length]!;
}
const spell = (s: string) => s.toLowerCase().replace(/[^\p{L}\p{N}]/gu, '');
interface Tally { want: number; wrong: number; wrongHeard: number; lacks: number; cases: number; songs: Set<string>; good: number; bad: number; none: number; far: number; missing: number; found: number; named: number; placed: number; falseRuns: number; falseCases: number; added: number; flagged: number; sung: number; falseLines: number }
const tallies = new Map<string, Tally>();
const KINDS = ['complete', 'repeated left out', 'unique left out', 'verse added', 'line added', 'repeat added'];
const words = (ls: readonly SongLine[]) => ls.flatMap((l) => l.units);
const t0 = performance.now();
const saved: Record<string, unknown>[] = [];
for (const c of cases) {
  const r: Matching = process.env.PLAIN === '1' ? plainMatch(c.song, c.lines) : matchPasted(c.song.heard, c.lines.map((l): PastedLine => l.units), options, c.song.singing);
  const key = `${c.song.group}|${c.kind}`;
  const t = tallies.get(key) ?? { want: 0, wrong: 0, wrongHeard: 0, lacks: 0, cases: 0, songs: new Set(), good: 0, bad: 0, none: 0, far: 0, missing: 0, found: 0, named: 0, placed: 0, falseRuns: 0, falseCases: 0, added: 0, flagged: 0, sung: 0, falseLines: 0 };
  tallies.set(key, t);
  t.cases++;
  t.songs.add(c.song.id);
  r.lines.forEach((m, l) => {
    const truth = c.lines[l]!.start;
    if (truth === null || c.added.has(l)) return;
    // Of two copies of a passage one after the other neither is the added one.
    if (m.window === null) t.none++;
    else if (truth >= m.window[0] && truth <= m.window[1]) t.good++;
    else {
      t.bad++;
      if (truth < m.window[0] - 3 || truth > m.window[1] + 3) t.far++;
      if (SHOW) console.log(`WINDOW ${c.song.id} ${c.kind}@${c.at} line ${l}: true ${truth.toFixed(1)}, window ${m.window.map((x) => x.toFixed(1)).join('-')}, conf ${m.confidence.toFixed(2)}: ${c.lines[l]!.text.slice(0, 60)}`);
    }
  });
  const gone = c.removed.map((l) => l.start).filter((x): x is number => x !== null);
  if (c.removed.length > 0) {
    t.missing++;
    const next = c.song.lines.find((l) => l.start !== null && l.start > gone.at(-1)!)?.start ?? gone.at(-1)! + 15;
    // Found: a run that overlaps the time of the removed lines; of a repeated passage, any run that names lines with the same text (which copy is missing cannot be told).
    const hit = r.missing.find((m) => m.end > gone[0]! - 1 && m.start < next);
    const like = (m: Matching['missing'][number]) => m.repeats !== null && likeness(words(c.removed), words(c.lines.slice(m.repeats.from, m.repeats.to))) >= 0.7 && words(c.lines.slice(m.repeats.from, m.repeats.to)).length <= 1.5 * words(c.removed).length;
    const named = r.missing.find(like);
    if (hit || named) t.found++;
    else if (SHOW) console.log(`MISSED ${c.song.id} ${c.kind}@${c.at} ${gone[0]?.toFixed(0)}-${next.toFixed(0)} s: ${c.removed.map((l) => l.text).join(' / ').slice(0, 90)}; heard ${c.song.heard.filter((h) => h.start > gone[0]! && h.start < next).length}`);
    const run = hit ?? named;
    if (run) {
      const ja = c.song.group === 'ja';
      const text = (ls: readonly SongLine[]) => ls.flatMap((l) => (ja ? l.units.map((u) => u.join(' ')) : l.words.map(spell)));
      const pasted = text(c.lines), heard = ja ? c.song.heard.map((h) => h.sounds.join(' ')) : c.song.heardText.map(spell), want = text(c.removed);
      t.want += want.length;
      t.wrong += edits(want, run.text.flatMap((x) => (x.source === 'pasted' ? pasted : heard).slice(x.from, x.to)));
      t.wrongHeard += edits(want, heard.slice(run.from, run.to));
    }
    if (named) t.named++;
    else if (SHOW && c.kind === 'repeated left out' && hit) console.log(`UNNAMED ${c.song.id} @${c.at}+${c.removed.length} (${words(c.removed).length} words): run ${hit.to - hit.from} words, repeats ${JSON.stringify(hit.repeats)} ${hit.repeats ? `likeness ${likeness(words(c.removed), words(c.lines.slice(hit.repeats.from, hit.repeats.to))).toFixed(2)}, ${words(c.lines.slice(hit.repeats.from, hit.repeats.to)).length} words` : ''}\n   removed: ${c.removed.map((l) => l.text).join(' / ').slice(0, 200)}\n   heard:   ${c.song.heardText.slice(hit.from, hit.to).join(' ').slice(0, 200)}`);
    if (hit && Math.abs(hit.beforeLine - c.at) <= 1) t.placed++;
    const rest = r.missing.filter((m) => m !== hit && m !== named);
    t.falseRuns += rest.length;
    t.lacks += rest.filter((m) => referenceLacks(c.song, m)).length;
  } else {
    t.falseRuns += r.missing.length;
    t.lacks += r.missing.filter((m) => referenceLacks(c.song, m)).length;
    if (r.missing.length > 0) t.falseCases++;
    if (SHOW) for (const m of r.missing) console.log(`FALSE RUN ${referenceLacks(c.song, m) ? '[reference lacks it] ' : ''}${c.song.id} ${c.kind} ${m.start.toFixed(0)}-${m.end.toFixed(0)} s before line ${m.beforeLine}: ${c.song.heardText.slice(m.from, m.to).join(' ').slice(0, 90)}`);
  }
  const flagged = new Set(r.unsung.flatMap((u) => Array.from({ length: u.to - u.from }, (_, i) => u.from + i)));
  t.added += c.added.size;
  // A repeated passage added next to its copy: either copy flagged is right.
  const n = c.added.size;
  for (let l = 0; l < c.lines.length; l++) {
    if (c.added.has(l)) { if (flagged.has(l) || (c.kind === 'repeat added' && flagged.has(l - n))) t.flagged++; }
    else if (!(c.kind === 'repeat added' && c.added.has(l + n))) {
      t.sung++;
      if (flagged.has(l)) { t.falseLines++; if (SHOW) console.log(`FALSE UNSUNG ${c.song.id} ${c.kind} line ${l} heard ${r.lines[l]!.heard.toFixed(2)}: ${c.lines[l]!.text.slice(0, 70)}`); }
    }
  }
  saved.push({ song: c.song.id, kind: c.kind, at: c.at, removed: c.removed.length, windows: r.lines.map((m) => m.window), missing: r.missing, unsung: r.unsung });
}
const pct = (a: number, b: number) => (b === 0 ? '-' : `${((100 * a) / b).toFixed(1)}%`);
console.log(`${cases.length} cases in ${((performance.now() - t0) / 1000).toFixed(1)} s ${setting}`);
console.log('| songs | case | cases (songs) | right windows | wrong (over 3 s outside) | none | missing found, at the right line | word errors of the text offered / of the draft | other runs (cases), of which the reference lacks | unsung found | sung lines flagged |\n|---|---|---|---|---|---|---|---|---|---|---|');
for (const g of ['en-tune', 'en-held', 'ja']) for (const k of KINDS) {
  const t = tallies.get(`${g}|${k}`);
  if (!t) continue;
  const all = t.good + t.bad + t.none;
  console.log(`| ${g} | ${k} | ${t.cases} (${t.songs.size}) | ${t.good} (${pct(t.good, all)}) | ${t.bad} (${t.far}) | ${t.none} | ${t.missing ? `${t.found}/${t.missing}, ${t.placed}` : '-'} | ${t.want ? `${pct(t.wrong, t.want)} / ${pct(t.wrongHeard, t.want)}` : '-'} | ${t.falseRuns}${t.missing ? '' : ` (${t.falseCases})`}, ${t.lacks} | ${t.added ? `${t.flagged}/${t.added}` : '-'} | ${t.falseLines}/${t.sung} |`);
}
if (!setting && !process.env.IDS && process.env.PLAIN !== '1') fs.writeFileSync(`${HERE}/results.${which}${process.env.GROUP ? `.${process.env.GROUP}` : ''}.json`, JSON.stringify(saved));
