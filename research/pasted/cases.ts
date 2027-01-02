// The pasted lyrics of the study, made from the true ones: a passage left out, lines of another song added, a passage pasted twice.
import type { Song, SongLine } from './lib.ts';

export const phonesOf = (ls: readonly SongLine[]) => ls.reduce((n, l) => n + l.units.reduce((k, u) => k + u.length, 0), 0);
/** Share of `a`'s units that also come, in order, in the best stretch of `b` of about the same length. */
export function likeness(a: readonly string[][], b: readonly string[][]): number {
  const key = (u: string[]) => u.join(' ');
  const x = a.map(key), y = b.map(key);
  let best = 0;
  for (let from = 0; from < y.length; from += 2) {
    const z = y.slice(from, from + Math.round(x.length * 1.2));
    if (z.length < 0.5 * x.length) break;
    let prev = new Int32Array(z.length + 1);
    for (const u of x) { const cur = new Int32Array(z.length + 1); for (let j = 0; j < z.length; j++) cur[j + 1] = u === z[j] ? prev[j]! + 1 : Math.max(prev[j + 1]!, cur[j]!); prev = cur; }
    best = Math.max(best, prev[z.length]! / x.length);
  }
  return best;
}
/** Up to three passages (whole lines, at least 64 phones = about 20 English words, at most 40% of the song) of a kind, spread over the song. */
function passages(s: Song, kind: 'repeated' | 'unique'): Array<[number, number]> {
  const all: Array<[number, number]> = [];
  for (let from = 0; from < s.lines.length; from++) {
    let to = from + 1;
    while (to < s.lines.length && phonesOf(s.lines.slice(from, to)) < 64) to++;
    const cut = s.lines.slice(from, to);
    if (phonesOf(cut) < 64 || phonesOf(cut) > 0.4 * phonesOf(s.lines)) continue;
    const u = cut.flatMap((l) => l.units);
    const same = Math.max(likeness(u, s.lines.slice(0, from).flatMap((l) => l.units)), likeness(u, s.lines.slice(to).flatMap((l) => l.units)));
    if (kind === 'repeated' ? same >= 0.8 : same <= 0.45) all.push([from, to]);
  }
  const out: Array<[number, number]> = [];
  for (const q of [0.15, 0.5, 0.85]) {
    const c = all.filter(([a, b]) => out.every(([x, y]) => b <= x || a >= y)).sort((a, b) => Math.abs(a[0] / s.lines.length - q) - Math.abs(b[0] / s.lines.length - q))[0];
    if (c) out.push(c);
  }
  return out;
}

export interface Case { kind: string; song: Song; lines: SongLine[]; added: Set<number>; removed: SongLine[]; /** Index in `lines` before which the removed lines belong. */ at: number }
export function makeCases(songs: readonly Song[]): Case[] {
const cases: Case[] = [];
songs.forEach((s, k) => {
  cases.push({ kind: 'complete', song: s, lines: s.lines, added: new Set(), removed: [], at: -1 });
  for (const kind of ['repeated', 'unique'] as const) for (const [a, b] of passages(s, kind)) {
    cases.push({ kind: `${kind} left out`, song: s, lines: [...s.lines.slice(0, a), ...s.lines.slice(b)], added: new Set(), removed: s.lines.slice(a, b), at: a });
    if (kind === 'repeated') cases.push({ kind: 'repeat added', song: s, lines: [...s.lines.slice(0, b), ...s.lines.slice(a, b), ...s.lines.slice(b)], added: new Set(Array.from({ length: b - a }, (_, i) => b + i)), removed: [], at: -1 });
  }
  // Lines of the next song of the same group: a verse, and a single line.
  const group = songs.filter((x) => x.group === s.group);
  const other = group[(group.indexOf(s) + 1) % group.length]!;
  const [verse] = passages(other, 'unique');
  const single = other.lines.find((l) => phonesOf([l]) >= 16 && phonesOf([l]) <= 40);
  for (const [kind, extra] of [['verse added', verse ? other.lines.slice(...verse) : []], ['line added', single ? [single] : []]] as const) for (const q of [1 / 3, 2 / 3]) {
    if (extra.length === 0) continue;
    const at = Math.round(q * s.lines.length);
    const foreign = extra.map((l) => ({ ...l, start: null }));
    cases.push({ kind, song: s, lines: [...s.lines.slice(0, at), ...foreign, ...s.lines.slice(at)], added: new Set(foreign.map((_, i) => at + i)), removed: [], at: -1 });
  }
});
return cases;
}
