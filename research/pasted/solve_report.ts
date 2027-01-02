// Sums up solve.<shard>.json. usage: bun solve_report.ts [songs]
import * as fs from 'node:fs';
import { HERE } from './lib.ts';
type Solve = { base: number[]; final: number[] };
type Row = { song: string; group: string; kind: string; at: number; truth: Array<number | null>; windows: Array<[number, number] | null> } & Record<'none' | 'windows' | 'marks' | 'oracle' | 'saved', Solve | undefined>;
const rows: Row[] = fs.readdirSync(HERE).filter((f) => /^solve\.\d+\.json$/.test(f)).flatMap((f) => JSON.parse(fs.readFileSync(`${HERE}/${f}`, 'utf8')));
const names = { none: 'no windows', windows: 'windows of matcher.ts', marks: 'one line in 4, as header times', oracle: 'windows from the true times' } as const;
console.log(`${new Set(rows.map((r) => r.song)).size} songs, ${rows.length} cases\n| songs | case | lines | ${Object.values(names).join(' | ')} | songs better / worse (windows) |\n|---|---|---|---|---|---|---|---|---|\n(line starts over 2 s off / over 5 s off, mean error in s with each capped at 30 s)`);
for (const g of ['en-tune', 'en-held']) for (const k of ['complete', 'repeated left out', 'unique left out']) {
  const rs = rows.filter((r) => r.group === g && r.kind === k);
  const errors = (r: Row, v: keyof typeof names) => r.truth.flatMap((t, i) => (t === null ? [] : [Math.abs(r[v]!.final[i]! - t)]));
  const cell = (v: keyof typeof names) => { if (!rs[0]?.[v]) return '-'; const e = rs.flatMap((r) => errors(r, v)); return `${e.filter((x) => x > 2).length} / ${e.filter((x) => x > 5).length}, ${(e.reduce((a, b) => a + Math.min(30, b), 0) / e.length).toFixed(2)}`; };
  const bySong = Map.groupBy(rs, (r) => r.song);
  let better = 0, worse = 0;
  for (const s of bySong.values()) { const n = (v: 'none' | 'windows') => s.flatMap((r) => errors(r, v)).filter((x) => x > 2).length; if (n('windows') < n('none')) better++; if (n('windows') > n('none')) worse++; }
  console.log(`| ${g} | ${k} | ${rs.flatMap((r) => errors(r, 'none')).length} | ${(Object.keys(names) as Array<keyof typeof names>).map(cell).join(' | ')} | ${better} / ${worse} |`);
}
// How close the alignment decoded again is to the saved one, and per song what is left.
const d = rows.filter((r) => r.saved).flatMap((r) => r.none!.base.map((x, i) => Math.abs(x - r.saved!.base[i]!))).sort((a, b) => a - b);
console.log(`\ncomplete lyrics, base forced alignment of this run against the one saved by prepare, line starts: median ${d[d.length >> 1]!.toFixed(3)} s apart, ${d.filter((x) => x > 0.5).length} of ${d.length} over 0.5 s`);
if (process.argv[2]) for (const [s, rs] of Map.groupBy(rows.filter((r) => r.kind.includes('left out')), (r) => r.song)) {
  const n = (v: 'none' | 'windows') => rs.reduce((k, r) => k + r.truth.filter((t, i) => t !== null && Math.abs(r[v]!.final[i]! - t) > 2).length, 0);
  console.log(`${s}: ${n('none')} -> ${n('windows')}`);
}
// Change in lines over 2 s off per 100 lines, songs resampled, and over 5 s; left-out cases of both kinds.
for (const g of ['en-tune', 'en-held']) for (const v of ['windows', 'marks', 'oracle'] as const) {
  const songs = [...Map.groupBy(rows.filter((r) => r.group === g && r.kind.includes('left out')), (r) => r.song).values()].map((rs) => {
    const n = (x: 'none' | 'windows' | 'marks' | 'oracle') => rs.reduce((k, r) => k + r.truth.filter((t, i) => t !== null && Math.abs(r[x]!.final[i]! - t) > 2).length, 0);
    return { d: n(v) - n('none'), n: rs.reduce((k, r) => k + r.truth.filter((t) => t !== null).length, 0) };
  });
  const ratio = (r: typeof songs) => (100 * r.reduce((a, x) => a + x.d, 0)) / r.reduce((a, x) => a + x.n, 0);
  let seed = 1;
  const rand = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
  const boot = Array.from({ length: 4000 }, () => ratio(songs.map(() => songs[Math.floor(rand() * songs.length)]!))).sort((a, b) => a - b);
  console.log(`${g} ${names[v]}: ${ratio(songs).toFixed(1)} lines per 100 (95%: ${boot[100]!.toFixed(1)} to ${boot[3899]!.toFixed(1)}), ${songs.filter((s) => s.d < 0).length} songs better, ${songs.filter((s) => s.d > 0).length} worse of ${songs.length}`);
}
// The remaining lines with the missing passage written back (the complete lyrics' solve): what accepting the suggestion could give.
for (const g of ['en-tune', 'en-held']) for (const k of ['repeated left out', 'unique left out']) {
  let over2 = 0, over5 = 0, n = 0;
  for (const r of rows.filter((x) => x.group === g && x.kind === k)) {
    const whole = rows.find((x) => x.song === r.song && x.kind === 'complete')!;
    const cut = whole.truth.length - r.truth.length;
    r.truth.forEach((t, i) => { if (t === null) return; const e = Math.abs(whole.none!.final[i < r.at ? i : i + cut]! - t); n++; if (e > 2) over2++; if (e > 5) over5++; });
  }
  console.log(`${g} ${k}, passage written back in the true words: ${over2} / ${over5} of ${n}`);
}
