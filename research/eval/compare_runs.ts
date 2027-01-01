// Two sets of models song by song, from tune_guided.ts runs with OUT=<json>: mean error before and after, songs better and worse, and the
// change per word with a 95% interval over songs. Lines marked "held" are the songs no constant was chosen on.
// usage: bun research/eval/compare_runs.ts <before.json> <after.json>
import * as fs from 'node:fs';

type Measure = 'free' | 'pinned' | 'anchored';
interface Song extends Partial<Record<Measure, number[]>> {
  set: string;
  id: string;
  tune: boolean;
}
const [before, after] = process.argv.slice(2, 4).map((f): Song[] => JSON.parse(fs.readFileSync(f, 'utf8')));
if (!before || !after) throw new Error('usage: compare_runs.ts <before.json> <after.json>');
const sum = (xs: number[]): number => xs.reduce((a, b) => a + b, 0);
console.log('| set | songs | before ms | after ms | change per word (95%) | songs better / worse |\n|---|---|---|---|---|---|');
for (const set of [...new Set(before.map((s) => s.set))]) {
  for (const measure of ['pinned', 'anchored', 'free'] as const) {
    for (const held of [false, true]) {
      const pairs = before.flatMap((a) => {
        const b = after.find((s) => s.set === a.set && s.id === a.id);
        if (!b) throw new Error(`${a.id} is missing from the second run`);
        const [x, y] = [a[measure], b[measure]];
        return a.set === set && !(held && a.tune) && x && y && x.length > 0 ? [{ id: a.id, x, y }] : [];
      });
      if (pairs.length === 0) continue;
      const rows = pairs.map(({ x, y }) => ({ d: sum(y) - sum(x), n: x.length }));
      let seed = 1;
      const rand = (): number => (seed = (seed * 48271) % 2147483647) / 2147483647;
      const ratio = (r: typeof rows): number => sum(r.map((v) => v.d)) / sum(r.map((v) => v.n));
      const boot = Array.from({ length: 4000 }, () => ratio(rows.map(() => rows[Math.floor(rand() * rows.length)]!))).toSorted((a, b) => a - b);
      const words = sum(rows.map((r) => r.n));
      console.log(`| ${set} ${measure}${held ? ', held' : ''} | ${rows.length} | ${(sum(pairs.map((p) => sum(p.x))) / words).toFixed(1)} | ${(sum(pairs.map((p) => sum(p.y))) / words).toFixed(1)} | ` +
        `${ratio(rows).toFixed(1)} (${boot[100]!.toFixed(1)} to ${boot[3899]!.toFixed(1)}) | ${rows.filter((r) => r.d / r.n < -0.3).length} / ${rows.filter((r) => r.d / r.n > 0.3).length} |`);
    }
  }
}
