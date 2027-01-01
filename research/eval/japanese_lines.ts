// Where the Japanese draft should break its lines: the F1 of its line breaks against the real ones (within one mora, after aligning the morae of
// both texts) for a grid of pause rules, chosen on every other song and checked on the rest. Reads draft_app_ja.ts's output.
// usage: bun research/eval/japanese_lines.ts <json>
import { isRecord } from '../../packages/lyricsync/src/guards.ts';
import { japaneseLyricsToRomaji } from '../../packages/lyricsync/src/lyrics/index.ts';

interface Piece { w: string; start: number; opensPhrase: boolean }
const isPiece = (p: unknown): p is Piece => isRecord(p) && typeof p.w === 'string' && typeof p.start === 'number' && typeof p.opensPhrase === 'boolean';
const morae = (t: string): string[] => t.toLowerCase().replace(/\{[^}]*\}|\bcl\b/g, '').replace(/[^a-z]/g, '').match(/(?:[kgsztdnhbpmyrwfjcv]*(?:sh|ch|ts)?[yh]?[aiueo])|n/g) ?? [];

/** The morae of a text and the indices where a new line starts. */
function lined(lines: string[]): { m: string[]; breaks: number[] } {
  const m: string[] = [], breaks: number[] = [];
  for (const l of lines) {
    const k = morae(l);
    if (k.length === 0) continue;
    if (m.length > 0) breaks.push(m.length);
    m.push(...k);
  }
  return { m, breaks };
}

/** For each mora of b (and its end), the position in a it is aligned with. */
function positions(a: string[], b: string[]): Int32Array {
  const d = Array.from({ length: a.length + 1 }, (_, i) => Int32Array.from({ length: b.length + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : 0)));
  const cost = (i: number, j: number) => d[i - 1]![j - 1]! + (a[i - 1] === b[j - 1] ? 0 : 1);
  for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) d[i]![j] = Math.min(d[i - 1]![j]! + 1, d[i]![j - 1]! + 1, cost(i, j));
  const at = new Int32Array(b.length + 1).fill(a.length);
  for (let i = a.length, j = b.length; j > 0; ) {
    if (i > 0 && d[i]![j] === cost(i, j)) at[--j] = --i;
    else if (i > 0 && d[i]![j] === d[i - 1]![j]! + 1) i--;
    else at[--j] = i;
  }
  return at;
}

const data: unknown = await Bun.file(process.argv[2]!).json();
if (!isRecord(data)) throw new Error('The input must be an object of songs.');
const songs = Object.entries(data).map(([id, s]) => {
  if (!isRecord(s) || typeof s.truth !== 'string' || !Array.isArray(s.words) || !s.words.every(isPiece)) throw new Error(`${id}: needs truth and words.`);
  return { id, words: s.words, truth: lined(s.truth.split(' / ')) };
});
type Rule = [pause: number, ratio: number, weight: number];
async function score(rule: Rule, set: typeof songs): Promise<{ f1: number; lines: number }> {
  let hit = 0, made = 0, real = 0;
  for (const { words, truth } of set) {
    const gaps = words.slice(1).map((w, i) => w.start - words[i]!.start).sort((a, b) => a - b);
    const pause = Math.max(rule[0], rule[1] * (gaps[gaps.length >> 1] ?? 0));
    const text = words.map((w, i) => (i > 0 && (w.start - words[i - 1]!.start) * (w.opensPhrase ? rule[2] : 1) > pause ? '\n' : '') + w.w).join('');
    const draft = lined((await japaneseLyricsToRomaji(text)).text.split('\n'));
    const at = positions(truth.m, draft.m);
    const left = [...truth.breaks];
    for (const b of draft.breaks) {
      const k = left.findIndex((t) => Math.abs(t - at[b]!) <= 1);
      if (k >= 0) { hit++; left.splice(k, 1); }
    }
    made += draft.breaks.length;
    real += truth.breaks.length;
  }
  return { f1: (200 * hit) / (made + real), lines: made / real };
}
const show = async (name: string, r: Rule) => {
  const [a, b] = [await score(r, songs.filter((_, i) => i % 2 === 0)), await score(r, songs.filter((_, i) => i % 2 === 1))];
  console.log(`${name} [${r}]: chosen on F1 ${a.f1.toFixed(0)} (${a.lines.toFixed(2)}x the lines), other songs F1 ${b.f1.toFixed(0)} (${b.lines.toFixed(2)}x)`);
};
const grid: Array<{ r: Rule; f1: number }> = [];
for (const p of [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.1]) for (const q of [0, 1.5, 2, 2.5]) for (const w of [1, 1.3, 2, 4]) grid.push({ r: [p, q, w], f1: (await score([p, q, w], songs.filter((_, i) => i % 2 === 0))).f1 });
grid.sort((a, b) => b.f1 - a.f1);
await show('English rule', [0.9, 2.5, 1.3]);
for (const { r } of grid.slice(0, 6)) await show('best', r);
