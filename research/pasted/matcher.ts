// Prototype: pasted lyrics against the words heard in the vocal ("Draft from vocal"). Pure, no dependencies.
//
// Both sides are sequences of units (English words, Japanese morae), each a list of phones. They are aligned in order by a probabilistic pair
// model whose moves are: a pasted unit was heard as this unit; a unit was misheard away or made up (short gaps); a whole passage is only heard
// (the lyrics lack it) or only pasted (it is not sung). Two readings come from it:
//   the sum over all alignments gives, for every pasted unit, how the probability is spread over the heard ones -> start windows, none when spread;
//   the single best alignment gives the runs of singing that the lyrics lack, and the lines that were not heard.

export interface HeardUnit { sounds: readonly string[]; start: number }
/** One pasted line: the phones of each of its units. */
export type PastedLine = ReadonlyArray<readonly string[]>;
export interface LineMatch {
  /** Seconds in which the line starts, or null when it was not heard or fits more than one place. */
  window: [number, number] | null;
  /** Best guess of the start (also without a window), or null when nothing of the line was heard. */
  start: number | null;
  /** 0 to 1: the share of the line's matched sound that agrees on this one place. */
  confidence: number;
  /** 0 to 1: the share of the line's sound that was heard, in the best alignment. */
  heard: number;
}
export interface MissingRun {
  /** Heard units [from, to) that the lyrics lack, and their time. */
  from: number; to: number; start: number; end: number;
  /** The run belongs before this pasted line (lines.length: at the end). */
  beforeLine: number;
  /** Pasted lines [from, to) that the run sings again, when it does, and the share of the run they explain. */
  repeats: { from: number; to: number; share: number } | null;
  /** What to write for the run: pasted units [from, to) where it sings pasted text again, heard units [from, to) for the rest. */
  text: Array<{ source: 'pasted' | 'heard'; from: number; to: number }>;
}
export interface UnsungRun {
  /** Pasted lines [from, to). */
  from: number; to: number;
  /** Seconds of singing where the lines would be, as a share of the seconds they would take. Small: there is no place for them. */
  room: number;
}
export interface Matching { lines: LineMatch[]; missing: MissingRun[]; unsung: UnsungRun[] }

export const MATCHER = {
  same: 2.2, alike: -0.2, other: -1.8, phoneGap: -1.6,
  /** A unit misheard away or made up. */
  skipUnit: -1.2, skipPhone: -0.45,
  /** A passage only heard or only pasted: opening it where a pasted line starts, inside a line, and per phone in it. */
  passage: -7, passageInLine: -11, passagePhone: -0.02,
  /** Every score times this before the alignments are summed: under 1 because errors of the draft are not independent. */
  trust: 0.6,
  /** A window needs this confidence, this many phones of support and this share of the line's phones. */
  minConfidence: 0.85, minPhones: 5, minShare: 0.3,
  /** Estimates of a line's start that agree within this are one place. */
  placeSec: 2.5,
  /** Window: this much either side of the estimate. When the first word was not heard it may have come long before the others: then back to
   *  the last word heard of the lines before, but at most windowBackSec. */
  windowSec: 3, windowBackSec: 8,
  /** Repeat guard: a line also gets no window when a missing run sings it again and nothing heard for certain lies between. 1 = on. */
  repeatGuard: 1,
  /** Missing singing: phones left over after those of pasted lines not heard at the same place. */
  missingPhones: 26,
  /** Unsung lines: under this share heard, phones left over, and room at most this. */
  /** No unsung lines at all when less than this share of the pasted text was heard: then the draft failed, not the lyrics. */
  minHeard: 0.3,
  unsungHeard: 0.25, unsungPhones: 8, unsungRoom: 0.5,
  /** A run repeats pasted lines when they explain this share of it. */
  repeatShare: 0.45,
  /** Part of a run that is written with pasted words: at least this many phones, this share of them matched. */
  piecePhones: 24, pieceShare: 0.75,
};
export type MatcherOptions = Partial<typeof MATCHER>;

const CLASSES = ['p b', 't d th dh', 'k g', 'f v h hh', 's z sh zh ch jh j ts', 'm n ng N ny', 'l r w y', 'aa ae ah ao aw ax ay eh er ey ih iy ow oy uh uw a i u e o'];
const classOf = new Map(CLASSES.flatMap((c, k) => c.split(' ').map((p) => [p, k] as const)));

type Pair = (a: readonly string[], b: readonly string[]) => number;
/** Log-odds that `b` is `a` heard: the best alignment of their phones. */
function pairScorer(D: typeof MATCHER): Pair {
  const cache = new Map<string, number>();
  return (a, b) => {
    const key = `${a.join(' ')}|${b.join(' ')}`;
    const known = cache.get(key);
    if (known !== undefined) return known;
    let prev = b.reduce<number[]>((r, _, j) => [...r, (j + 1) * D.phoneGap], [0]);
    for (let i = 0; i < a.length; i++) {
      const cur = [(i + 1) * D.phoneGap];
      for (let j = 0; j < b.length; j++) {
        const s = a[i] === b[j] ? D.same : classOf.get(a[i]!) !== undefined && classOf.get(a[i]!) === classOf.get(b[j]!) ? D.alike : D.other;
        cur.push(Math.max(prev[j]! + s, prev[j + 1]! + D.phoneGap, cur[j]! + D.phoneGap));
      }
      prev = cur;
    }
    cache.set(key, prev[b.length]!);
    return prev[b.length]!;
  };
}

const add = (a: number, b: number): number => {
  const hi = a > b ? a : b;
  const d = a > b ? b - a : a - b;
  return d < -30 || hi === -Infinity ? hi : hi + Math.log1p(Math.exp(d));
};

interface Problem {
  n: number; m: number;
  /** Moves that match pasted units to heard ones: pasted count, heard count, score of the move that ends at [i, j]. */
  match: Array<{ di: number; dj: number; s: Float64Array }>;
  skipP: Float64Array; skipH: Float64Array; inP: Float64Array; inH: Float64Array;
  /** Cost of opening a passage before pasted unit i (0..n). */
  open: Float64Array;
}
// States at [i, j] (i pasted and j heard units used): N = after a match or heard-only units; A = anything. Heard-only units come before
// pasted-only ones in every gap, so that one gap is one alignment and not one per interleaving.
const STATES = 4; // N, A, H (inside a heard passage), P (inside a pasted passage)

function forward(p: Problem, join: (a: number, b: number) => number): Float64Array {
  const w = p.m + 1;
  const F = new Float64Array((p.n + 1) * w * STATES).fill(-Infinity);
  for (let i = 0; i <= p.n; i++) {
    for (let j = 0; j <= p.m; j++) {
      const c = (i * w + j) * STATES;
      let N = i === 0 && j === 0 ? 0 : -Infinity;
      for (const k of p.match) if (i >= k.di && j >= k.dj) N = join(N, F[((i - k.di) * w + j - k.dj) * STATES + 1]! + k.s[i * w + j]!);
      let H = -Infinity;
      if (j > 0) {
        const l = c - STATES;
        H = join(F[l]! + p.open[i]!, F[l + 2]!) + p.inH[j - 1]!;
        N = join(N, F[l]! + p.skipH[j - 1]!);
        N = join(N, H);
      }
      let P = -Infinity;
      let A = N;
      if (i > 0) {
        const u = c - w * STATES;
        P = join(F[u + 1]! + p.open[i - 1]!, F[u + 3]!) + p.inP[i - 1]!;
        A = join(A, F[u + 1]! + p.skipP[i - 1]!);
        A = join(A, P);
      }
      F[c] = N; F[c + 1] = A; F[c + 2] = H; F[c + 3] = P;
    }
  }
  return F;
}

function backward(p: Problem): Float64Array {
  const w = p.m + 1;
  const B = new Float64Array((p.n + 1) * w * STATES).fill(-Infinity);
  for (let i = p.n; i >= 0; i--) {
    for (let j = p.m; j >= 0; j--) {
      const c = (i * w + j) * STATES;
      // From A: a match, or pasted-only units.
      let A = i === p.n && j === p.m ? 0 : -Infinity;
      for (const k of p.match) if (i + k.di <= p.n && j + k.dj <= p.m) A = add(A, B[((i + k.di) * w + j + k.dj) * STATES]! + k.s[(i + k.di) * w + j + k.dj]!);
      let P = -Infinity;
      if (i < p.n) {
        const d = c + w * STATES;
        const on = B[d + 3]! + p.inP[i]!;
        A = add(A, add(B[d + 1]! + p.skipP[i]!, on + p.open[i]!));
        P = on;
      }
      P = add(P, A);
      let N = A;
      let H = -Infinity;
      if (j < p.m) {
        const r = c + STATES;
        const on = B[r + 2]! + p.inH[j]!;
        N = add(N, add(B[r]! + p.skipH[j]!, on + p.open[i]!));
        H = on;
      }
      H = add(H, N);
      B[c] = N; B[c + 1] = A; B[c + 2] = H; B[c + 3] = P;
    }
  }
  return B;
}

/** For each pasted unit, the heard unit it is matched to in the best alignment, or -1. */
function bestPath(p: Problem): Int32Array {
  const F = forward(p, Math.max);
  const w = p.m + 1;
  const to = new Int32Array(p.n).fill(-1);
  let i = p.n, j = p.m, state = 1;
  const eq = (a: number, b: number) => Math.abs(a - b) < 1e-6;
  while (i > 0 || j > 0) {
    const c = (i * w + j) * STATES;
    const v = F[c + state]!;
    if (state === 1) {
      const u = c - w * STATES;
      if (eq(v, F[c]!)) state = 0;
      else if (i > 0 && eq(v, F[u + 1]! + p.skipP[i - 1]!)) i--;
      else state = 3;
    } else if (state === 3) {
      const u = c - w * STATES;
      state = eq(v, F[u + 1]! + p.open[i - 1]! + p.inP[i - 1]!) ? 1 : 3;
      i--;
    } else if (state === 2) {
      const l = c - STATES;
      state = eq(v, F[l]! + p.open[i]! + p.inH[j - 1]!) ? 0 : 2;
      j--;
    } else {
      const k = p.match.find((x) => i >= x.di && j >= x.dj && eq(v, F[((i - x.di) * w + j - x.dj) * STATES + 1]! + x.s[i * w + j]!));
      if (k) {
        for (let d = 1; d <= k.di; d++) to[i - d] = j - k.dj + Math.min(k.dj, k.di - d + 1) - 1;
        i -= k.di; j -= k.dj; state = 1;
      } else if (j > 0 && eq(v, F[c - STATES]! + p.skipH[j - 1]!)) j--;
      else state = 2;
    }
  }
  return to;
}

/** The best stretch of `pasted` units that sounds like `run`: [from, to) and the share of the run's phones matched in it. */
function findAgain(run: readonly HeardUnit[], pasted: ReadonlyArray<readonly string[]>, score: Pair, D: typeof MATCHER): { from: number; to: number; share: number; runFrom: number; runTo: number; matched: number } | null {
  const w = run.length + 1;
  const S = new Float64Array((pasted.length + 1) * w);
  const from = new Int32Array(S.length), runFrom = new Int32Array(S.length);
  const got = new Float64Array(S.length);
  let best = 0;
  for (let i = 0; i <= pasted.length; i++) for (let j = 0; j < w; j++) {
    const c = i * w + j;
    from[c] = i;
    runFrom[c] = j;
    if (i === 0 || j === 0) continue;
    const a = pasted[i - 1]!, b = run[j - 1]!.sounds;
    const s = score(a, b);
    const ways: Array<[number, number, number]> = [[c - w - 1, s, s > 0 ? b.length : 0], [c - w, D.skipUnit + D.skipPhone * a.length, 0], [c - 1, D.skipUnit + D.skipPhone * b.length, 0]];
    for (const [q, v, g] of ways) if (S[q]! + v > S[c]!) { S[c] = S[q]! + v; from[c] = S[q]! > 0 ? from[q]! : i - 1; runFrom[c] = S[q]! > 0 ? runFrom[q]! : j - 1; got[c] = (S[q]! > 0 ? got[q]! : 0) + g; }
    if (S[c]! > S[best]!) best = c;
  }
  if (S[best] === 0) return null;
  return { from: from[best]!, to: Math.floor(best / w), share: got[best]! / run.reduce((k, u) => k + u.sounds.length, 0), runFrom: runFrom[best]!, runTo: best % w, matched: got[best]! };
}

/** A run as pasted words where it sings them again, heard words elsewhere. `at`: the run's first heard unit. */
function compose(run: readonly HeardUnit[], at: number, pasted: ReadonlyArray<readonly string[]>, score: Pair, D: typeof MATCHER): MissingRun['text'] {
  if (run.length === 0) return [];
  const a = findAgain(run, pasted, score, D);
  const size = a ? run.slice(a.runFrom, a.runTo).reduce((k, u) => k + u.sounds.length, 0) : 0;
  if (!a || a.matched < D.piecePhones || a.matched < D.pieceShare * size) return [{ source: 'heard', from: at, to: at + run.length }];
  return [...compose(run.slice(0, a.runFrom), at, pasted, score, D), { source: 'pasted', from: a.from, to: a.to }, ...compose(run.slice(a.runTo), at + a.runTo, pasted, score, D)];
}

/**
 * `singing`: seconds of voice in [from, to], for the room that lines not heard would have; without it, every second counts as singing.
 */
export function matchPasted(heard: readonly HeardUnit[], lines: readonly PastedLine[], options: MatcherOptions = {}, singing: (from: number, to: number) => number = (a, b) => b - a): Matching {
  const D = { ...MATCHER, ...options };
  const score = pairScorer(D);
  const units = lines.flat();
  const lineStart: number[] = [];
  for (let n = 0, l = 0; l < lines.length; l++) { lineStart.push(n); n += lines[l]!.length; }
  const lineOf = lines.flatMap((l, k) => l.map(() => k));
  const n = units.length, m = heard.length;
  const phones = units.map((u) => u.length);
  const none: Matching = { lines: lines.map(() => ({ window: null, start: null, confidence: 0, heard: 0 })), missing: [], unsung: [] };
  if (n === 0 || m === 0) return none;

  const w = m + 1;
  const problem = (k: number): Problem => {
    const one = new Float64Array((n + 1) * w), split = new Float64Array(one.length).fill(-Infinity), merge = new Float64Array(one.length).fill(-Infinity);
    for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) {
      const a = units[i - 1]!, b = heard[j - 1]!.sounds;
      one[i * w + j] = k * score(a, b);
      // "around" heard as "a round", and the other way: only worth it for units of two phones and more.
      if (j > 1 && a.length > 3) split[i * w + j] = k * (score(a, [...heard[j - 2]!.sounds, ...b]) - 1);
      if (i > 1 && b.length > 3 && lineOf[i - 1] === lineOf[i - 2]) merge[i * w + j] = k * (score([...units[i - 2]!, ...a], b) - 1);
    }
    const starts = new Set(lineStart);
    return {
      n, m,
      match: [{ di: 1, dj: 1, s: one }, { di: 1, dj: 2, s: split }, { di: 2, dj: 1, s: merge }],
      skipP: Float64Array.from(phones, (x) => k * (D.skipUnit + D.skipPhone * x)),
      skipH: Float64Array.from(heard, (h) => k * (D.skipUnit + D.skipPhone * h.sounds.length)),
      inP: Float64Array.from(phones, (x) => k * D.passagePhone * x),
      inH: Float64Array.from(heard, (h) => k * D.passagePhone * h.sounds.length),
      open: Float64Array.from({ length: n + 1 }, (_, i) => k * (i === n || starts.has(i) ? D.passage : D.passageInLine)),
    };
  };
  const p = problem(D.trust);
  const F = forward(p, add), B = backward(p);
  const total = F[(n * w + m) * STATES + 1]!;
  /** Probability that the match move `k` ends at [i, j]. */
  const moved = (k: Problem['match'][number], i: number, j: number): number => {
    const v = F[((i - k.di) * w + j - k.dj) * STATES + 1]! + k.s[i * w + j]! + B[(i * w + j) * STATES]! - total;
    return v < -12 ? 0 : Math.exp(v);
  };
  const post: Array<Array<{ j: number; p: number }>> = units.map(() => []);
  for (const k of p.match) for (let i = k.di; i <= n; i++) for (let j = k.dj; j <= m; j++) {
    const q = moved(k, i, j);
    if (q < 0.005 || k.s[i * w + j]! <= 0) continue;
    for (let d = 0; d < k.di; d++) post[i - 1 - d]!.push({ j: j - k.dj, p: q });
  }
  const best = bestPath(problem(1));
  for (let i = 0; i < n; i++) if (best[i]! >= 0 && score(units[i]!, heard[best[i]!]!.sounds) <= -2) best[i] = -1;

  // Seconds per phone, from neighbours matched one after the other.
  const paces: number[] = [];
  for (let i = 1; i < n; i++) if (best[i]! >= 0 && best[i - 1]! >= 0 && best[i]! === best[i - 1]! + 1) paces.push((heard[best[i]!]!.start - heard[best[i - 1]!]!.start) / phones[i - 1]!);
  const pace = paces.sort((a, b) => a - b)[paces.length >> 1] ?? 0.12;

  const out: LineMatch[] = lines.map((line, l) => {
    const i0 = lineStart[l]!;
    const size = line.reduce((k, u) => k + u.length, 0);
    let before = 0, heardPhones = 0;
    const votes: Array<{ at: number; t: number; weight: number; before: number }> = [];
    line.forEach((u, k) => {
      if (best[i0 + k]! >= 0) heardPhones += u.length;
      for (const { j, p: q } of post[i0 + k]!) votes.push({ at: heard[j]!.start - before * pace, t: heard[j]!.start, weight: q * u.length, before });
      before += u.length;
    });
    const share = size === 0 ? 0 : heardPhones / size;
    if (votes.length === 0) return { window: null, start: null, confidence: 0, heard: share };
    // The place most of the line agrees on. A line sung slower or faster than the song's pace spreads its votes: more room for later words.
    const near = (v: (typeof votes)[number], at: number) => Math.abs(v.at - at) <= D.placeSec + 0.5 * v.before * pace;
    let at = 0, support = -1;
    for (const c of votes) {
      const s = votes.reduce((k, v) => k + (near(v, c.at) ? v.weight : 0), 0);
      if (s > support + 1e-9) { support = s; at = c.at; }
    }
    const all = votes.reduce((k, v) => k + v.weight, 0);
    const first = votes.filter((v) => near(v, at) && v.weight > 0).reduce((a, v) => (v.before < a.before || (v.before === a.before && v.weight > a.weight) ? v : a));
    // The first word may be a stray match of little weight: take the first with half of its probability here.
    const byWord = new Map<number, { weight: number; v: (typeof votes)[number] }>();
    for (const v of votes) if (near(v, at)) { const e = byWord.get(v.before); byWord.set(v.before, { weight: (e?.weight ?? 0) + v.weight, v: !e || v.weight > e.v.weight ? v : e.v }); }
    const sizeAt = new Map<number, number>();
    { let b = 0; for (const u of line) { sizeAt.set(b, u.length); b += u.length; } }
    const sure = [...byWord.entries()].sort((a, b) => a[0] - b[0]).find(([b, e]) => e.weight >= 0.5 * sizeAt.get(b)!);
    const lead = sure ? sure[1].v : first;
    const start = Math.max(0, lead.at);
    const confidence = support / all;
    const ok = confidence >= D.minConfidence && support >= Math.min(D.minPhones, size) && support >= D.minShare * size;
    let earliest = start - D.windowSec;
    if (lead.before > 0) {
      let q = i0 - 1;
      while (q >= 0 && best[q]! < 0) q--;
      const last = q < 0 ? 0 : heard[best[q]!]!.start;
      earliest = Math.min(earliest, Math.max(last, start - D.windowBackSec));
    }
    return { window: ok ? [Math.max(0, earliest), start + D.windowSec] : null, start, confidence, heard: share };
  });

  const heardShare = phones.reduce((k, x, i) => k + (best[i]! >= 0 ? x : 0), 0) / Math.max(1, phones.reduce((a, b) => a + b, 0));
  // Singing the lyrics lack: gaps of the best alignment in which more was heard than was pasted.
  const missing: MissingRun[] = [];
  const unsungGaps: UnsungRun[] = [];
  const anchors: Array<[number, number]> = [[-1, -1]];
  for (let i = 0; i < n; i++) if (best[i]! >= 0) anchors.push([i, best[i]!]);
  anchors.push([n, m]);
  // Few matches inside a run do not end it: anchors that stand alone between two large gaps are noise.
  const solid = anchors.filter(([i, j], k) => {
    if (k === 0 || k === anchors.length - 1) return true;
    let a = k, b = k;
    while (a > 1 && anchors[a]![1] - anchors[a - 1]![1] <= 2 && anchors[a]![0] - anchors[a - 1]![0] <= 2) a--;
    while (b < anchors.length - 2 && anchors[b + 1]![1] - anchors[b]![1] <= 2 && anchors[b + 1]![0] - anchors[b]![0] <= 2) b++;
    let s = 0;
    for (let q = a; q <= b; q++) s += score(units[anchors[q]![0]]!, heard[anchors[q]![1]]!.sounds);
    return s >= 12 || (i < 0 && j < 0);
  });
  for (let k = 1; k < solid.length; k++) {
    const [i1, j1] = solid[k - 1]!, [i2, j2] = solid[k]!;
    const run = heard.slice(j1 + 1, j2);
    let ph = 0, pp = 0;
    for (const h of run) ph += h.sounds.length;
    for (let i = i1 + 1; i < i2; i++) pp += phones[i]!;
    if (ph - pp >= D.missingPhones) {
      const again = findAgain(run, units, score, D);
      const beforeLine = i2 >= n ? lines.length : i2 === lineStart[lineOf[i2]!] || i1 < 0 || lineOf[i1] !== lineOf[i2] ? lineOf[i2]! : lineOf[i2]! + 1;
      let repeats: MissingRun['repeats'] = null;
      if (again && again.share >= D.repeatShare) {
        // Whole lines, those of which at least half is in the stretch.
        const part = (l: number) => (Math.min(again.to, lineStart[l]! + lines[l]!.length) - Math.max(again.from, lineStart[l]!)) / Math.max(1, lines[l]!.length);
        const ls = lines.map((_, l) => l).filter((l) => part(l) >= 0.5);
        if (ls.length > 0) repeats = { from: ls[0]!, to: ls[ls.length - 1]! + 1, share: again.share };
      }
      missing.push({ from: j1 + 1, to: j2, start: run[0]!.start, end: run[run.length - 1]!.start, beforeLine, repeats, text: compose(run, j1 + 1, units, score, D) });
    }
    // Lines of the gap that are hardly heard, in runs.
    const unheardLine = (l: number) => lines[l]!.length > 0 && lineStart[l]! > i1 - lines[l]!.length * 0.5 && out[l]!.heard < D.unsungHeard;
    const from = i1 < 0 ? 0 : lineOf[i1]!, to = i2 >= n ? lines.length - 1 : lineOf[i2]!;
    for (let l = from; l <= to; l++) {
      if (!unheardLine(l) || unsungGaps.some((g) => l < g.to)) continue;
      let e = l;
      while (e + 1 <= to && unheardLine(e + 1)) e++;
      let need = 0;
      for (let q = l; q <= e; q++) need += lines[q]!.reduce((s, u) => s + u.length, 0);
      const t1 = j1 < 0 ? 0 : heard[j1]!.start + phones[i1]! * pace;
      const t2 = j2 >= m ? heard[m - 1]!.start + 30 : heard[j2]!.start;
      // Other pasted units of the gap take their part of the room.
      const room = Math.max(0, singing(t1, Math.max(t1, t2)) - Math.max(0, pp - need) * pace) / (need * pace);
      if (heardShare >= D.minHeard && pp - ph >= D.unsungPhones && need >= D.unsungPhones && room <= D.unsungRoom) unsungGaps.push({ from: l, to: e + 1, room });
      l = e;
    }
  }

  // A line that a missing run sings again could as well be that run: no window, unless another line with a window of its own lies between them.
  if (D.repeatGuard > 0) {
    const sure = (l: number, skip: { from: number; to: number }) => (l < skip.from || l >= skip.to) && out[l]!.window !== null;
    for (const r of missing) {
      if (!r.repeats) continue;
      const { from, to } = r.repeats;
      // The copy between which and the run nothing certain lies.
      for (let l = 0; l < lines.length; l++) {
        if (!findsLine(lines[l]!, lines.slice(from, to).flat(), score)) continue;
        const [a, b] = l < r.beforeLine ? [l + 1, r.beforeLine] : [r.beforeLine, l];
        let between = false;
        for (let q = a; q < b && !between; q++) between = sure(q, r.repeats) && !findsLine(lines[q]!, lines.slice(from, to).flat(), score);
        if (!between) out[l] = { ...out[l]!, window: null };
      }
    }
  }
  return { lines: out, missing, unsung: unsungGaps };
}

/** Whether the line is sung as a whole somewhere in `text`. */
function findsLine(line: PastedLine, text: ReadonlyArray<readonly string[]>, score: Pair): boolean {
  if (line.length === 0) return false;
  for (let k = 0; k + line.length <= text.length; k++) {
    let good = 0;
    for (let i = 0; i < line.length; i++) if (score(line[i]!, text[k + i]!) > 0) good++;
    if (good >= 0.8 * line.length) return true;
  }
  return false;
}
