// src/sheet/harmony.ts
// Chords and key from the piano and bass notes. No model: the notes of each beat are added up by pitch class, and the chords are the
// chain that explains them best, with a cost for every change. What was measured and where it goes wrong: docs/sheet.md.
// Chords that a model heard in the audio only need to be put on the beats: placeChords.
// No Node or Bun imports.
import type { HeardChord, PedalSpan, TranscribedNote } from '../transcribe/types.ts';

type Pitched = Pick<TranscribedNote, 'start' | 'end' | 'pitch' | 'velocity'>;

/** A chord quality: semitones above the root, and a handicap that keeps rarer and larger chords for clear cases. */
interface Quality {
  suffix: string;
  tones: readonly number[];
  handicap: number;
}
const QUALITIES: readonly Quality[] = [
  { suffix: '', tones: [0, 4, 7], handicap: 0 },
  { suffix: 'm', tones: [0, 3, 7], handicap: 0 },
  { suffix: '7', tones: [0, 4, 7, 10], handicap: 0.1 },
  { suffix: 'maj7', tones: [0, 4, 7, 11], handicap: 0.1 },
  { suffix: 'm7', tones: [0, 3, 7, 10], handicap: 0.1 },
  { suffix: 'sus4', tones: [0, 5, 7], handicap: 0.1 },
  { suffix: 'sus2', tones: [0, 2, 7], handicap: 0.15 },
  { suffix: 'dim', tones: [0, 3, 6], handicap: 0.1 },
  { suffix: 'm7b5', tones: [0, 3, 6, 10], handicap: 0.1 },
  { suffix: 'aug', tones: [0, 4, 8], handicap: 0.15 },
  { suffix: '5', tones: [0, 7], handicap: 0.1 },
];

export const TUNING = {
  /** Seconds in which a note fades to 1/e. */
  fade: 1.5,
  /** Cost of the notes that are not in the chord (their share of the beat). */
  foreign: 1,
  /** Gain when the lowest note is the root, and when it is another tone of the chord. */
  bassRoot: 0.4,
  bassTone: 0.1,
  /** Cost of each chord tone that nobody plays in the beat. */
  absent: 0.15,
  /** Cost of a change on a downbeat, on another odd beat of the bar, and on an even one. */
  changeBar: 0.3,
  changeHalf: 0.5,
  changeBeat: 0.9,
  /** Weight of a note that only the sustain pedal holds. */
  pedal: 0.5,
};
export type Tuning = typeof TUNING;

export interface Chord {
  /** Pitch class of the root, 0 = C. */
  root: number;
  /** '' = major, 'm', '7', 'maj7', ... */
  quality: string;
  /** Pitch class of the bass note when it is not the root. */
  bass: number | null;
}

/** A chord from beat `from` to beat `to` (not included), as indices into the beats given. */
export interface ChordSpan extends Chord {
  from: number;
  to: number;
  /** 0..1: how much of what plays is in the chord. */
  fit: number;
  /** Lead over the best chord with another root or another third, per beat. */
  margin: number;
}

const CHORDS = Array.from({ length: 12 }, (_, root) => QUALITIES.map((q) => ({ root, q, has: Array.from({ length: 12 }, (_, pc) => q.tones.includes((pc - root + 12) % 12)) }))).flat();
type Candidate = (typeof CHORDS)[number];

/** Beats of the chords. `edges` has one time more than there are beats. `inBar` is the 0-based place of each beat in its bar. */
export interface BeatEdges {
  edges: readonly number[];
  inBar: readonly number[];
}

/** Adds the weight of each note to `into[beat][pitch class]`. A note fades from its start. */
function addNotes(into: number[][], edges: readonly number[], notes: readonly Pitched[], fade: number, from: (n: Pitched) => number, to: (n: Pitched) => number, gain: number): void {
  let first = 0;
  for (const n of notes) {
    const [a, b] = [from(n), to(n)];
    while (first < into.length && edges[first + 1]! <= n.start) first++;
    for (let k = first; k < into.length && edges[k]! < b; k++) {
      const [x, y] = [Math.max(a, edges[k]!), Math.min(b, edges[k + 1]!)];
      if (y > x) into[k]![n.pitch % 12]! += gain * (0.2 + 0.8 * n.velocity) * fade * (Math.exp((n.start - x) / fade) - Math.exp((n.start - y) / fade));
    }
  }
}

const sum = (v: readonly number[]): number => v.reduce((a, b) => a + b, 0);
const byStart = <T extends Pitched>(notes: readonly T[]): T[] => [...notes].sort((a, b) => a.start - b.start);

/** Where each piano note stops sounding: its own end, or the end of the sustain pedal that holds it, or its key's next note. */
function ringEnds(notes: readonly Pitched[], pedals: readonly PedalSpan[]): Map<Pitched, number> {
  const sustain = pedals.filter((p) => p.pedal === 'sustain').sort((a, b) => a.start - b.start);
  const next = new Map<number, number>();
  const out = new Map<Pitched, number>();
  for (let i = notes.length - 1; i >= 0; i--) {
    const n = notes[i]!;
    const held = sustain.find((p) => p.start <= n.end && p.end > n.end);
    out.set(n, Math.max(n.end, Math.min(held?.end ?? n.end, next.get(n.pitch) ?? Infinity)));
    next.set(n.pitch, n.start);
  }
  return out;
}

/** The chords of a song. Beats in which nothing plays keep the chord before them, up to a bar. */
export function findChords(grid: BeatEdges, piano: readonly Pitched[], pedals: readonly PedalSpan[], bass: readonly Pitched[], tuning: Tuning = TUNING): ChordSpan[] {
  const { edges, inBar } = grid;
  const count = edges.length - 1;
  const keys = byStart(piano);
  const low = byStart(bass);
  const all = Array.from({ length: count }, () => new Array<number>(12).fill(0));
  const lows = Array.from({ length: count }, () => new Array<number>(12).fill(0));
  const rings = ringEnds(keys, pedals);
  addNotes(all, edges, keys, tuning.fade, (n) => n.start, (n) => n.end, 1);
  addNotes(all, edges, keys, tuning.fade, (n) => n.end, (n) => rings.get(n)!, tuning.pedal);
  addNotes(lows, edges, low, tuning.fade, (n) => n.start, (n) => n.end, 1);
  // Without a bass in the beat its lowest piano note counts as one.
  const lowest = new Array<number>(count).fill(Infinity);
  let first = 0;
  for (const n of keys) {
    while (first < count && edges[first + 1]! <= n.start + 0.03) first++;
    for (let k = first; k < count && edges[k]! + 0.05 < rings.get(n)!; k++) lowest[k] = Math.min(lowest[k]!, n.pitch);
  }
  for (let k = 0; k < count; k++) {
    if (sum(lows[k]!) > 0) for (let pc = 0; pc < 12; pc++) all[k]![pc]! += lows[k]![pc]!;
    else if (lowest[k]! < Infinity) lows[k]![lowest[k]! % 12] = 1;
  }
  const totals = all.map(sum);
  const typical = [...totals].filter((t) => t > 0).sort((a, b) => a - b)[Math.floor(totals.filter((t) => t > 0).length / 2)] ?? 1;

  /** How well chord `c` explains beat `k`; 0 in a silent beat. */
  const score = (k: number, c: Candidate): number => {
    const total = totals[k]!;
    if (total === 0) return 0;
    // Nothing is low in a beat that only holds the last moment of a note.
    const lowTotal = sum(lows[k]!) || 1;
    let s = -c.q.handicap;
    for (let pc = 0; pc < 12; pc++) {
      const share = all[k]![pc]! / total;
      if (c.has[pc]) s += share - (share < 0.03 ? tuning.absent : 0);
      else s -= tuning.foreign * share;
      if (c.has[pc]) s += ((pc === c.root ? tuning.bassRoot : tuning.bassTone) * lows[k]![pc]!) / lowTotal;
    }
    return s * Math.min(1, total / typical);
  };

  const scores = Array.from({ length: count }, (_, k) => CHORDS.map((c) => score(k, c)));
  const back: Int16Array[] = [];
  let best = scores[0] ? [...scores[0]] : [];
  for (let k = 1; k < count; k++) {
    let top = 0;
    for (let c = 1; c < best.length; c++) if (best[c]! > best[top]!) top = c;
    const cost = inBar[k] === 0 ? tuning.changeBar : inBar[k]! % 2 === 0 ? tuning.changeHalf : tuning.changeBeat;
    const from = new Int16Array(best.length);
    best = best.map((v, c) => {
      const change = best[top]! - cost;
      from[c] = v >= change ? c : top;
      return Math.max(v, change) + scores[k]![c]!;
    });
    back.push(from);
  }
  if (count === 0) return [];
  let at = best.indexOf(Math.max(...best));
  const path = new Array<number>(count);
  for (let k = count - 1; k >= 0; k--) {
    path[k] = at;
    if (k > 0) at = back[k - 1]![at]!;
  }

  // Silent beats longer than a bar have no chord.
  const silent = totals.map((t) => t < typical * 0.02);
  for (let k = 0; k < count; k++) {
    if (!silent[k]) continue;
    let end = k;
    while (end < count && silent[end]) end++;
    if (k === 0 || end === count || end - k > 4) path.fill(-1, k, end);
    k = end;
  }

  const spans: ChordSpan[] = [];
  for (let from = 0; from < count; ) {
    let to = from + 1;
    while (to < count && path[to] === path[from]) to++;
    if (path[from]! >= 0) {
      const own = CHORDS[path[from]!]!;
      const chroma = new Array<number>(12).fill(0);
      const bassNotes = new Array<number>(12).fill(0);
      for (let k = from; k < to; k++) {
        const lowTotal = sum(lows[k]!) || 1;
        for (let pc = 0; pc < 12; pc++) {
          chroma[pc]! += all[k]![pc]!;
          bassNotes[pc]! += lows[k]![pc]! / lowTotal;
        }
      }
      const total = (c: number): number => scores.slice(from, to).reduce((s, row) => s + row[c]!, 0);
      const third = (c: Candidate): number => c.q.tones[1]!;
      const rival = Math.max(...CHORDS.flatMap((c, i) => (c.root !== own.root || (own.q.suffix !== '5' && third(c) !== third(own)) ? [total(i)] : [])));
      const bassPc = bassNotes.indexOf(Math.max(...bassNotes));
      spans.push({
        from,
        to,
        root: own.root,
        quality: own.q.suffix,
        bass: bassPc !== own.root && bassNotes[bassPc]! >= 0.7 * sum(bassNotes) ? bassPc : null,
        fit: sum(chroma.filter((_, pc) => own.has[pc])) / (sum(chroma) || 1),
        margin: (total(path[from]!) - rival) / (to - from),
      });
    }
    from = to;
  }
  return spans;
}

/** `confidence` of a heard chord below which it is unsure: the model finds its root and triad less likely than all others together. */
const SURE_HEARD = 0.5;

/** The heard chords on the beats: each beat gets the chord that sounds for most of it, or none. */
export function placeChords(edges: readonly number[], heard: readonly HeardChord[]): Array<Chord & { from: number; to: number; sure: boolean }> {
  const chords = [...heard].sort((a, b) => a.start - b.start);
  const out: Array<Chord & { from: number; to: number; sure: boolean }> = [];
  let last: HeardChord | null = null;
  let first = 0;
  for (let k = 0; k + 1 < edges.length; k++) {
    const [a, b] = [edges[k]!, edges[k + 1]!];
    while (first < chords.length && chords[first]!.end <= a) first++;
    // What is left of the beat has no chord.
    let [best, most, rest] = [null as HeardChord | null, 0, b - a];
    for (let i = first; i < chords.length && chords[i]!.start < b; i++) {
      const time = Math.min(b, chords[i]!.end) - Math.max(a, chords[i]!.start);
      rest -= time;
      if (time > most) [best, most] = [chords[i]!, time];
    }
    if (rest > most) best = null;
    if (best && best === last) out.at(-1)!.to = k + 1;
    else if (best) out.push({ from: k, to: k + 1, root: best.root, quality: best.quality, bass: best.bass, sure: best.confidence >= SURE_HEARD });
    last = best;
  }
  return out;
}

export interface Key {
  /** Pitch class of the tonic, 0 = C. */
  tonic: number;
  mode: 'major' | 'minor';
  /** Correlation of the notes with the profile of the key. */
  score: number;
}

/** How often each degree of a key is played, from its tonic up, in the pieces counted by Albrecht and Shanahan (2013). */
const KEY_PROFILES = {
  major: [0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.08, 0.008, 0.081],
  minor: [0.22, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052],
} as const;

/** Seconds of each pitch class. */
export function pitchClassTime(notes: readonly Pitched[]): number[] {
  const out = new Array<number>(12).fill(0);
  for (const n of notes) out[n.pitch % 12]! += n.end - n.start;
  return out;
}

/** All 24 keys, the best first, for the time of each pitch class. */
export function rankKeys(chroma: readonly number[]): Key[] {
  const correlate = (a: readonly number[], b: readonly number[]): number => {
    const [ma, mb] = [sum(a) / 12, sum(b) / 12];
    let [ab, aa, bb] = [0, 0, 0];
    for (let i = 0; i < 12; i++) {
      const [x, y] = [a[i]! - ma, b[i]! - mb];
      ab += x * y;
      aa += x * x;
      bb += y * y;
    }
    return aa === 0 ? 0 : ab / Math.sqrt(aa * bb);
  };
  return Array.from({ length: 12 }, (_, tonic) => (['major', 'minor'] as const).map((mode) => ({ tonic, mode, score: correlate(Array.from({ length: 12 }, (_, i) => chroma[(tonic + i) % 12]!), KEY_PROFILES[mode]) })))
    .flat()
    .sort((a, b) => b.score - a.score);
}
