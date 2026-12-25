// src/sheet/text.ts
// Prints a song sheet as text: a line per bar, with repeats folded. No Node or Bun imports.
import type { DrumKind } from '../transcribe/types.ts';
import type { Key } from './harmony.ts';
import type { SheetBar, SheetChord, SheetNote, SheetPianoNote, SongSheet } from './sheet.ts';

const SHARPS = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
const FLATS = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B'];
/** Tonics of the major keys that are written with flats: Db, Eb, F, Ab, Bb. */
const FLAT_KEYS = [1, 3, 5, 8, 10];

/** The names of the 12 pitch classes in `key`. A minor key with flats keeps its raised third and seventh as sharps (F# and C# in D minor). */
export function pitchNames(key: Key | undefined): string[] {
  if (!key || !FLAT_KEYS.includes((key.tonic + (key.mode === 'minor' ? 3 : 0)) % 12)) return SHARPS;
  return FLATS.map((name, pc) => (key.mode === 'minor' && [4, 11].includes((pc - key.tonic + 12) % 12) ? SHARPS[pc]! : name));
}

const DRUM_LETTERS: Record<DrumKind, string> = { kick: 'K', snare: 'S', ghost: 'g', tom: 'T', hat: 'h', crash: 'C', cymbal: 'C' };

/** 1, 2.5, 3.33 */
const num = (v: number): string => String(Math.round(v * 100) / 100);
const range = (a: number, b: number): string => (a === b ? `${a}` : `${a}-${b}`);

/** "C2 x8/0.5" for at least three equal tokens at equal distances, else each token with its beat. */
function runs(items: ReadonlyArray<{ at: number; token: string }>): string[] {
  const out: string[] = [];
  for (let i = 0; i < items.length; ) {
    const { at, token } = items[i]!;
    const step = (items[i + 1]?.at ?? at) - at;
    let n = 1;
    while (items[i + n]?.token === token && Math.abs(items[i + n]!.at - (at + n * step)) < 0.01 && step > 0) n++;
    if (n < 3) n = 1;
    out.push(n > 1 ? `${num(at)} ${token} x${n}/${num(step)}` : `${num(at)} ${token}`);
    i += n;
  }
  return out;
}

/** A note that still sounds where a bar begins, and the beat of the bar it stops at. */
interface Held {
  pitch: number;
  until: number;
}

/** What each bar of a one-voice part goes on with from the bars before it. */
function heldNotes(bars: readonly SheetBar[], part: 'vocal' | 'bass'): Array<Held | null> {
  let last: Held | null = null;
  return bars.map((b) => {
    const held = last && last.until > 1.25 ? last : null;
    const own = b[part]?.at(-1);
    if (own) last = { pitch: own.pitch, until: own.at + own.length };
    if (last) last = { pitch: last.pitch, until: last.until - b.beats };
    return held;
  });
}

/** A one-voice part: a held note (~), its notes, and a rest (-) where it is silent for half a beat or more after a note. */
function voice(bar: SheetBar, notes: ReadonlyArray<SheetNote & { sure?: boolean }>, held: Held | null, name: (pitch: number) => string): Array<{ at: number; token: string }> {
  const out: Array<{ at: number; token: string }> = [];
  let end: number | null = null;
  const rest = (until: number): void => {
    if (end !== null && until - end >= 0.5) out.push({ at: end, token: '-' });
  };
  if (held && notes[0]?.at !== 1) {
    out.push({ at: 1, token: `~${name(held.pitch)}` });
    end = held.until;
  }
  for (const n of notes) {
    rest(n.at);
    out.push({ at: n.at, token: `${name(n.pitch)}${n.sure === false ? '?' : ''}` });
    end = n.at + n.length;
  }
  rest(bar.beats + 1);
  return out;
}

function drumGrid(bar: SheetBar): string {
  const cells = Array.from({ length: bar.beats * bar.steps }, () => '');
  const order = Object.values(DRUM_LETTERS);
  for (const h of bar.drums!) cells[Math.max(0, Math.round((h.at - 1) * bar.steps))] += DRUM_LETTERS[h.drum];
  const text = cells.map((c) => (c === '' ? '.' : c.length === 1 ? c : `[${[...c].sort((a, b) => order.indexOf(a) - order.indexOf(b)).join('')}]`));
  return Array.from({ length: bar.beats }, (_, k) => text.slice(k * bar.steps, (k + 1) * bar.steps).join('')).join(' ');
}

/** The syllables of a bar, to be paired with the vocal notes by their order, or each with its beat when there are no notes to pair with. */
function lyricText(bar: SheetBar, timed: boolean): string {
  if (timed) return bar.lyric!.map((s) => `${num(s.at)} ${s.join === 'line' ? '/' : s.join === 'word' ? '-' : ''}${s.text}`).join(', ');
  return bar
    .lyric!.map((s, i) => {
      const join = s.join === 'line' ? (i === 0 ? '/ ' : ' / ') : s.join === 'space' ? (i === 0 ? '' : ' ') : '-';
      return `${join}${s.pitched ? s.text : `(${s.text})`}`;
    })
    .join('');
}

const COLUMNS = ['chords', 'vocal', 'lyric', 'piano', 'bass', 'drums', 'other'] as const;
type Column = (typeof COLUMNS)[number];

const LEGEND: Record<Column, string> = {
  chords: 'chords: worked out from the {parts} notes, not heard. C/E = C over an E bass, C5 = C and G without a third. A ? marks a chord that another one fits almost as well.',
  vocal: 'vocal: the lead. "2.5 A4" = A4 starts at beat 2.5 (C4 = middle C). ~A4 still sounds from the bar before, - is a rest. A ? marks a pitch that the singer does not hold clearly.',
  lyric: 'lyric: a syllable per vocal note, in the same order. ~ and - have none. A syllable in (brackets) has no note. "-" joins the syllables of a word, "/" starts a lyric line.',
  piano: 'piano: the top note of each stroke. C5+2 = two more notes under it.',
  bass: 'bass: written like the vocal. D2 x8/0.5 = eight times, one every 0.5 beat.',
  drums: 'drums: a group per beat, four places in each (three in a bar of triplets). K kick, S snare, g ghost note, T tom, h hat, C crash or ride, [KC] together, . nothing.',
  other: 'other: the stem with the rest of the band, written like the piano, for each instrument. The instrument names are guesses, and a note can be under the wrong one.',
};

const TIMED_LYRIC = 'lyric: "2.5 la" = the syllable starts at beat 2.5. "-la" goes on with the word before it, "/la" starts a lyric line.';

export interface SheetTextOptions {
  /** First and last bar to print. */
  bars?: { from: number; to: number };
  /** False prints every bar in full. */
  fold?: boolean;
}

/** Lead of the best key over the next one below which it gets a ? (docs/sheet.md). */
const SURE_KEY = 0.08;

/** A cell at least this long is replaced by "=12" when bar 12 has printed the same. */
const LONG_CELL = 13;

export function formatSheet(sheet: SongSheet, options: SheetTextOptions = {}): string {
  const { bars: limits, fold = true } = options;
  const names = pitchNames(sheet.keys[0]);
  const note = (pitch: number): string => `${names[pitch % 12]}${Math.floor(pitch / 12) - 1}`;
  const chord = (c: SheetChord): string => `${num(c.at)} ${names[c.root]}${c.quality}${c.bass === null ? '' : `/${names[c.bass]}`}${c.sure ? '' : '?'}`;
  const keyName = (k: Key): string => `${names[k.tonic]} ${k.mode}`;

  const held = { vocal: heldNotes(sheet.bars, 'vocal'), bass: heldNotes(sheet.bars, 'bass') };
  const plain = (items: ReadonlyArray<{ at: number; token: string }>): string[] => items.map((i) => `${num(i.at)} ${i.token}`);
  const strokes = (notes: readonly SheetPianoNote[]): string => runs(notes.map((n) => ({ at: n.at, token: `${note(n.pitch)}${n.under > 0 ? `+${n.under}` : ''}` }))).join(', ');
  const cells = (b: SheetBar, i: number): Record<Column, string> => ({
    chords: b.chords?.map(chord).join(', ') ?? '',
    vocal: b.vocal ? plain(voice(b, b.vocal, held.vocal[i]!, note)).join(', ') : '',
    lyric: b.lyric ? lyricText(b, !sheet.lyricPaired) : '',
    piano: b.piano ? strokes(b.piano) : '',
    bass: b.bass ? runs(voice(b, b.bass, held.bass[i]!, note)).join(', ') : '',
    drums: b.drums && b.drums.length > 0 ? drumGrid(b) : '',
    other: b.other?.map((t) => `${t.instrument}: ${strokes(t.notes)}`).join('; ') ?? '',
  });

  const shown = sheet.bars.map((bar, i) => ({ bar, cells: cells(bar, i) })).filter(({ bar }) => !limits || (bar.bar >= limits.from && bar.bar <= limits.to));
  const columns = COLUMNS.filter((c) => shown.some((r) => r.cells[c] !== '') || (c !== 'chords' && c !== 'lyric' && sheet.parts[c]));
  const whole = shown.map((r) => JSON.stringify([r.bar.beats, r.bar.steps, ...columns.map((c) => r.cells[c])]));
  const empty = shown.map((r) => columns.every((c) => r.cells[c] === ''));
  const hasLoud = sheet.bars.some((b) => b.loud !== null);

  const sources = !sheet.parts.other ? 'piano and bass' : [...(['piano', 'bass'] as const).filter((p) => sheet.parts[p]), 'other'].join(', ').replace(/, (\w+)$/, ' and $1');
  const [first, second] = sheet.keys;
  const out = [
    `Song sheet: ${sheet.title}`,
    `${num(sheet.bpm)} BPM, ${sheet.meter} beats a bar, ${sheet.bars.at(-1)!.bar} bars, ${num(sheet.duration)} s.${first ? ` Key: ${keyName(first)}${first.score - second!.score < SURE_KEY ? '?' : ''} (fit ${first.score.toFixed(2)}; next ${keyName(second!)} ${second!.score.toFixed(2)}).` : ''}`,
    ...(Object.keys(sheet.parts).length > 0 ? [`Read from the stems: ${Object.entries(sheet.parts).map(([p, n]) => `${p} ${n.notes} ${p === 'drums' ? 'hits' : 'notes'}${n.unsure ? ` (${n.unsure} unsure)` : ''}${n.instruments?.length ? ` (${n.instruments.map((t) => `${t.name} ${t.notes}`).join(', ')})` : ''}`).join(', ')}. A program read them and it makes mistakes${sheet.parts.other ? '' : '; other instruments and backing vocals are not here'}.`] : []),
    ...sheet.warnings.map((w) => `! ${w}`),
    '',
    `Columns: ${['bar', 'start in seconds', ...(hasLoud ? ['loud'] : []), ...columns].join(' | ')}`,
    ...(hasLoud ? ['- loud: 0 to 9, the level of the whole mix next to the loudest bar. One digit per bar where a line stands for several.'] : []),
    ...columns.map((c) => `- ${c === 'lyric' && !sheet.lyricPaired ? TIMED_LYRIC : LEGEND[c].replace('{parts}', sources)}`),
    `- Beats count from 1. Notes are moved to the nearest quarter of a beat (a third in a bar of triplets).${fold ? ' "=12" is the same as in bar 12, "same as 9-16" repeats those bars in order.' : ''}`,
  ];

  const printed = new Map<string, number>();
  const row = (from: SheetBar, to: SheetBar, louds: Array<number | null>, rest: string): string => {
    const odd = from.beats !== sheet.meter ? ` (${from.beats} beat${from.beats === 1 ? '' : 's'})` : '';
    return `${range(from.bar, to.bar)}${odd} | ${from.start.toFixed(2)} | ${hasLoud ? `${louds.join('')} | ` : ''}${rest}`;
  };
  for (const s of sheet.sections) {
    const from = shown.findIndex((r) => r.bar.bar >= s.from && r.bar.bar <= s.to);
    if (from === -1) continue;
    let to = from;
    while (to < shown.length && shown[to]!.bar.bar <= s.to) to++;
    const [a, b] = [sheet.bars.find((x) => x.bar === s.from)!, sheet.bars.find((x) => x.bar === s.to)!];
    out.push('', `## ${s.name || 'Bars'}${s.name ? ': bars' : ''} ${range(s.from, s.to)}, ${a.start.toFixed(2)}-${b.end.toFixed(2)} s${s.bpm === null ? '' : `, ${num(s.bpm)} BPM`}${s.key ? `, here more like ${keyName(s.key)}` : ''}`);

    for (let i = from; i < to; ) {
      let [length, source] = [0, 0];
      if (empty[i]) {
        length = 1;
        while (fold && i + length < to && empty[i + length] && shown[i + length]!.bar.beats === shown[i]!.bar.beats) length++;
      } else if (fold) {
        for (let j = 0; j < i; j++) {
          let n = 0;
          while (i + n < to && j + n < i && whole[i + n] === whole[j + n]) n++;
          if (n > length) [length, source] = [n, j];
        }
        // One bar held for several.
        let each = 0;
        while (i + each < to && whole[i + each] === whole[i - 1]) each++;
        if (each > length) [length, source] = [each, -1];
      }
      if (length > 0) {
        const block = shown.slice(i, i + length);
        const text = empty[i] ? 'nothing' : source === -1 ? `same as ${shown[i - 1]!.bar.bar}, each` : `same as ${range(shown[source]!.bar.bar, shown[source + length - 1]!.bar.bar)}`;
        out.push(row(block[0]!.bar, block.at(-1)!.bar, block.map((r) => r.bar.loud), text));
        i += length;
        continue;
      }
      const { bar, cells: own } = shown[i]!;
      const texts = columns.map((c) => {
        const id = `${c} ${bar.beats} ${bar.steps} ${own[c]}`;
        const at = printed.get(id);
        if (fold && at !== undefined && own[c].length >= LONG_CELL) return `=${at}`;
        if (at === undefined) printed.set(id, bar.bar);
        return own[c];
      });
      out.push(row(bar, bar, [bar.loud], texts.join(' | ')));
      i++;
    }
  }
  return `${out.join('\n')}\n`;
}
