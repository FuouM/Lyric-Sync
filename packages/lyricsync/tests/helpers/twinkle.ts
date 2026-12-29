// packages/lyricsync/tests/helpers/twinkle.ts
// "Twinkle, Twinkle, Little Star" (tune 1761, words 1806) as a song folder has it after `lyricsync transcribe`: 120 BPM, a pickup beat,
// two bars of drums, then verse, middle and verse again. The chords are known, so the sheet can be checked against them.
import type { CalibrationDoc } from '../../src/calibration-doc.ts';
import type { SheetInput } from '../../src/sheet/index.ts';
import type { DrumHit, PedalSpan, TranscribedNote, VocalNote } from '../../src/transcribe/types.ts';

const BEAT = 0.5;
/** Time of beat `b` (from 0) of bar `bar`; bar 1 is one beat after the start. */
export const time = (bar: number, b = 0): number => (1 + (bar - 1) * 4 + b) * BEAT;

const TRIADS: Record<string, [bass: number, ...keys: number[]]> = { C: [36, 60, 64, 67], F: [41, 60, 65, 69], G: [43, 59, 62, 67] };
const VERSE = { chords: [['C'], ['F', 'C'], ['F', 'C'], ['G', 'C']], tune: [60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60], words: ['Twin-kle twin-kle lit-tle star', 'How I won-der what you are'] };
const MIDDLE = { chords: [['C', 'F'], ['C', 'G'], ['C', 'F'], ['C', 'G']], tune: [67, 67, 65, 65, 64, 64, 62, 67, 67, 65, 65, 64, 64, 62], words: ['Up a-bove the world so high', 'Like a dia-mond in the sky'] };

export function twinkle(): SheetInput {
  const vocal: VocalNote[] = [];
  const piano: TranscribedNote[] = [];
  const pedals: PedalSpan[] = [];
  const bass: TranscribedNote[] = [];
  const hits: DrumHit[] = [];
  const lines: CalibrationDoc['lines'] = [];

  [VERSE, MIDDLE, VERSE].forEach((part, p) => {
    const first = 3 + p * 4;
    part.words.forEach((text, half) => {
      const i = lines.length;
      let k = 0;
      const words = text.split(' ').map((w, word) => {
        const syl = w.split('-').map((sung, syllable): [number, number] => {
          const [start, end] = [time(first + half * 2, k), time(first + half * 2, k === 6 ? 8 : k + 1)];
          vocal.push({ line: i, word, syllable, text: sung, start, end, pitch: part.tune[half * 7 + k]!, velocity: 0.8, confidence: 0.95 });
          k++;
          return [start, end];
        });
        return { w: w.replaceAll('-', ''), start: syl[0]![0], end: syl.at(-1)![1], syl, sylText: w.split('-') };
      });
      lines.push({ i, text: text.replaceAll('-', ''), start: words[0]!.start, end: words.at(-1)!.end, words });
    });
    part.chords.forEach((names, b) => {
      const beats = 4 / names.length;
      names.forEach((name, n) => {
        const [low, ...keys] = TRIADS[name]!;
        const at = n * beats;
        bass.push({ start: time(first + b, at), end: time(first + b, at + beats), pitch: low, velocity: 0.9 });
        // A broken chord held by the pedal.
        keys.forEach((pitch, j) => piano.push({ start: time(first + b, at + j * 0.5), end: time(first + b, at + j * 0.5 + 0.4), pitch, velocity: 0.6 }));
        pedals.push({ pedal: 'sustain', start: time(first + b, at + 0.1), end: time(first + b, at + beats - 0.1) });
      });
    });
  });
  for (let bar = 1; bar <= 14; bar++) {
    for (const [b, drum] of [[0, 'kick'], [0.5, 'hat'], [1, 'snare'], [1.5, 'hat'], [2, 'kick'], [2.5, 'kick'], [3, 'snare'], [3.5, 'hat']] as const) hits.push({ time: time(bar, b), drum, velocity: 0.8 });
    if (bar === 3 || bar === 11) hits.push({ time: time(bar), drum: 'crash', velocity: 0.8 });
  }

  const beats = Array.from({ length: 58 }, (_, k) => k * BEAT);
  const duration = time(15);
  const rms = Array.from({ length: Math.round(duration * 100) }, (_, f) => (f / 100 < time(3) ? 0.3 : f / 100 < time(11) ? 0.6 : 0.9));
  return {
    title: 'twinkle',
    timing: { beats, downbeats: beats.filter((_, k) => k % 4 === 1), bpm: 120, duration },
    transcription: {
      v: 1,
      parts: {
        vocal: { source: ['v.wav'], method: 'rmvpe, one note per syllable', notes: vocal },
        piano: { source: ['p.wav'], method: 'transkun 2.0', notes: piano, pedals },
        bass: { source: ['b.wav'], method: 'tsumugi bass_v2', notes: bass },
        drums: { source: ['d.wav'], method: 'band levels', hits },
      },
    },
    lyrics: { lines, sections: [['Intro', 0, 3], ['Verse 1', 3, 7], ['Middle', 7, 11], ['Verse 2', 11, 15]].map(([name, a, b]) => ({ id: String(name), name: String(name), start: a === 0 ? 0 : time(a as number), end: time(b as number) })) },
    features: { v: 1, fps: 100, envelopes: { rms, low: rms, mid: rms, high: rms }, onsets: {} },
  };
}
