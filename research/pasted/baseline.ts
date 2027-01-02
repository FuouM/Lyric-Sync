// The plain way, for comparison: the longest common subsequence of the words by spelling (matchInOrder of web/server/syllables.ts). A line with a
// matched word gets a window of 2 s around its first one; 8 or more heard words in a row (Japanese: 20 morae) without a match are missing singing; a line
// without a match is not sung.
import { matchInOrder } from '../../packages/lyricsync/web/server/syllables.ts';
import type { Song, SongLine } from './lib.ts';
import type { Matching } from './matcher.ts';

const plain = (w: string) => w.toLowerCase().replace(/[^\p{L}\p{N}]/gu, '');
export function plainMatch(song: Song, lines: readonly SongLine[]): Matching {
  const ja = song.group === 'ja';
  const words = lines.flatMap((l, k) => (ja ? l.units.map((u) => ({ w: u.join(' '), k })) : l.words.map((w) => ({ w: plain(w), k }))));
  const heard = ja ? song.heard.map((h) => h.sounds.join(' ')) : song.heardText.map(plain);
  const to = matchInOrder(words.map((x) => x.w), heard, (a, b) => a === b);
  const out: Matching = { lines: lines.map(() => ({ window: null, start: null, confidence: 0, heard: 0 })), missing: [], unsung: [] };
  to.forEach((j, i) => {
    const line = out.lines[words[i]!.k]!;
    if (j === null) return;
    line.heard = 1;
    if (line.window === null) line.window = [song.heard[j]!.start - 2, song.heard[j]!.start + 2];
  });
  out.lines.forEach((l, k) => { if (l.heard === 0) out.unsung.push({ from: k, to: k + 1, room: 0 }); });
  const used = [-1, ...to.filter((j): j is number => j !== null), heard.length];
  for (let k = 1; k < used.length; k++) {
    const from = used[k - 1]! + 1, end = used[k]!;
    if (end - from < (ja ? 20 : 8)) continue;
    const i = to.indexOf(used[k]!);
    out.missing.push({ from, to: end, start: song.heard[from]!.start, end: song.heard[end - 1]!.start, beforeLine: i < 0 ? lines.length : words[i]!.k, repeats: null, text: [{ source: 'heard', from, to: end }] });
  }
  return out;
}
