// The app's lyrics draft (src/draft.ts) on the songs of a training manifest: words wrong or missed and extra, per song. usage: bun research/eval/draft_check.ts <manifest> [<songs>] [cpu]
import * as fs from 'node:fs';
import * as path from 'node:path';
import { loadAudioFile } from '../../packages/lyricsync/src/audio/audio.ts';
import { draftLyrics } from '../../packages/lyricsync/src/draft.ts';
import { readTrainingManifest } from '../../packages/lyricsync/src/train/songs.ts';
const plain = (t: string): string[] => t.toLowerCase().replaceAll('-', ' ').replace(/[^a-z\s]/g, '').split(/\s+/).filter(Boolean);
let wrong = 0, extra = 0, total = 0, lines = 0, real = 0;
for (const s of readTrainingManifest(process.argv[2]!).slice(0, Number(process.argv[3] ?? 99))) {
  const cfg = JSON.parse(fs.readFileSync(path.join(s.workspace, 'lyricsync.json'), 'utf8'));
  if (cfg.language !== 'en') continue;
  const def: { lines: Array<{ words: Array<{ w: string }> }> } = JSON.parse(fs.readFileSync(path.join(s.workspace, 'lyrics.def.json'), 'utf8'));
  const audio = await loadAudioFile(path.resolve(s.workspace, cfg.vocal), 44100);
  const t = performance.now();
  const draft = await draftLyrics(audio);
  const sec = (performance.now() - t) / 1000;
  const a = plain(def.lines.map((l) => l.words.map((w) => w.w).join(' ')).join(' ')), b = plain(draft.text);
  const d = Array.from({ length: a.length + 1 }, (_, i) => Int32Array.from({ length: b.length + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : 0)));
  for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) d[i]![j] = Math.min(d[i - 1]![j]! + 1, d[i]![j - 1]! + 1, d[i - 1]![j - 1]! + (a[i - 1] === b[j - 1] ? 0 : 1));
  let i = a.length, j = b.length, w = 0, x = 0;
  while (i || j) {
    if (i && j && d[i]![j] === d[i - 1]![j - 1]! + (a[i - 1] === b[j - 1] ? 0 : 1)) { w += a[i - 1] === b[j - 1] ? 0 : 1; i--; j--; }
    else if (i && d[i]![j] === d[i - 1]![j]! + 1) { w++; i--; } else { x++; j--; }
  }
  wrong += w; extra += x; total += a.length; real += def.lines.length; lines += draft.text.split('\n').filter(Boolean).length;
  console.log(s.id, `${a.length} words, ${w} wrong or missed, ${x} extra, ${sec.toFixed(1)} s for ${(audio.length / 44100).toFixed(0)} s`);
  if (s.id === 'breaked') console.log(draft.text.split('\n').slice(0, 24).join('\n'));
}
console.log(`all: ${(100 * wrong / total).toFixed(1)}% wrong or missed, ${(100 * extra / total).toFixed(1)}% extra, lines ${lines} / ${real}`);
