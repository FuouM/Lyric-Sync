// The app's Japanese draft (src/draft.ts) of every Japanese song of the manifests, for japanese_error.ts and the line rule. Writes
// { song: { heard (as heard, lines at punctuation), text (the app's romaji), words, truth } }.
// usage: bun research/eval/draft_app_ja.ts <out.json> <training manifest>...
import * as fs from 'node:fs';
import * as path from 'node:path';
import { parseWav, resample, toMono } from '../../packages/lyricsync/src/audio/audio.ts';
import { draftLyrics } from '../../packages/lyricsync/src/draft.ts';
import { isRecord } from '../../packages/lyricsync/src/guards.ts';

function readRecord(file: string): Record<string, unknown> {
  const data: unknown = JSON.parse(fs.readFileSync(file, 'utf8'));
  if (!isRecord(data)) throw new Error(`${file} must hold an object.`);
  return data;
}
function records(data: Record<string, unknown>, key: string): Record<string, unknown>[] {
  const list = data[key];
  if (!Array.isArray(list) || !list.every(isRecord)) throw new Error(`"${key}" must be a list of objects.`);
  return list;
}

const [out, ...manifests] = process.argv.slice(2);
if (out === undefined) throw new Error('usage: draft_app_ja.ts <out.json> <training manifest>...');
const res: Record<string, unknown> = {};
for (const m of manifests) {
  for (const s of records(readRecord(m), 'songs')) {
    const ws = path.resolve(path.dirname(m), String(s.workspace));
    const cfg = readRecord(path.join(ws, 'lyricsync.json'));
    if (cfg.language !== 'ja') continue;
    const { samples, channels, sampleRate } = parseWav(await Bun.file(path.resolve(ws, String(cfg.vocal))).arrayBuffer());
    const mono = toMono(samples, channels);
    const t = performance.now();
    const { text, words } = await draftLyrics(sampleRate === 44100 ? mono : resample(mono, sampleRate, 44100), { language: 'ja' });
    console.log(`${s.id}: ${((performance.now() - t) / 1000).toFixed(1)} s for ${(mono.length / sampleRate).toFixed(0)} s of song, ${words.length} pieces`);
    const truth = records(readRecord(path.join(ws, 'lyrics.def.json')), 'lines').map((l) => l.text).join(' / ');
    res[String(s.id)] = { heard: words.map((w, i) => (w.opensPhrase && i > 0 ? '。' : '') + w.w).join(''), text, words, truth };
  }
}
fs.writeFileSync(out, JSON.stringify(res));
