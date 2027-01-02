// Saves what "Draft from vocal" (src/draft.ts) hears, one file per song. A saved song is never heard again.
// usage: bun hear.ts <song id>...
import * as fs from 'node:fs';
import * as path from 'node:path';
import { parseWav, resample, toMono } from '../../packages/lyricsync/src/audio/audio.ts';
import { draftLyrics } from '../../packages/lyricsync/src/draft.ts';

const cache = 'K:/REALAI/Lyric-Sync-exp/.cache';
const ids: string[] = JSON.parse(fs.readFileSync(`${cache}/musdb/songs.json`, 'utf8'));
const meltdown = path.resolve(`${cache}/anno/meltdown`, JSON.parse(fs.readFileSync(`${cache}/anno/meltdown/lyricsync.json`, 'utf8')).vocal);
const jobs = [...ids.map((id) => ({ id, language: 'en' as const, wav: `${cache}/musdb/songs/${id}/vocal.wav` })), { id: 'meltdown', language: 'ja' as const, wav: meltdown }];
const wanted = process.argv.slice(2);
for (const j of jobs) {
  const out = `${cache}/pasted/heard/${j.id}.json`;
  if (fs.existsSync(out) || !wanted.includes(j.id)) continue;
  const { samples, channels, sampleRate } = parseWav(await Bun.file(j.wav).arrayBuffer());
  const mono = toMono(samples, channels);
  const t = performance.now();
  const d = await draftLyrics(sampleRate === 44100 ? mono : resample(mono, sampleRate, 44100), { language: j.language });
  const seconds = (performance.now() - t) / 1000;
  fs.writeFileSync(out, JSON.stringify({ ...d, seconds, songSec: mono.length / sampleRate }));
  console.log(`${j.id}: ${seconds.toFixed(1)} s for ${(mono.length / sampleRate).toFixed(0)} s, ${d.words.length} words`);
}
