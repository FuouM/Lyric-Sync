// The songs of the study: true lines with their starts, what was heard, and where there is voice. Reads saved files only (no model runs but
// Mecari, which turns heard Japanese text into morae).
import * as fs from 'node:fs';
import * as path from 'node:path';
import { parseWav, toMono } from '../../packages/lyricsync/src/audio/audio.ts';
import { draftText, type DraftWord } from '../../packages/lyricsync/src/draft.ts';
import { dictionaryG2P } from '../../packages/lyricsync/src/lyrics/dictionary.ts';
import { kanaMorae } from '../../packages/lyricsync/src/lyrics/kana.ts';
import { loadMecariReader } from '../../packages/lyricsync/src/lyrics/kana-node.ts';
import { approximateEnglishPhonemes } from '../../packages/lyricsync/src/lyrics/phoneme-suggest.ts';
import type { HeardUnit } from './matcher.ts';

export const CACHE = 'K:/REALAI/Lyric-Sync-exp/.cache';
export const HERE = `${CACHE}/pasted`;
export interface SongLine { text: string; units: string[][]; words: string[]; start: number | null }
export interface Song { id: string; group: 'en-tune' | 'en-held' | 'ja'; lines: SongLine[]; heard: HeardUnit[]; heardText: string[]; /** Every reference word in order: its time when it has one, and its number of phones. */ truth: Array<{ at: number | null; phones: number }>; singing(from: number, to: number): number }
const json = (f: string) => JSON.parse(fs.readFileSync(f, 'utf8'));
const g2p = { en: dictionaryG2P('en'), ja: dictionaryG2P('ja') };

export function englishUnits(words: readonly string[]): string[][] {
  return words.map((w) => g2p.en.phonesForWord(w) ?? approximateEnglishPhonemes(w) ?? []);
}
function japaneseUnits(words: Array<{ syllables: string[] }>): string[][] {
  return words.flatMap((w) => w.syllables.map((s) => g2p.ja.phonesForWord(s.replace(/[()]/g, '')) ?? []));
}

/** Seconds of voice up to every 0.1 s: louder than 40 dB under the loudest moment, as src/draft.ts tells silence. Saved per song. */
async function voice(id: string, wav: string): Promise<(from: number, to: number) => number> {
  const file = `${HERE}/voice/${id}.json`;
  if (!fs.existsSync(file)) {
    const { samples, channels, sampleRate } = parseWav(await Bun.file(wav).arrayBuffer());
    const x = toMono(samples, channels);
    const hop = Math.round(sampleRate / 10);
    const level = Array.from({ length: Math.ceil(x.length / hop) }, (_, i) => { let s = 0; const to = Math.min(x.length, (i + 1) * hop); for (let k = i * hop; k < to; k++) s += x[k]! * x[k]!; return Math.sqrt(s / (to - i * hop)); });
    const floor = level.reduce((a, b) => Math.max(a, b), 0) / 100;
    fs.mkdirSync(`${HERE}/voice`, { recursive: true });
    fs.writeFileSync(file, JSON.stringify(level.map((v) => (v > floor ? 1 : 0)).join('')));
  }
  const on: string = json(file);
  const sum = new Float64Array(on.length + 1);
  for (let i = 0; i < on.length; i++) sum[i + 1] = sum[i]! + (on[i] === '1' ? 0.1 : 0);
  const at = (t: number) => sum[Math.max(0, Math.min(on.length, Math.round(t * 10)))]!;
  return (a, b) => at(b) - at(a);
}

/** Heard kanji and kana pieces -> morae with times: Mecari reads each heard line, a word's morae share the time up to the next word. */
async function heardMorae(words: DraftWord[]): Promise<{ units: HeardUnit[]; text: string[] }> {
  const reader = await loadMecariReader();
  const times = words.flatMap((w) => [...w.w].map((ch) => ({ ch, t: w.start })));
  const found: Array<{ t: number; morae: string[] }> = [];
  let at = 0;
  for (const line of draftText(words, 0).split('\n').filter(Boolean)) {
    for (const w of reader.read(line)) {
      const morae = kanaMorae(w.pron).map((m) => m.text);
      const chars = [...w.surface].filter((c) => c.trim() !== '');
      if (chars.length === 0) continue;
      const k = times.findIndex((x, i) => i >= at && x.ch === chars[0]);
      if (k >= 0 && k < at + 8) { at = k + chars.length; if (morae.length > 0) found.push({ t: times[k]!.t, morae }); }
    }
  }
  const units: HeardUnit[] = [], text: string[] = [];
  found.forEach((w, i) => {
    const step = Math.min(0.25, Math.max(0.02, ((found[i + 1]?.t ?? Infinity) - w.t) / w.morae.length));
    w.morae.forEach((m, k) => { units.push({ sounds: m === 'cl' ? ['cl'] : g2p.ja.phonesForWord(m) ?? [m], start: w.t + k * step }); text.push(m); });
  });
  return { units, text };
}

export async function loadSongs(which: 'en' | 'ja' | 'all' = 'all'): Promise<Song[]> {
  const songs: Song[] = [];
  if (which !== 'ja') {
    const ids: string[] = json(`${CACHE}/musdb/songs.json`);
    const saved: Record<string, Array<[string, number]>> = json(`${CACHE}/tiny_test/words.json`);
    for (const [k, id] of ids.entries()) {
      const dir = `${CACHE}/musdb/songs/${id}`;
      const truth: Array<[number, number, number]> = json(`${dir}/truth.json`);
      const timed = new Map(truth.map(([l, w, t]) => [`${l}:${w}`, t - 0.2]));
      const lines = fs.readFileSync(`${dir}/lyrics.txt`, 'utf8').trim().split('\n').map((text, l): SongLine => {
        const words = text.trim().split(/\s+/);
        return { text, words, units: englishUnits(words), start: truth.find((t) => t[0] === l && t[1] === 0)?.[2] ?? null };
      });
      // Labels are 0.2 s late throughout (docs/guided.md, Benchmark).
      for (const l of lines) if (l.start !== null) l.start -= 0.2;
      const app = process.env.APP === '1' && fs.existsSync(`${HERE}/heard/${id}.json`) ? (json(`${HERE}/heard/${id}.json`).words as DraftWord[]).map((w): [string, number] => [w.w, w.start]) : null;
      const heard = (app ?? saved[id]!).filter(([w]) => /[a-z]/i.test(w));
      const units = englishUnits(heard.map(([w]) => w));
      songs.push({ id, group: k % 2 === 0 ? 'en-tune' : 'en-held', lines, heard: heard.map(([, start], i) => ({ sounds: units[i]!, start })), heardText: heard.map(([w]) => w), truth: lines.flatMap((l, i) => l.units.map((u, k) => ({ at: timed.get(`${i}:${k}`) ?? null, phones: u.length }))), singing: await voice(id, `${dir}/vocal.wav`) });
    }
  }
  if (which !== 'en') {
    const app: Record<string, { words: DraftWord[] }> = json(`${CACHE}/ja_app_cpu.json`);
    const all = ['anno/three.json', 'anno/meltdown.json', 'ritsu/ritsu.test.json'].flatMap((m) => json(`${CACHE}/${m}`).songs.map((s: { id: string; workspace: string; calibrated: string; skipLines: number[] }) => ({ ...s, dir: path.dirname(`${CACHE}/${m}`) })));
    for (const s of all) {
      const ws = path.resolve(s.dir, s.workspace);
      const cfg = json(path.join(ws, 'lyricsync.json'));
      if (cfg.language !== 'ja') continue;
      const def: { lines: Array<{ text: string; words: Array<{ w: string; syllables: string[] }> }> } = json(path.join(ws, 'lyrics.def.json'));
      const cal: { lines: Array<{ start: number }> } = json(path.resolve(s.dir, s.calibrated));
      let c = 0;
      const lines = def.lines.map((l, i): SongLine => ({ text: l.text, words: l.words.map((w) => w.w), units: japaneseUnits(l.words), start: s.skipLines.includes(i) ? null : cal.lines[c++]!.start }));
      const words: DraftWord[] = (app[s.id] ?? json(`${HERE}/heard/${s.id}.json`)).words;
      const { units, text } = await heardMorae(words);
      songs.push({ id: s.id, group: 'ja', lines, heard: units, heardText: text, truth: lines.flatMap((l, i) => { const end = lines.slice(i + 1).find((x) => x.start !== null)?.start ?? (l.start ?? 0) + 6; return l.start === null ? [] : l.units.map((u, k) => ({ at: l.start! + (k * Math.min(0.3 * l.units.length, end - l.start!)) / l.units.length, phones: u.length })); }), singing: await voice(s.id, path.resolve(ws, cfg.vocal)) });
    }
  }
  return songs;
}
