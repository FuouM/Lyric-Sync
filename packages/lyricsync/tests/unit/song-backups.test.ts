// packages/lyricsync/tests/unit/song-backups.test.ts
import { afterEach, describe, expect, test } from 'bun:test';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { BACKUP_DIR, snapshotsToPrune } from '../../src/backup-policy.ts';
import { backupSongFiles } from '../../src/song-backups.ts';
import { refitTempoMap } from '../../web/server/beats.ts';
import { writeProjectFile } from '../../web/server/project-files.ts';

let dir = '';
afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));

describe('song backups', () => {
  test('a snapshot keeps the files, and the lyrics they belong to, as they were before the operation, also when it writes twice', () => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'lyricsync-backup-'));
    const cal = path.join(dir, 'user_input', 'lyrics.calibrated.json');
    fs.mkdirSync(path.dirname(cal), { recursive: true });
    fs.writeFileSync(cal, 'before');
    fs.writeFileSync(path.join(dir, 'user_input', 'lyrics.txt'), 'old lyrics');

    const at = new Date('2026-11-15T09:17:02.400Z');
    const snap = backupSongFiles(dir, ['user_input/lyrics.calibrated.json'], 'save', at)!;
    fs.writeFileSync(path.join(dir, 'user_input', 'lyrics.txt'), 'new lyrics');
    fs.writeFileSync(cal, 'first write');
    expect(backupSongFiles(dir, ['user_input/lyrics.calibrated.json'], 'save', new Date('2026-11-15T09:17:02.900Z'))).toBeNull();
    fs.writeFileSync(cal, 'second write');

    expect(path.basename(snap)).toBe('2026-11-15T09-17-02Z_save');
    expect(fs.readFileSync(path.join(snap, 'user_input', 'lyrics.calibrated.json'), 'utf8')).toBe('before');
    expect(fs.readFileSync(path.join(snap, 'user_input', 'lyrics.txt'), 'utf8')).toBe('old lyrics');
    expect(fs.existsSync(path.join(snap, 'user_input', 'lyrics.sync.json'))).toBe(false);
    expect(fs.readdirSync(path.join(dir, BACKUP_DIR))).toEqual([path.basename(snap)]);
    expect(backupSongFiles(dir, ['user_input/missing.json'], 'save')).toBeNull();
  });

  test('a save that changes nothing writes no file and makes no backup', () => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'lyricsync-backup-'));
    const cal = path.join(dir, 'user_input', 'lyrics.calibrated.json');
    const save = (text: string) => writeProjectFile(dir, dir, 'user_input/lyrics.calibrated.json', Buffer.from(text));
    fs.mkdirSync(path.dirname(cal), { recursive: true });
    save('same');
    fs.utimesSync(cal, 1000, 1000);
    expect(save('same').mtimeMs).toBe(1_000_000);
    expect(fs.existsSync(path.join(dir, BACKUP_DIR))).toBe(false);
    expect(save('other').mtimeMs).toBeGreaterThan(1_000_000);
    expect(fs.readdirSync(path.join(dir, BACKUP_DIR))).toHaveLength(1);
  });

  test('the same tempo map again leaves prompt.yaml and the beats alone', async () => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'lyricsync-backup-'));
    fs.mkdirSync(path.join(dir, 'user_input'));
    // One second of silence: 8000 Hz, 16 bit, mono.
    const wav = Buffer.alloc(44 + 16000);
    wav.write('RIFF', 0);
    wav.writeUInt32LE(36 + 16000, 4);
    wav.write('WAVEfmt ', 8);
    wav.writeUInt32LE(16, 16);
    wav.writeUInt16LE(1, 20);
    wav.writeUInt16LE(1, 22);
    wav.writeUInt32LE(8000, 24);
    wav.writeUInt32LE(16000, 28);
    wav.writeUInt16LE(2, 32);
    wav.writeUInt16LE(16, 34);
    wav.write('data', 36);
    wav.writeUInt32LE(16000, 40);
    fs.writeFileSync(path.join(dir, 'user_input', 'mix.wav'), wav);
    const prompt = path.join(dir, 'user_input', 'prompt.yaml');
    fs.writeFileSync(prompt, 'nearest_bpm: 120\ngrid: fixed\nfirst_downbeat_s: 0\nfiles:\n  song: mix.wav\n  lyrics: lyrics.txt\n  stems:\n    folder: stems\n    vocal: v.wav\n');
    const timing = path.join(dir, 'generated', 'timing.ai.json');
    const apply = (nearestBpm: number) => refitTempoMap(dir, dir, { nearestBpm, tempoChanges: [], beatPins: [], grid: 'fixed' }, null);
    await apply(120);
    for (const file of [prompt, timing]) fs.utimesSync(file, 1000, 1000);
    await apply(120);
    expect([prompt, timing].map((file) => fs.statSync(file).mtimeMs)).toEqual([1_000_000, 1_000_000]);
    expect(fs.existsSync(path.join(dir, BACKUP_DIR))).toBe(false);
    await apply(90);
    expect(fs.readFileSync(prompt, 'utf8')).toContain('nearest_bpm: 90');
    expect(fs.readdirSync(path.join(dir, BACKUP_DIR))).toHaveLength(1);
  });

  test('pruning drops the oldest snapshots and ignores other folders', () => {
    const names = ['2026-11-15T09-00-02Z_save', 'notes', '2026-11-14T23-59-59Z_retime', '2026-11-15T09-00-01Z_save'];
    expect(snapshotsToPrune(names, 2)).toEqual(['2026-11-14T23-59-59Z_retime']);
    expect(snapshotsToPrune(names, 5)).toEqual([]);
  });
});
