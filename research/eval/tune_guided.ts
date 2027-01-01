// Tunes the guided solver's constants for a boundary model. Songs are spread over worker threads that keep their evidence loaded, so one setting
// takes seconds. Sets (mean error in ms, see musdb_bench.ts and ablate_models.ts for the measures):
//   en  mus: MUSDB18 test songs, free, no beats (word starts);  pin: the same songs with lines pinned at both ends (musdb_pinned.ts);
//       ann: the English annotated songs, anchored and free, beat snap on
//   ja  rit: Ritsu test songs, anchored and free, no snap;       ann: the Japanese annotated song
// Constants are chosen on every second MUSDB song and every second Ritsu song ("tune"); the others ("held") are only reported.
// The objective is the mean over the measures of error / baseline error.
// usage: bun research/eval/tune_guided.ts <guide dir name> <en|ja> diag
//        bun research/eval/tune_guided.ts <guide dir name> <en|ja> sweep <key>=<v,v,...> [...]      one constant at a time
//        bun research/eval/tune_guided.ts <guide dir name> <en|ja> try <key>=<v>[,<key>=<v>...] [...]    whole settings
//        bun research/eval/tune_guided.ts <guide dir name> <en|ja> eval <key>=<v>[,<key>=<v>...] [...]   the same with the held-out songs: once, at the end
// Guide dir "app": the boundary evidence of the workspaces. WS=<name>: workspaces <ws>.<name>, prepared by reprepare.ts.
// Keys: GUIDED_DESIGN, GUIDE_SCORING and GLOBAL_ALIGN; noHarmo=1, noSwift=1, noRmvpe=1 take a pitch model's output away, and alt=1 puts
// <PITCH_ALT>/<set>/<song id>.json (alt_pitch.ts) in RMVPE's place. Paths are those of the benchmarks: .cache/musdb, .cache/ritsu/ritsu.test.json, .cache/anno/three.json.
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { isMainThread, parentPort, Worker, workerData } from 'node:worker_threads';
import { boundaryGuide, GUIDE_SCORING, GUIDED_DESIGN, GUIDED_DESIGN_BY_LANG, solveGuided, type BoundaryGuide, type GuideScoring } from '../../packages/lyricsync/src/engine/guided.ts';
import { GLOBAL_ALIGN } from '../../packages/lyricsync/src/engine/global_align.ts';
import { dictionaryG2P } from '../../packages/lyricsync/src/lyrics/dictionary.ts';
import { loadTrainingSongs, readTrainingManifest } from '../../packages/lyricsync/src/train/songs.ts';
import type { ConsensusLine, SongEvidence } from '../../packages/lyricsync/src/types.ts';
import { emptyAnchors, setLineBounds } from '../../packages/lyricsync/src/workspace/anchors.ts';
import { Session } from '../../packages/lyricsync/src/workspace/session.ts';
import { loadGuideExport } from '../boundary/guide.ts';
import oovPhones from './musdb_oov.json' with { type: 'json' };

type Setting = Record<string, number>;
interface Job { set: 'mus' | 'rit' | 'ann'; id: string; tune: boolean }
/** mus: [first phone, solved start - label, s] per word. Others: [anchored, free] mean errors, ms. mass: the guide's mean mass on the first solve. */
interface Result { words?: Array<[string, number]>; pinned?: number[]; pair?: [number, number]; mass: number }

/** Solves one loaded song. old: with the boundary evidence of the shipped model instead of the guide export. */
type Solver = (s: Setting, old: boolean) => Result;

const MUSDB = path.resolve('.cache/musdb');
const NO_BEATS = { beatSnapSec: 0, beatVote: 0, eighthVote: 0, phaseWeight: 0 };
const mean = (xs: number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length;

const EVIDENCE_KEYS = ['noHarmo', 'noSwift', 'noRmvpe', 'alt'];

function split(s: Setting): { design: Setting; scoring: GuideScoring; align: Setting } {
  const scoring: Record<string, number> = { ...GUIDE_SCORING };
  const design: Setting = {};
  const align: Setting = {};
  for (const [k, v] of Object.entries(s)) {
    if (k in GUIDE_SCORING) scoring[k] = v;
    else if (k in GUIDED_DESIGN) design[k] = v;
    else if (k in GLOBAL_ALIGN) align[k] = v;
    else if (!EVIDENCE_KEYS.includes(k)) throw new Error(`unknown constant ${k}`);
  }
  return { design, scoring: scoring as GuideScoring, align };
}

/** The song's evidence under the setting's evidence keys. */
function pitchVariant(e: SongEvidence, job: Job): (s: Setting) => SongEvidence {
  let alt: Pick<SongEvidence, 'f0Hz' | 'rmvpeNotes'> | undefined;
  return (s) => {
    const out = { ...e };
    if (s.noHarmo) out.harmoNotes = [];
    if (s.noSwift) out.swiftNotes = [];
    if (s.noRmvpe) Object.assign(out, { rmvpeNotes: [], f0Hz: [] });
    if (s.alt) {
      if (!alt) {
        const p = JSON.parse(fs.readFileSync(path.join(process.env.PITCH_ALT!, job.set, `${job.id}.json`), 'utf8'));
        alt = { f0Hz: p.f0Hz, rmvpeNotes: p.notes };
      }
      Object.assign(out, alt);
    }
    return out;
  };
}

const END_SEC = 1.2;

/** Records the guide's mass on the boundaries a solve chose (asked one candidate at a time; the first of its two passes). */
function watched(g: BoundaryGuide): { guide: BoundaryGuide; mass: () => number } {
  const seen: number[] = [];
  return {
    guide: {
      candidates: (sk, j) => g.candidates(sk, j),
      score: (sk, j, c) => g.score(sk, j, c),
      mass(sk, j, c) {
        const m = g.mass(sk, j, c);
        if (c.length === 1) seen.push(m[0]!);
        return m;
      },
    },
    mass: () => mean(seen.slice(0, seen.length >> 1)),
  };
}

/** As in ablate_models.ts. */
function syllableError(lines: ConsensusLine[], truth: Array<ConsensusLine | null>): number {
  const calOnly = truth.some((t) => t?.words.some((w) => w.sylCalibrated?.some((c) => !c)));
  const out: number[] = [];
  lines.forEach((line, i) => line.words.forEach((w, j) => (w.syl ?? []).forEach((s, k) => {
    const tw = truth[i]?.words[j];
    if (!tw || (calOnly && !(tw.sylCalibrated?.[k] ?? false))) return;
    const z = tw.syl![k]!;
    const outro = calOnly && i === lines.length - 1 && j === line.words.length - 1 && k === w.syl!.length - 1;
    out.push(1000 * (outro ? Math.abs(s[0] - z[0]) : (Math.abs(s[0] - z[0]) + Math.abs(s[1] - z[1])) / 2));
  })));
  return mean(out);
}

const SUFFIX = process.env.WS ? `.${process.env.WS}` : '';
const manifestOf = (set: 'rit' | 'ann'): string => (set === 'rit' ? `.cache/ritsu/ritsu.test${SUFFIX}.json` : `.cache/anno/three${SUFFIX}.json`);

async function open(job: Job, guideDir: string): Promise<Solver> {
  const model = (e: SongEvidence, workspace: string, old: boolean) => (old || guideDir === 'app' ? e.boundary : loadGuideExport(workspace, guideDir));
  if (job.set === 'mus') {
    const ws = path.join(MUSDB, 'songs', job.id, `ws${SUFFIX}`);
    const session = Session.open(ws);
    const e = await session.loadEvidence();
    const fresh = model(e, ws, false);
    const g2p = dictionaryG2P('en');
    const oov = new Map(Object.entries(oovPhones));
    const truth: Array<[number, number, number]> = JSON.parse(fs.readFileSync(path.join(MUSDB, 'songs', job.id, 'truth.json'), 'utf8'));
    const labels = truth.map(([l, w, start]) => {
      const text = session.definition.lines[l]!.words[w]!.w;
      return { l, w, start, phone: (oov.get(text)?.split(' ') ?? g2p.getPhones(text))?.[0] ?? '' };
    });
    // Pins as in musdb_pinned.ts (run it once first: it writes the offsets and caches the sliced alignments).
    const offsets: Record<string, number> = JSON.parse(fs.readFileSync(path.join(MUSDB, 'phone_offsets.json'), 'utf8'));
    const vowel = new Map(labels.map(({ l, w, start, phone }) => [`${l}:${w}`, start + (offsets[phone] ?? offsets['*']!)]));
    const anchors = emptyAnchors();
    session.definition.lines.forEach((line, l) => {
      const start = vowel.get(`${l}:0`);
      const next = vowel.get(`${l + 1}:0`);
      const last = vowel.get(`${l}:${line.words.length - 1}`);
      if (start === undefined || next === undefined || last === undefined || line.words.length < 2) return;
      const end = Math.min(next, last + END_SEC);
      if (end - last >= 0.1 && last > start) setLineBounds(anchors, session.definition, l, start, end);
    });
    const sliced = await session.alignAnchored(anchors, e, () => {});
    const inner = labels.filter(({ l, w }) => w > 0 && anchors.lines[String(l)] !== undefined);
    const variant = pitchVariant(e, job);
    return (s, old) => {
      const { design, scoring, align } = split(s);
      const boundary = old ? e.boundary : fresh;
      const g = watched(boundaryGuide(boundary, scoring));
      const evidence = { ...variant(s), boundary };
      const { lines } = solveGuided({ evidence, anchors: emptyAnchors(), sliced: {}, guide: g.guide, design: { ...design, ...NO_BEATS }, align });
      const held = solveGuided({ evidence, anchors, sliced, guide: boundaryGuide(boundary, scoring), design: { ...design, ...NO_BEATS }, align }).lines;
      return {
        words: labels.map(({ l, w, start, phone }) => [phone, lines[l]!.words[w]!.syl![0]![0] - start]),
        pinned: inner.map(({ l, w }) => Math.min(1000, 1000 * Math.abs(held[l]!.words[w]!.syl![0]![0] - vowel.get(`${l}:${w}`)!))),
        mass: g.mass(),
      };
    };
  }
  const all: { songs: Array<{ id: string; workspace: string }> } = JSON.parse(fs.readFileSync(manifestOf(job.set), 'utf8'));
  // One song at a time: a manifest beside the original, so its relative paths hold.
  const own = path.join(path.dirname(manifestOf(job.set)), `.tune-${process.pid}-${job.id.replace(/[^\w-]/g, '_')}.json`);
  fs.writeFileSync(own, JSON.stringify({ ...all, songs: all.songs.filter((x) => x.id === job.id) }));
  const song = (await loadTrainingSongs(own))[0]!;
  const ws = readTrainingManifest(own)[0]!.workspace;
  fs.unlinkSync(own);
  const fresh = model(song.evidence, ws, false);
  const variant = pitchVariant(song.evidence, job);
  return (s, old) => {
    const { design, scoring, align } = split(s);
    const boundary = old ? song.evidence.boundary : fresh;
    const evidence = { ...variant(s), boundary };
    const D = job.set === 'rit' ? { ...design, beatSnapSec: 0 } : design;
    const a = watched(boundaryGuide(boundary, scoring));
    const f = watched(boundaryGuide(boundary, scoring));
    const anchored = solveGuided({ evidence, anchors: song.anchors, sliced: song.sliced, guide: a.guide, design: D, align });
    const free = solveGuided({ evidence, anchors: emptyAnchors(), sliced: {}, guide: f.guide, design: D, align });
    return { pair: [syllableError(anchored.lines, song.truth), syllableError(free.lines, song.truth)], mass: f.mass() };
  };
}

if (!isMainThread) {
  const { jobs, guideDir } = workerData as { jobs: Job[]; guideDir: string };
  const solvers = new Map<string, Solver>();
  for (const j of jobs) solvers.set(`${j.set}/${j.id}`, await open(j, guideDir));
  parentPort!.on('message', ({ n, setting, old, tuneOnly }: { n: number; setting: Setting; old: boolean; tuneOnly: boolean }) => {
    const out: Record<string, Result> = {};
    for (const j of jobs) if (j.tune || !tuneOnly) out[`${j.set}/${j.id}`] = solvers.get(`${j.set}/${j.id}`)!(setting, old);
    parentPort!.postMessage({ n, out });
  });
  parentPort!.postMessage({ n: -1, out: {} });
} else {
  const [guideDir, lang, mode, ...rest] = process.argv.slice(2);
  if (!guideDir || (lang !== 'en' && lang !== 'ja') || !['diag', 'sweep', 'try', 'eval'].includes(mode ?? '')) throw new Error('usage: tune_guided.ts <guide dir> en|ja diag | sweep k=v,v ... | try|eval k=v,k=v ...');
  const annotated = (JSON.parse(fs.readFileSync(manifestOf('ann'), 'utf8')) as { songs: Array<{ id: string }> }).songs.map((s) => s.id);
  const japanese = (id: string): boolean => id.startsWith('suika');
  const jobs: Job[] = annotated.filter((id) => japanese(id) === (lang === 'ja')).map((id) => ({ set: 'ann', id, tune: true }));
  if (lang === 'en') (JSON.parse(fs.readFileSync(path.join(MUSDB, 'songs.json'), 'utf8')) as string[]).forEach((id, i) => jobs.push({ set: 'mus', id, tune: i % 2 === 0 }));
  else (JSON.parse(fs.readFileSync(manifestOf('rit'), 'utf8')) as { songs: Array<{ id: string }> }).songs.forEach(({ id }, i) => jobs.push({ set: 'rit', id, tune: i % 2 === 0 }));

  // Tuned and held-out songs are dealt separately, so that both kinds of run keep every worker busy.
  const threads = Math.min(os.cpus().length - 2, jobs.length);
  const share: Job[][] = Array.from({ length: threads }, () => []);
  [...jobs.filter((j) => j.tune), ...jobs.filter((j) => !j.tune)].forEach((j, i) => share[i % threads]!.push(j));
  const waiting = new Map<number, { out: Record<string, Result>; left: number; done: (r: Record<string, Result>) => void }>();
  let ready = 0;
  const started = Promise.withResolvers<void>();
  const workers = share.map((mine) => {
    const w = new Worker(new URL(import.meta.url), { workerData: { jobs: mine, guideDir } });
    w.on('error', (err) => { console.error(err); process.exit(1); });
    w.on('message', ({ n, out }: { n: number; out: Record<string, Result> }) => {
      if (n < 0) {
        if (++ready === threads) started.resolve();
        return;
      }
      const p = waiting.get(n)!;
      Object.assign(p.out, out);
      if (--p.left === 0) p.done(p.out);
    });
    return w;
  });
  await started.promise;
  let count = 0;
  const run = (setting: Setting, old = false, tuneOnly = false): Promise<Record<string, Result>> => {
    const { promise, resolve } = Promise.withResolvers<Record<string, Result>>();
    const n = count++;
    waiting.set(n, { out: {}, left: threads, done: resolve });
    for (const w of workers) w.postMessage({ n, setting, old, tuneOnly });
    return promise;
  };

  // The labels' offset per first phone, from the previous model on the tuning songs (written by musdb_pinned.ts), the same for every setting.
  const before = await run({}, true);
  const offsets: Record<string, number> = lang === 'en' ? JSON.parse(fs.readFileSync(path.join(MUSDB, 'phone_offsets.json'), 'utf8')) : {};
  const wordErrors = (r: Result): number[] => r.words!.map(([p, d]) => Math.min(1000, 1000 * Math.abs(d - (offsets[p] ?? offsets['*']!))));

  function measures(r: Record<string, Result>, tune: boolean): Record<string, number> {
    const of = (set: Job['set']): Result[] => jobs.filter((j) => j.set === set && j.tune === tune).map((j) => r[`${j.set}/${j.id}`]!);
    const out: Record<string, number> = {};
    if (of('mus').length > 0) {
      out.mus = mean(of('mus').flatMap(wordErrors));
      out.pin = mean(of('mus').flatMap((x) => x.pinned!));
    }
    for (const set of ['rit', 'ann'] as const) {
      if (of(set).length === 0) continue;
      out[`${set} anchored`] = mean(of(set).map((x) => x.pair![0]));
      out[`${set} free`] = mean(of(set).map((x) => x.pair![1]));
    }
    return out;
  }
  const base = await run({});
  const baseline = measures(base, true);
  // OUT=<json>: every song's errors at the current constants, to compare two sets of models (compare_runs.ts).
  if (process.env.OUT) {
    fs.writeFileSync(process.env.OUT, JSON.stringify(jobs.map((j) => {
      const r = base[`${j.set}/${j.id}`]!;
      return { set: j.set, id: j.id, tune: j.tune, ...(r.words ? { free: wordErrors(r), pinned: r.pinned } : { anchored: [r.pair![0]], free: [r.pair![1]] }) };
    })));
  }
  const objective = (m: Record<string, number>): number => mean(Object.keys(baseline).map((k) => m[k]! / baseline[k]!));
  const row = (m: Record<string, number>): string => Object.values(m).map((v) => v.toFixed(2)).join(' | ');
  const start = performance.now();
  const parse = (arg: string): Setting => Object.fromEntries(arg.split(',').map((kv) => { const [k, v] = kv.split('='); return [k!, Number(v)]; }));

  if (mode === 'diag') {
    console.log('| song | previous model: mass | new model: mass |\n|---|---|---|');
    for (const j of jobs) console.log(`| ${j.set}/${j.id} | ${before[`${j.set}/${j.id}`]!.mass.toFixed(3)} | ${base[`${j.set}/${j.id}`]!.mass.toFixed(3)} |`);
  } else if (mode === 'sweep') {
    console.log(`| setting | objective | ${Object.keys(baseline).join(' | ')} |\n|---|---|${Object.keys(baseline).map(() => '---|').join('')}`);
    console.log(`| previous model | ${objective(measures(before, true)).toFixed(4)} | ${row(measures(before, true))} |\n| new model | 1.0000 | ${row(baseline)} |`);
    for (const arg of rest) {
      const [key, values] = arg.split('=') as [string, string];
      const now = { noHarmo: 0, noSwift: 0, noRmvpe: 0, alt: 0, ...GLOBAL_ALIGN, ...GUIDE_SCORING, ...GUIDED_DESIGN, ...GUIDED_DESIGN_BY_LANG[lang] }[key as keyof typeof GUIDED_DESIGN];
      for (const v of values.split(',').map(Number)) {
        if (v === now) continue;
        const m = measures(await run({ [key]: v }, false, true), true);
        console.log(`| ${key} ${now} -> ${v} | ${objective(m).toFixed(4)} | ${row(m)} |`);
      }
    }
  } else if (mode === 'try') {
    console.log(`| setting | objective | ${Object.keys(baseline).join(' | ')} |\n|---|---|${Object.keys(baseline).map(() => '---|').join('')}\n| new model | 1.0000 | ${row(baseline)} |`);
    for (const arg of rest) {
      const m = measures(await run(parse(arg), false, true), true);
      console.log(`| ${arg} | ${objective(m).toFixed(4)} | ${row(m)} |`);
    }
  } else {
    const held = measures(base, false);
    console.log(`| setting | objective | ${Object.keys(baseline).join(' | ')} | ${Object.keys(held).map((k) => `held ${k}`).join(' | ')} | held songs better / worse | held pinned better / worse, ms per word (95%) |`);
    console.log(`|---|---|${[...Object.keys(baseline), ...Object.keys(held), '', ''].map(() => '---|').join('')}`);
    const each = (r: Record<string, Result>): number[] => jobs.filter((j) => !j.tune).map((j) => { const x = r[`${j.set}/${j.id}`]!; return x.words ? mean(wordErrors(x)) : mean(x.pair!); });
    /** Pinned words of the held-out songs against the baseline, songs resampled. */
    const pinnedGain = (r: Record<string, Result>): string => {
      const songs = jobs.filter((j) => j.set === 'mus' && !j.tune).map((j) => [r[`mus/${j.id}`]!.pinned!, base[`mus/${j.id}`]!.pinned!] as const).filter(([a]) => a.length >= 10);
      if (songs.length === 0) return '';
      const d = songs.map(([a, b]) => ({ sum: a.reduce((t, x, i) => t + x - b[i]!, 0), n: a.length }));
      let seed = 1;
      const rand = (): number => (seed = (seed * 48271) % 2147483647) / 2147483647;
      const ratio = (xs: typeof d): number => xs.reduce((t, x) => t + x.sum, 0) / xs.reduce((t, x) => t + x.n, 0);
      const boot = Array.from({ length: 4000 }, () => ratio(d.map(() => d[Math.floor(rand() * d.length)]!))).toSorted((a, b) => a - b);
      return `${d.filter((x) => x.sum / x.n < -0.3).length} / ${d.filter((x) => x.sum / x.n > 0.3).length}, ${ratio(d).toFixed(1)} (${boot[100]!.toFixed(1)} to ${boot[3899]!.toFixed(1)})`;
    };
    const print = (name: string, r: Record<string, Result>): void => {
      const d = each(r).map((v, i) => v - each(base)[i]!);
      console.log(`| ${name} | ${objective(measures(r, true)).toFixed(4)} | ${row(measures(r, true))} | ${row(measures(r, false))} | ${d.filter((x) => x < -0.3).length} / ${d.filter((x) => x > 0.3).length} | ${pinnedGain(r)} |`);
    };
    print('previous model', before);
    print('new model', base);
    for (const arg of rest) print(arg, await run(parse(arg)));
  }
  console.log(`${count - 2} settings, ${((performance.now() - start) / 1000 / Math.max(1, count - 2)).toFixed(1)} s each, ${threads} threads`);
  process.exit(0);
}
