// What each evidence model is worth on the annotated songs: solves them with a model's evidence taken out or replaced, guided method, shipped
// constants. Prints anchored / free syllable error in ms.
// usage: bun research/eval/ablate_models.ts <training manifest> [--no-snap] [--alt <name>=<dir>]...   (see evidence_variants.ts)
import { boundaryGuide, solveGuided } from '../../packages/lyricsync/src/engine/guided.ts';
import { loadTrainingSongs, readTrainingManifest } from '../../packages/lyricsync/src/train/songs.ts';
import { emptyAnchors } from '../../packages/lyricsync/src/workspace/anchors.ts';
import type { ConsensusLine } from '../../packages/lyricsync/src/types.ts';
import type { TrainingSong } from '../../packages/lyricsync/src/train/train.ts';
import { evidenceVariants } from './evidence_variants.ts';

/** Syllable errors, ms: mean of the start and end error; only calibrated syllables where a song marks them (its last end does not count). */
function errors(lines: ConsensusLine[], song: TrainingSong): number[] {
  const calOnly = song.truth.some((t) => t?.words.some((w) => w.sylCalibrated?.some((c) => !c)));
  const out: number[] = [];
  lines.forEach((line, i) => line.words.forEach((w, j) => (w.syl ?? []).forEach((s, k) => {
    const tw = song.truth[i]?.words[j];
    if (!tw || (calOnly && !(tw.sylCalibrated?.[k] ?? false))) return;
    const z = tw.syl![k]!;
    const outro = calOnly && i === lines.length - 1 && j === line.words.length - 1 && k === w.syl!.length - 1;
    out.push(1000 * (outro ? Math.abs(s[0] - z[0]) : (Math.abs(s[0] - z[0]) + Math.abs(s[1] - z[1])) / 2));
  })));
  return out;
}

const design = process.argv.includes('--no-snap') ? { beatSnapSec: 0 } : {};
const workspaces = new Map(readTrainingManifest(process.argv[2]!).map((s) => [s.id, s.workspace]));
const songs = await loadTrainingSongs(process.argv[2]!);
const mean = (xs: number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length;
console.log(`| variant | ${songs.map((s) => s.id).join(' | ')} | mean of songs |\n|---|${songs.map(() => '---|').join('')}---|`);
for (const [name, change] of Object.entries(evidenceVariants(process.argv, (id) => workspaces.get(id)!))) {
  const cells: string[] = [];
  const a: number[] = [];
  const f: number[] = [];
  for (const song of songs) {
    const evidence = change(song.evidence, song.id);
    const sliced = evidence.fullCombined === song.evidence.fullCombined ? song.sliced
      : Object.fromEntries(Object.entries(song.sliced).map(([k, v]) => [k, { ...v, combined: v.base }]));
    a.push(mean(errors(solveGuided({ evidence, anchors: song.anchors, sliced, guide: boundaryGuide(evidence.boundary), design }).lines, song)));
    f.push(mean(errors(solveGuided({ evidence, anchors: emptyAnchors(), sliced: {}, guide: boundaryGuide(evidence.boundary), design }).lines, song)));
    cells.push(`${a.at(-1)!.toFixed(1)} / ${f.at(-1)!.toFixed(1)}`);
  }
  console.log(`| ${name} | ${cells.join(' | ')} | ${mean(a).toFixed(1)} / ${mean(f).toFixed(1)} |`);
}
