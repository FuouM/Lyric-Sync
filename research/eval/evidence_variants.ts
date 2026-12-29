// A song's evidence with a model taken out (as if it had never run) or replaced. Used by ablate_models.ts and musdb_bench.ts.
import * as fs from 'node:fs';
import * as path from 'node:path';
import type { ConsensusNote, SongEvidence } from '../../packages/lyricsync/src/types.ts';
import { loadGuideExport } from '../boundary/guide.ts';

export type Variant = (e: SongEvidence, id: string) => SongEvidence;

const noHarmo: Variant = (e) => ({ ...e, harmoNotes: [] });
const noSwift: Variant = (e) => ({ ...e, swiftNotes: [] });
// English solves need a combined alignment: the base one stands in for it, so it adds no second opinion.
const noCombined: Variant = (e) => ({ ...e, edgeSets: [e.edgeSets[0]!, []], fullCombined: e.fullBase });

/**
 * argv: "--alt <name>=<dir>" adds variants where <dir>/<song id>.json ({ f0Hz, notes }, written by alt_pitch.ts) stands in for RMVPE.
 * "--guide <dir>" (repeatable) compares boundary models instead: <workspace>/<dir> (export_guide.py) stands in for the shipped one.
 */
export function evidenceVariants(argv: string[], workspace: (id: string) => string): Record<string, Variant> {
  const guides = argv.flatMap((a, i) => (a === '--guide' ? [argv[i + 1]!] : []));
  if (guides.length > 0) {
    return Object.fromEntries([['shipped', (e) => e], ...guides.map((dir): [string, Variant] => [dir, (e, id) => ({ ...e, boundary: loadGuideExport(workspace(id), dir) })])]);
  }
  const variants: Record<string, Variant> = {
    shipped: (e) => e,
    'no swift-f0': noSwift,
    'no harmof0': noHarmo,
    'no harmof0, swift-f0': (e, id) => noSwift(noHarmo(e, id), id),
    'no hubert combined': noCombined,
    'no harmof0, swift-f0, combined': (e, id) => noCombined(noSwift(noHarmo(e, id), id), id),
    'swift-f0 notes for rmvpe+harmof0': (e) => ({ ...e, harmoNotes: [], rmvpeNotes: e.swiftNotes }),
  };
  argv.forEach((a, i) => {
    if (a !== '--alt') return;
    const [name, dir] = argv[i + 1]!.split('=');
    if (!name || !dir) throw new Error('--alt needs <name>=<dir>');
    const swap: Variant = (e, id) => {
      const p: { f0Hz: number[]; notes: ConsensusNote[] } = JSON.parse(fs.readFileSync(path.join(dir, `${id}.json`), 'utf8'));
      return { ...e, f0Hz: p.f0Hz, rmvpeNotes: p.notes };
    };
    variants[`${name} for rmvpe`] = swap;
    variants[`${name} for rmvpe, no harmof0, swift-f0`] = (e, id) => noSwift(noHarmo(swap(e, id), id), id);
  });
  return variants;
}
