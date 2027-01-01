// packages/lyricsync/src/start-window.ts
// Rough line starts (LyricLine.startsIn), as the whole-song aligners use them: free inside the window, a growing cost outside it.
import type { LyricsDefinition, StartWindow } from './types.ts';

/** Seconds that a start at `t` lies outside the window; 0 inside. */
export function startMissSec([from, to]: StartWindow, t: number): number {
  return Math.max(0, from === null ? 0 : from - t, to === null ? 0 : t - to);
}

/** The window of every line by line index, or undefined when the lyrics have none. */
export function startWindowsOf(definition: LyricsDefinition): Array<StartWindow | undefined> | undefined {
  const windows = definition.lines.map((l) => l.startsIn);
  return windows.some((w) => w !== undefined) ? windows : undefined;
}
