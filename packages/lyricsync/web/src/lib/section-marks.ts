// packages/lyricsync/web/src/lib/section-marks.ts
// The rough start times on the [Section] headers of the lyrics text ("[Chorus] @ 0:48"). The text holds them, so they are saved, undone
// and restored with it; the player above the editor shows them on the waveform and edits them there.
import { formatSectionTime, scanLyricsText } from "../../../src/lyrics/scan.ts";

export interface SectionMark {
  name: string;
  /** 0-based line of the header in the text. */
  lineNo: number;
  /** Null while the section is not marked. */
  at: number | null;
}

/** Marks are whole seconds, and two sections never share one. */
const MIN_GAP_SEC = 1;

export function sectionMarks(text: string): SectionMark[] {
  return scanLyricsText(text).flatMap((l) => (l.kind === "section" ? [{ name: l.name, lineNo: l.lineNo, at: l.at ?? null }] : []));
}

/** The text with the header on line `lineNo` marked at `at`, or with its mark removed (null). Other lines stay as they are. */
export function withSectionMark(text: string, lineNo: number, at: number | null): string {
  const l = scanLyricsText(text)[lineNo];
  if (l?.kind !== "section") return text;
  return `${text.slice(0, l.from)}[${l.name}]${at === null ? "" : ` @ ${formatSectionTime(at)}`}${text.slice(l.to)}`;
}

/** Between which times section `k` can be marked: after the marks before it, before those after it. */
export function markRange(marks: readonly SectionMark[], k: number, songEnd: number): [number, number] {
  let from = 0;
  let to = songEnd;
  marks.forEach((m, i) => {
    if (m.at === null) return;
    if (i < k) from = Math.max(from, m.at + MIN_GAP_SEC);
    if (i > k) to = Math.min(to, m.at - MIN_GAP_SEC);
  });
  return [from, to];
}

/**
 * The section that "mark here" marks at time `t`: the one the cursor is in when it has no mark yet, otherwise the next one without a
 * mark after the sections already marked before `t`. So one can listen through and press the key at every new section. Null when none fits.
 */
export function sectionToMark(marks: readonly SectionMark[], t: number, cursorLine: number | null): number | null {
  const fits = (k: number) => {
    const [from, to] = markRange(marks, k, Infinity);
    return marks[k]!.at === null && Math.round(t) >= from && Math.round(t) <= to;
  };
  const atCursor = cursorLine === null ? -1 : marks.findLastIndex((m) => m.lineNo <= cursorLine);
  if (atCursor >= 0 && fits(atCursor)) return atCursor;
  const next = marks.findIndex((_, k) => fits(k));
  return next < 0 ? null : next;
}
