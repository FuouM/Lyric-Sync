// packages/lyricsync/web/src/components/wizard/LyricsFindings.tsx
// Side-panel parts of the lyrics editor: what "Compare with vocal" found, and what "Clean Up" changed.
import { For, Show } from "solid-js";
import type { CleanupChange } from "../../../../src/lyrics/cleanup.ts";
import type { Comparison, MissingSinging } from "../../../../src/lyrics/compare.ts";
import { formatSectionTime } from "../../../../src/lyrics/scan.ts";

const plural = (n: number, what: string) => `${n} ${what}${n === 1 ? "" : "s"}`;

export interface ComparePanelProps {
  result: Comparison;
  /** The text has changed since: the offsets of `result` no longer fit it. */
  stale: boolean;
  /** 0-based text line of each lyric line. */
  lineNos: number[];
  onPlay: ((at: number) => void) | undefined;
  onInsert: (m: MissingSinging) => void;
  onCommentOut: (from: number, to: number) => void;
  onGoTo: (lineNo: number) => void;
}

export function ComparePanel(props: ComparePanelProps) {
  /** Lyric lines [from, to) by their numbers in the editor. */
  const named = (from: number, to: number) => {
    const [a, b] = [props.lineNos[from]! + 1, props.lineNos[to - 1]! + 1];
    return a === b ? `line ${a}` : `lines ${a}–${b}`;
  };
  return (
    <>
      <header class="daw-section-title">Compared with the vocal</header>
      <p class="daw-wizard-note">
        <b>{props.result.placed} of {plural(props.result.lines, "line")}</b> found in the vocal. The build uses roughly where they start; your text stays as it is.
      </p>
      <Show when={props.result.unclear}>
        <p class="daw-wizard-note">Little of these lyrics was heard: the singing is hard to make out, or they belong to another song.</p>
      </Show>
      <Show when={!props.result.unclear && props.result.missing.length === 0 && props.result.unsung.length === 0}>
        <p class="daw-wizard-note">No singing seems to be missing from the lyrics.</p>
      </Show>

      <For each={props.result.missing}>
        {(m) => (
          <div class="daw-dict-row">
            <div class="daw-finding-head">
              <i class="bi bi-plus-circle" /> Missing, {formatSectionTime(m.start)}–{formatSectionTime(m.end)}
            </div>
            <div class="daw-wizard-note">
              {m.repeats ? `Sings ${named(m.repeats.from, m.repeats.to)} again${m.asHeard ? ", with some words as heard. Correct those" : ""}:` : "Singing that is not in the lyrics, as heard. Correct it after you insert it:"}
            </div>
            <pre class="daw-finding-text">{m.text}</pre>
            <div class="daw-finding-actions">
              <Show when={props.onPlay}>
                {(play) => (
                  <button class="win-button ds-btn-sm" title="Listen to it" onClick={() => play()(Math.max(0, m.start - 0.5))}>
                    <i class="bi bi-play-fill" /> Play
                  </button>
                )}
              </Show>
              <button class="win-button ds-btn-sm" disabled={props.stale} title="Add these lines where they are sung (Ctrl+Z undoes it)" onClick={() => props.onInsert(m)}>
                <i class="bi bi-plus-lg" /> Insert
              </button>
            </div>
          </div>
        )}
      </For>

      <For each={props.result.unsung}>
        {(u) => (
          <div class="daw-dict-row">
            <div class="daw-finding-head">
              <i class="bi bi-question-circle" /> Perhaps not sung: {named(u.from, u.to)}
            </div>
            <div class="daw-finding-actions">
              <button class="win-button ds-btn-sm" disabled={props.stale} onClick={() => props.onGoTo(props.lineNos[u.from]!)}>
                Show
              </button>
              <button class="win-button ds-btn-sm" disabled={props.stale} title="Keep the lines as # comments, which are not timed (Ctrl+Z undoes it)" onClick={() => props.onCommentOut(u.from, u.to)}>
                <i class="bi bi-hash" /> Comment out
              </button>
            </div>
          </div>
        )}
      </For>
    </>
  );
}

export function CleanupPanel(props: { changes: CleanupChange[]; onGoTo: (lineNo: number) => void }) {
  return (
    <>
      <header class="daw-section-title">Cleaned up</header>
      <p class="daw-wizard-note">{plural(props.changes.length, "change")}. Ctrl+Z undoes them all.</p>
      <For each={props.changes}>
        {(c) => (
          <div class="daw-dict-row daw-finding-link" title="Go to this line" onClick={() => props.onGoTo(c.lineNo)}>
            <div class="daw-finding-before">{c.before}</div>
            <code>{c.after.length === 0 ? "removed" : c.after.length === 1 ? c.after[0] : `${c.after.filter((l) => l !== "").length} lines`}</code>
            <span class="daw-muted">{c.why}</span>
          </div>
        )}
      </For>
    </>
  );
}
