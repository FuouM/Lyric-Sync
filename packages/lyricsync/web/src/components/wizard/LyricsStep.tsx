// packages/lyricsync/web/src/components/wizard/LyricsStep.tsx
// Lyrics entry for the new-song wizard: a full-featured CodeMirror 6 text editor that highlights
// section headers, syllable separators, unknown dictionary words, and issues directly in the text,
// alongside syllable autocompletion, quick edit tools (copy/select all, clear, split word), and a dictionary panel.
import { createEffect, createMemo, createSignal, For, onCleanup, onMount, Show } from "solid-js";
import { Compartment, EditorState, RangeSetBuilder, StateEffect, StateField } from "@codemirror/state";
import {
  Decoration,
  EditorView,
  highlightActiveLine,
  highlightActiveLineGutter,
  keymap,
  lineNumbers,
  hoverTooltip,
  type DecorationSet,
} from "@codemirror/view";
import { defaultKeymap, history, historyKeymap, indentWithTab } from "@codemirror/commands";
import {
  acceptCompletion,
  autocompletion,
  closeCompletion,
  completionKeymap,
  completionStatus,
  type CompletionContext,
  type CompletionResult,
} from "@codemirror/autocomplete";
import { isRecord } from "../../../../src/guards.ts";
import { stripPunctuation } from "../../../../src/lyrics/clean.ts";
import { cleanPastedLyrics, type CleanupChange } from "../../../../src/lyrics/cleanup.ts";
import type { Comparison, HeardSong, MissingSinging } from "../../../../src/lyrics/compare.ts";
import { applyPattern, findRepeatSuggestions, type RepeatSuggestion, type RepeatTarget } from "../../../../src/lyrics/repeats.ts";
import { formatSectionTime, scanLyricLines, scanLyricsText } from "../../../../src/lyrics/scan.ts";
import { hasJapaneseScript, type KanaLineChange } from "../../../../src/lyrics/kana.ts";
import { CleanupPanel, ComparePanel } from "./LyricsFindings";

export interface LyricsIssue {
  line: number;
  word: string;
  message: string;
  unknown: boolean;
}

export interface LyricsCheck {
  ok: boolean;
  issues: LyricsIssue[];
  lines: number;
  syllables: number;
  sections: Array<{ name: string; lines: number; at?: number }>;
  autoSplit: Array<{ line: number; word: string; syllables: string[] }>;
  error?: string;
}

export type Pronunciations = Record<string, string[]>;

export interface LyricsStepProps {
  text: string;
  language?: "en" | "ja";
  initialLine?: number | null;
  onText: (text: string) => void;
  /** The text cursor moved to this line (0-based). */
  onCursorLine?: (lineNo: number) => void;
  check: LyricsCheck | null;
  checking: boolean;
  pronunciations: Pronunciations;
  /** Resolves `input` ("sounds like" words or phones) and stores it for `word`; returns an error message or null. */
  onAddPronunciation: (word: string, input: string) => Promise<string | null>;
  onRemovePronunciation: (key: string) => void;
  /** Hears the words of the vocal stem (once: later calls answer at once). Null while no vocal stem is chosen; left out, there is no button. */
  onHear?: (() => Promise<HeardVocal>) | null;
  /** Plays the song from `at` seconds. */
  onPlay?: (at: number) => void;
}

/** What was heard in the vocal stem: as a first draft of the lyrics, and for comparing with lyrics. */
export interface HeardVocal {
  text: string;
  heard: HeardSong;
}
/** Same key the server uses (pronunciationKey): lowercase, surrounding punctuation trimmed. */
export const pronunciationKey = (word: string) => stripPunctuation(word.toLowerCase());

const PLACEHOLDER = `[Verse 1]
one sung line per line, in order
split syllables yourself with bars: re|con|cil|i|a|tion
(oh) in parentheses marks a backing-vocal word
# comment lines and blank lines are ignored`;

interface LyricsMeta {
  issuesByLine: Map<number, Map<string, LyricsIssue>>;
  pronunciations: Pronunciations;
  hoveredAutoSplit: { line: number; word: string } | null;
  /** Japanese: "+" joins two syllables into one shown unit (ko+n), so it is marked apart from "|". */
  language: "en" | "ja";
  /** The parser's auto-split words: a suggestion that would change nothing is not offered. */
  autoSplit: Array<{ line: number; word: string; syllables: string[] }>;
  /** The word whose chip in the side panel is hovered. */
  hoveredRepeat: string | null;
}

const COMPARE_DELAY_MS = 500;

function isComparison(v: unknown): v is Comparison {
  return isRecord(v) && typeof v.lines === "number" && typeof v.placed === "number" && typeof v.unclear === "boolean" && Array.isArray(v.missing) && Array.isArray(v.unsung);
}

const setLyricsMeta = StateEffect.define<LyricsMeta>();

function buildDecorations(state: EditorState, meta: LyricsMeta): DecorationSet {
  const builder = new RangeSetBuilder<Decoration>();
  const docText = state.doc.toString();
  const repeatAt = new Map<number, string>();
  for (const r of findRepeatSuggestions(docText, meta.language, meta.autoSplit)) for (const t of r.targets) repeatAt.set(t.tokenFrom, r.word);
  const lineClass = { pron: "daw-cm-pron-line", comment: "daw-cm-comment-line", section: "daw-cm-section-line" } as const;

  for (const l of scanLyricsText(docText)) {
    if (l.kind === "blank") continue;
    if (l.kind !== "lyric") {
      builder.add(l.from, l.from, Decoration.line({ class: lineClass[l.kind] }));
      continue;
    }
    const lineIssues = meta.issuesByLine.get(l.index);

    for (const tok of l.tokens) {
      const tokStart = tok.from;
      const wordPart = tok.word;
      const phonesPart = tok.phones === null ? null : `{${tok.phones}}`;
      const phonesStart = tok.phonesFrom;

      const sepGlobal = meta.language === "ja" ? /[|+]/g : /\|/g;
      const seps = wordPart.match(sepGlobal) ?? [];
      const cleanWord = wordPart.replace(sepGlobal, "");
      const issue = lineIssues?.get(cleanWord);
      const custom = !issue && (phonesPart !== null || meta.pronunciations[pronunciationKey(cleanWord)] !== undefined);

      let wordClass = "";
      const isAutoSplitHovered =
        meta.hoveredAutoSplit !== null &&
        l.index === meta.hoveredAutoSplit.line &&
        cleanWord.toLowerCase() === meta.hoveredAutoSplit.word.toLowerCase();

      if (isAutoSplitHovered) {
        wordClass = "daw-cm-hovered-autofix";
      } else if (issue?.unknown === true) {
        wordClass = "daw-cm-unknown";
      } else if (issue !== undefined && !issue.unknown) {
        wordClass = "daw-cm-issue";
      } else if (custom) {
        wordClass = "daw-cm-custom";
      }
      const repeat = repeatAt.get(tokStart);
      if (repeat !== undefined) wordClass = [wordClass, "daw-cm-repeat", meta.hoveredRepeat === repeat ? "daw-cm-repeat-hovered" : ""].filter(Boolean).join(" ");
      const wordParts = seps.length > 0 ? wordPart.split(meta.language === "ja" ? /[|+]/ : "|") : null;
      const innerPhones = phonesPart && phonesPart.startsWith("{") && phonesPart.endsWith("}") ? phonesPart.slice(1, -1) : null;
      const phoneChunks = innerPhones && innerPhones.includes("|") ? innerPhones.split("|") : null;
      const linked = wordParts !== null && phoneChunks !== null && wordParts.length === phoneChunks.length;

      if (wordParts) {
        let cur = tokStart;
        for (let pi = 0; pi < wordParts.length; pi++) {
          const part = wordParts[pi]!;
          const linkId = linked ? `syl_${tokStart}_${pi}` : undefined;
          if (part.length > 0) {
            const cls = [wordClass, linked ? "daw-cm-syl" : "", seps[pi - 1] === "+" || seps[pi] === "+" ? "daw-cm-joined" : ""].filter(Boolean).join(" ");
            builder.add(
              cur,
              cur + part.length,
              Decoration.mark({ class: cls.trim(), attributes: linkId ? { "data-syl-link": linkId } : undefined })
            );
            cur += part.length;
          }
          if (pi < wordParts.length - 1) {
            builder.add(cur, cur + 1, Decoration.mark({ class: seps[pi] === "+" ? "daw-cm-join" : "daw-cm-pipe" }));
            cur += 1;
          }
        }
      } else if (wordClass) {
        builder.add(tokStart, tokStart + wordPart.length, Decoration.mark({ class: wordClass }));
      }

      if (phonesPart !== null) {
        if (linked && phoneChunks) {
          let pCur = phonesStart;
          builder.add(pCur, pCur + 1, Decoration.mark({ class: "daw-cm-inline-brace" }));
          pCur += 1;

          for (let ci = 0; ci < phoneChunks.length; ci++) {
            const chunk = phoneChunks[ci]!;
            const linkId = `syl_${tokStart}_${ci}`;
            if (chunk.length > 0) {
              builder.add(
                pCur,
                pCur + chunk.length,
                Decoration.mark({ class: "daw-cm-phone-chunk", attributes: { "data-syl-link": linkId } })
              );
              pCur += chunk.length;
            }
            if (ci < phoneChunks.length - 1) {
              builder.add(pCur, pCur + 1, Decoration.mark({ class: "daw-cm-pipe" }));
              pCur += 1;
            }
          }

          if (pCur < phonesStart + phonesPart.length) {
            builder.add(pCur, pCur + 1, Decoration.mark({ class: "daw-cm-inline-brace" }));
          }
        } else {
          builder.add(phonesStart, phonesStart + phonesPart.length, Decoration.mark({ class: "daw-cm-inline-phones" }));
        }
      }
    }
  }

  return builder.finish();
}

const lyricsMetaField = StateField.define<LyricsMeta>({
  create() {
    return { issuesByLine: new Map(), pronunciations: {}, hoveredAutoSplit: null, language: "en", autoSplit: [], hoveredRepeat: null };
  },
  update(meta, tr) {
    for (const e of tr.effects) {
      if (e.is(setLyricsMeta)) return e.value;
    }
    return meta;
  },
});

const lyricsField = StateField.define<DecorationSet>({
  create(state) {
    return buildDecorations(state, state.field(lyricsMetaField));
  },
  update(decorations, tr) {
    const metaChanged = tr.effects.some((e) => e.is(setLyricsMeta));
    if (metaChanged || tr.docChanged) {
      return buildDecorations(tr.state, tr.state.field(lyricsMetaField));
    }
    return decorations.map(tr.changes);
  },
  provide: (f) => EditorView.decorations.from(f),
});

/** The text edits that give each of `targets` the markup of `suggestion`. */
function repeatChanges(state: EditorState, suggestion: RepeatSuggestion, targets: readonly RepeatTarget[]) {
  return targets.map((t) => ({ from: t.from, to: t.to, insert: applyPattern(suggestion.pattern, state.sliceDoc(t.from, t.to)) }));
}

/** Hovering a dotted (unmarked, marked-elsewhere) word offers its markup: for this copy, or for every copy. */
const repeatTooltip = hoverTooltip(
  (view, pos) => {
    const meta = view.state.field(lyricsMetaField);
    for (const suggestion of findRepeatSuggestions(view.state.doc.toString(), meta.language, meta.autoSplit)) {
      const target = suggestion.targets.find((t) => pos >= t.from && pos <= t.to);
      if (!target) continue;
      return {
        pos: target.from,
        end: target.to,
        above: true,
        create(v: EditorView) {
          const dom = document.createElement("div");
          dom.className = "daw-cm-repeat-tip";
          const add = (label: string, targets: readonly RepeatTarget[]) => {
            const b = document.createElement("button");
            b.type = "button";
            b.className = "win-button ds-btn-sm";
            b.textContent = label;
            b.onclick = () => v.dispatch({ changes: repeatChanges(v.state, suggestion, targets) });
            dom.append(b);
          };
          add(`Use ${applyPattern(suggestion.pattern, view.state.sliceDoc(target.from, target.to))}`, [target]);
          if (suggestion.targets.length > 1) add(`All ${suggestion.targets.length}`, suggestion.targets);
          return { dom };
        },
      };
    }
    return null;
  },
  { hideOnChange: true }
);

const wrapCompartment = new Compartment();

/** Layout only: colours, cursor, selection, gutters and the active line come from SoulWindow's `.daw-cm-host`. */
const editorTheme = EditorView.theme({
  "&": {
    fontSize: "13px",
  },
  ".cm-content": {
    padding: "8px 0",
  },
  ".cm-line": {
    padding: "0 10px",
  },
  ".cm-gutters": {
    paddingRight: "2px",
  },
  ".cm-gutterElement": {
    padding: "0 8px 0 6px",
    fontSize: "11px",
  },
  ".cm-activeLineGutter": {
    fontWeight: "700",
  },
  ".cm-placeholder": {
    color: "var(--sys-text-muted, #888888)",
    fontStyle: "italic",
    padding: "0 10px",
  },
});

function getDynamicSectionTemplates(docText: string) {
  const getNextNum = (base: string) => {
    const re = new RegExp(`^\\[${base}(?:\\s+(\\d+))?\\]`, "gim");
    let count = 0;
    let maxNum = 0;
    let m: RegExpExecArray | null;
    while ((m = re.exec(docText)) !== null) {
      count++;
      if (m[1]) maxNum = Math.max(maxNum, parseInt(m[1], 10));
    }
    return Math.max(count + 1, maxNum + 1);
  };

  const hasSection = (name: string) => new RegExp(`^\\[${name}\\]`, "gim").test(docText);

  const nextVerse = getNextNum("Verse");
  const nextChorus = getNextNum("Chorus");
  const nextPreChorus = getNextNum("Pre-Chorus");
  const nextBridge = getNextNum("Bridge");

  const templates: Array<{ label: string; apply: string; detail: string; boost?: number }> = [];

  if (!hasSection("Intro")) {
    templates.push({ label: "[Intro]", apply: "[Intro]\n", detail: "section", boost: 14 });
  }

  templates.push({
    label: `[Verse ${nextVerse}]`,
    apply: `[Verse ${nextVerse}]\n`,
    detail: "section",
    boost: 12,
  });

  templates.push({
    label: `[Pre-Chorus ${nextPreChorus}]`,
    apply: `[Pre-Chorus ${nextPreChorus}]\n`,
    detail: "section",
    boost: 11,
  });

  templates.push({
    label: `[Chorus ${nextChorus}]`,
    apply: `[Chorus ${nextChorus}]\n`,
    detail: "section",
    boost: 10,
  });

  const bridgeLabel = nextBridge === 1 ? "[Bridge]" : `[Bridge ${nextBridge}]`;
  templates.push({
    label: bridgeLabel,
    apply: `${bridgeLabel}\n`,
    detail: "section",
    boost: 9,
  });

  if (!hasSection("Outro")) {
    templates.push({ label: "[Outro]", apply: "[Outro]\n", detail: "section", boost: 8 });
  }

  templates.push({ label: "[Instrumental]", apply: "[Instrumental]\n", detail: "section", boost: 7 });

  return templates;
}

const suggestCache = new Map<string, Array<{ label: string; apply: string; detail?: string; boost?: number }>>();

function lyricsCompletionSource(lang: "en" | "ja") {
  return async (context: CompletionContext): Promise<CompletionResult | null> => {
    // 1. Check for section header trigger '['
    const line = context.state.doc.lineAt(context.pos);
    const lineBefore = line.text.slice(0, context.pos - line.from);
    const sectionMatch = /\[([A-Za-z0-9 -]*)$/.exec(lineBefore);
    if (sectionMatch) {
      const from = context.pos - sectionMatch[1]!.length - 1;
      const docText = context.state.doc.toString();
      return {
        from,
        options: getDynamicSectionTemplates(docText),
        validFor: /^\[[A-Za-z0-9 -]*$/,
      };
    }

    // Japanese words are split into morae automatically (the "split automatically" pills), so the pipe suggestions are English-only.
    // A popup would also take Enter and Tab away from the text.
    if (lang === "ja") return null;

    // 2. Word matching
    const wordMatch = context.matchBefore(/[A-Za-z|']+/);
    if (!wordMatch || wordMatch.text.length < 2) return null;

    const raw = wordMatch.text;
    const clean = raw.replace(/\|/g, "").toLowerCase();

    // Check words already in document with syllables
    const docText = context.state.doc.toString();
    const docPipes = new Map<string, string>();
    const pipeRe = /\b([a-zA-Z]+(?:\|[a-zA-Z]+)+)\b/g;
    let pm: RegExpExecArray | null;
    while ((pm = pipeRe.exec(docText)) !== null) {
      const full = pm[1]!;
      const c = full.replace(/\|/g, "").toLowerCase();
      if (!docPipes.has(c)) docPipes.set(c, full);
    }

    const options: Array<{ label: string; apply: string; detail?: string; boost?: number }> = [];

    // Prioritize existing split from the current song
    if (docPipes.has(clean)) {
      const split = docPipes.get(clean)!;
      options.push({ label: split, apply: split, detail: "from song", boost: 20 });
    }

    for (const [c, split] of docPipes.entries()) {
      if (c !== clean && c.startsWith(clean)) {
        options.push({ label: split, apply: split, detail: "from song", boost: 15 });
      }
    }

    // For 2-letter tokens, only search dictionary if user explicitly triggered completion
    if (clean.length >= 3 || context.explicit) {
      const cached = suggestCache.get(clean);
      if (cached) {
        for (const o of cached) {
          if (!options.some((x) => x.apply === o.apply)) options.push(o);
        }
      } else {
        try {
          const res = await fetch(`/api/wizard/suggest?q=${encodeURIComponent(clean)}&lang=${lang}`);
          if (res.ok) {
            const data: unknown = await res.json();
            if (isRecord(data) && Array.isArray(data.suggestions)) {
              const fetched: Array<{ label: string; apply: string; detail?: string; boost?: number }> = [];
              const list = data.suggestions;
              for (const s of list) {
                if (isRecord(s) && typeof s.word === "string" && typeof s.split === "string") {
                  const isAddPhones = s.detail === "add phonemes";
                  const item = {
                    label: s.split,
                    apply: s.split,
                    detail: typeof s.detail === "string" ? s.detail : s.word === clean ? "split word" : "dictionary",
                    boost: isAddPhones ? 30 : s.word === clean ? 18 : 5,
                  };
                  fetched.push(item);
                  if (!options.some((o) => o.apply === s.split)) options.push(item);
                }
              }
              suggestCache.set(clean, fetched);
            }
          }
        } catch {}
      }
    }

    if (options.length === 0) return null;

    return {
      from: wordMatch.from,
      options,
    };
  };
}

/** The whole lines under the main selection (1-based, inclusive), or null when it is empty. A selection ending at the start of a
 *  line leaves that line out. */
function selectedLineRange(state: EditorState): { first: number; last: number } | null {
  const sel = state.selection.main;
  if (sel.empty) return null;
  const first = state.doc.lineAt(sel.from);
  let last = state.doc.lineAt(sel.to);
  if (last.number > first.number && sel.to === last.from) last = state.doc.line(last.number - 1);
  return { first: first.number, last: last.number };
}

export function LyricsStep(props: LyricsStepProps) {
  let editorContainer!: HTMLDivElement;
  let view: EditorView | null = null;
  const [wordWrap, setWordWrap] = createSignal(true);
  const [copied, setCopied] = createSignal(false);
  const [hoveredAutoSplit, setHoveredAutoSplit] = createSignal<{ line: number; word: string } | null>(null);
  const [hoveredRepeat, setHoveredRepeat] = createSignal<string | null>(null);
  const repeats = createMemo(() => findRepeatSuggestions(props.text, props.language ?? "en", props.check?.autoSplit ?? []));
  const [drafts, setDrafts] = createSignal<Record<string, string>>({});
  const [errors, setErrors] = createSignal<Record<string, string>>({});
  /** "Draft from vocal" and "Compare with vocal": listening, and how the last draft ended. */
  const [hearing, setHearing] = createSignal(false);
  const [drafted, setDrafted] = createSignal<{ error: string | null } | null>(null);
  /** The last comparison with the vocal, of the lyrics `text`. It is made again after every change. */
  const [compared, setCompared] = createSignal<{ text: string; result: Comparison } | { error: string } | null>(null);
  const comparison = () => {
    const c = compared();
    return c && "result" in c ? c : null;
  };
  /** The changes "Clean Up" would make now, and those it made last. */
  const cleanup = createMemo(() => cleanPastedLyrics(props.text, props.language ?? "en"));
  const [cleaned, setCleaned] = createSignal<CleanupChange[] | null>(null);
  const hasText = createMemo(() => props.text.trim() !== "");
  /** "Convert from Japanese text": running, and what the last run changed (or why it failed). */
  const [converting, setConverting] = createSignal(false);
  const [conversion, setConversion] = createSignal<{ changed: KanaLineChange[]; error?: string } | null>(null);
  /** The whole lines under a non-empty selection (1-based, inclusive), or null: "Convert from Japanese text" converts only them. */
  const [selectedLines, setSelectedLines] = createSignal<{ first: number; last: number } | null>(null);
  const hasJapanese = createMemo(() => {
    const sel = selectedLines();
    if (!sel) return hasJapaneseScript(props.text);
    return hasJapaneseScript(props.text.split("\n").slice(sel.first - 1, sel.last).join("\n"));
  });
  const issueIndex = createMemo(() => {
    const byLine = new Map<number, Map<string, LyricsIssue>>();
    for (const i of props.check?.issues ?? []) {
      const m = byLine.get(i.line) ?? new Map<string, LyricsIssue>();
      m.set(i.word, i);
      byLine.set(i.line, m);
    }
    return byLine;
  });

  const unknownWords = createMemo(() => {
    const seen = new Map<string, { word: string; count: number }>();
    for (const i of props.check?.issues ?? []) {
      if (!i.unknown) continue;
      const key = pronunciationKey(i.word);
      const e = seen.get(key);
      if (e) e.count++;
      else seen.set(key, { word: i.word, count: 1 });
    }
    return [...seen.entries()].map(([key, v]) => ({ key, ...v }));
  });

  const otherIssues = createMemo(() => {
    const byMessage = new Map<string, { word: string; message: string; lines: number[] }>();
    for (const i of props.check?.issues ?? []) {
      if (i.unknown) continue;
      const e = byMessage.get(i.message);
      if (e) e.lines.push(i.line + 1);
      else byMessage.set(i.message, { word: i.word, message: i.message, lines: [i.line + 1] });
    }
    return [...byMessage.values()];
  });

  const checkStatusText = createMemo(() => {
    const c = props.check;
    if (!c) return props.checking ? "Checking…" : "Type or paste the lyrics.";
    if (c.ok) return "Lyrics are ready.";
    const count = c.issues?.length || 1;
    return `${count} problem${count === 1 ? "" : "s"} to fix`;
  });
  onMount(() => {
    const lang = props.language ?? "en";
    const state = EditorState.create({
      doc: props.text,
      extensions: [
        lineNumbers(),
        highlightActiveLineGutter(),
        highlightActiveLine(),
        history(),
        keymap.of([
          { key: "Tab", run: acceptCompletion },
          {
            key: "]",
            run: (cmView) => {
              const sel = cmView.state.selection.main;
              const line = cmView.state.doc.lineAt(sel.from);
              const beforeCursor = line.text.slice(0, sel.from - line.from);
              const m = /^\[(Chorus|Verse|Pre-Chorus|Bridge)$/i.exec(beforeCursor.trim());
              if (m) {
                const base = m[1]![0]!.toUpperCase() + m[1]!.slice(1).toLowerCase().replace(/-chorus/i, "-Chorus");
                let count = 0;
                for (let i = 1; i < line.number; i++) {
                  const prev = cmView.state.doc.line(i).text.trim();
                  if (new RegExp(`^\\[${base}(?:\\s+\\d+)?\\]`, "i").test(prev)) count++;
                }
                const num = count + 1;
                const replacement = `[${base} ${num}]`;
                cmView.dispatch({
                  changes: { from: line.from, to: sel.from, insert: replacement },
                  selection: { anchor: line.from + replacement.length },
                });
                return true;
              }
              return false;
            },
          },
          {
            key: "Enter",
            run: (cmView) => {
              if (acceptCompletion(cmView)) return true;
              const sel = cmView.state.selection.main;
              const line = cmView.state.doc.lineAt(sel.from);
              const trimmed = line.text.trim();
              const m = /^\[(Chorus|Verse|Pre-Chorus|Bridge)\]$/i.exec(trimmed);
              if (m) {
                const base = m[1]![0]!.toUpperCase() + m[1]!.slice(1).toLowerCase().replace(/-chorus/i, "-Chorus");
                let count = 0;
                for (let i = 1; i < line.number; i++) {
                  const prev = cmView.state.doc.line(i).text.trim();
                  if (new RegExp(`^\\[${base}(?:\\s+\\d+)?\\]`, "i").test(prev)) count++;
                }
                const num = count + 1;
                const replacement = `[${base} ${num}]\n`;
                cmView.dispatch({
                  changes: { from: line.from, to: line.to, insert: replacement },
                  selection: { anchor: line.from + replacement.length },
                });
                return true;
              }
              return false;
            },
          },
          ...completionKeymap,
          ...defaultKeymap,
          ...historyKeymap,
          indentWithTab,
        ]),
        wrapCompartment.of(wordWrap() ? EditorView.lineWrapping : []),
        autocompletion({
          override: [lyricsCompletionSource(lang)],
          defaultKeymap: true,
          activateOnTyping: true,
          activateOnTypingDelay: 0,
          maxRenderedOptions: 30,
        }),
        EditorView.domEventHandlers({
          keydown(event, cmView) {
            if (event.key === "Escape") {
              if (completionStatus(cmView.state) !== null) {
                closeCompletion(cmView);
                event.preventDefault();
                event.stopPropagation();
                return true;
              }
              event.stopPropagation();
              return true;
            }
            return false;
          },
          mouseover(event, cmView) {
            const target = event.target as HTMLElement | null;
            const match = target?.closest("[data-syl-link]");
            if (match) {
              const linkId = match.getAttribute("data-syl-link");
              if (linkId) {
                cmView.dom.querySelectorAll(`[data-syl-link="${linkId}"]`).forEach((el) => {
                  el.classList.add("daw-cm-hovered");
                });
              }
            }
            return false;
          },
          mouseout(event, cmView) {
            const target = event.target as HTMLElement | null;
            const match = target?.closest("[data-syl-link]");
            if (match) {
              const linkId = match.getAttribute("data-syl-link");
              if (linkId) {
                cmView.dom.querySelectorAll(`[data-syl-link="${linkId}"]`).forEach((el) => {
                  el.classList.remove("daw-cm-hovered");
                });
              }
            }
            return false;
          },
        }),
        editorTheme,
        lyricsMetaField,
        lyricsField,
        repeatTooltip,
        EditorView.updateListener.of((update) => {
          if (update.docChanged) {
            props.onText(update.state.doc.toString());
          }
          if (update.docChanged || update.selectionSet) {
            setSelectedLines(selectedLineRange(update.state));
            props.onCursorLine?.(update.state.doc.lineAt(update.state.selection.main.head).number - 1);
          }
        }),
      ],
    });

    view = new EditorView({
      state,
      parent: editorContainer,
    });
    (editorContainer as unknown as { __cmView?: EditorView }).__cmView = view;

    if (props.initialLine !== undefined && props.initialLine !== null && view) {
      const line = scanLyricLines(view.state.doc.toString())[props.initialLine];
      if (line) view.dispatch({ selection: { anchor: line.from }, scrollIntoView: true });
    }
  });
  onCleanup(() => {
    view?.destroy();
    view = null;
  });

  // Text changed outside the editor (a section marked in the player): only the part that differs, so the cursor stays where it is.
  createEffect(() => {
    const text = props.text;
    const doc = view?.state.doc.toString();
    if (!view || doc === undefined || doc === text) return;
    const shorter = Math.min(doc.length, text.length);
    let from = 0;
    while (from < shorter && doc[from] === text[from]) from++;
    let tail = 0;
    while (tail < shorter - from && doc[doc.length - 1 - tail] === text[text.length - 1 - tail]) tail++;
    view.dispatch({ changes: { from, to: doc.length - tail, insert: text.slice(from, text.length - tail) } });
  });

  // Update decorations when check results, pronunciations, or hoveredAutoSplit change
  createEffect(() => {
    const issuesByLine = issueIndex();
    const pronunciations = props.pronunciations;
    const hovered = hoveredAutoSplit();
    const language = props.language ?? "en";
    const autoSplit = props.check?.autoSplit ?? [];
    const hoveredWord = hoveredRepeat();
    if (view) {
      view.dispatch({
        effects: setLyricsMeta.of({ issuesByLine, pronunciations, hoveredAutoSplit: hovered, language, autoSplit, hoveredRepeat: hoveredWord }),
      });
    }
  });

  const applyAutoSplit = (a: { line: number; word: string; syllables: string[] }) => {
    if (!view) return;
    const tok = scanLyricLines(view.state.doc.toString())[a.line]?.tokens.find((t) => t.word.toLowerCase() === a.word.toLowerCase());
    if (!tok) return;
    const replacement = a.syllables.join("|");
    view.focus();
    view.dispatch({
      changes: { from: tok.from, to: tok.from + tok.word.length, insert: replacement },
      selection: { anchor: tok.from + replacement.length },
      userEvent: "input.type",
    });
    setHoveredAutoSplit(null);
  };

  /** Fills the empty editor with the words heard in the vocal stem, as one undoable edit. */
  const draftFromVocal = async () => {
    if (!view || hearing() || !props.onHear) return;
    setHearing(true);
    setDrafted(null);
    try {
      const { text } = await props.onHear();
      if (!view) return;
      if (view.state.doc.toString().trim() !== "") {
        setDrafted({ error: "You added lyrics while the vocal was being heard, so the draft was left out. Press Compare with vocal to check them against it." });
        return;
      }
      view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: text }, selection: { anchor: 0 }, userEvent: "input.draft" });
      view.focus();
      setDrafted({ error: null });
    } catch (e: unknown) {
      setDrafted({ error: e instanceof Error ? e.message : String(e) });
    } finally {
      setHearing(false);
    }
  };

  /** Compares the lyrics with the words heard in the vocal stem. They are not changed: the side panel lists what was found. */
  const compareWithVocal = async () => {
    if (!props.onHear) return;
    // Again after a change, the words are known already and the answer comes at once.
    const first = comparison() === null;
    if (first) setHearing(true);
    try {
      const { heard } = await props.onHear();
      const text = props.text;
      const res = await fetch("/api/wizard/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, pronunciations: props.pronunciations, heard }),
      });
      const body: unknown = await res.json();
      if (!res.ok || !isComparison(body)) throw new Error(isRecord(body) && typeof body.message === "string" ? body.message : `HTTP ${res.status}`);
      setDrafted(null);
      setCompared({ text, result: body });
    } catch (e: unknown) {
      setCompared({ error: e instanceof Error ? e.message : String(e) });
    } finally {
      if (first) setHearing(false);
    }
  };
  // Once compared, the findings follow the text. Kanji and kana are compared after their conversion.
  createEffect(() => {
    const c = comparison();
    if (!c || hearing() || c.text === props.text) return;
    if (!hasText() || !props.onHear) return void setCompared(null);
    if (hasJapaneseScript(props.text)) return;
    const timer = setTimeout(() => void compareWithVocal(), COMPARE_DELAY_MS);
    onCleanup(() => clearTimeout(timer));
  });

  const insertMissing = (m: MissingSinging) => {
    if (!view) return;
    const lead = m.insert.text.length - m.insert.text.trimStart().length;
    view.focus();
    view.dispatch({ changes: { from: m.insert.at, insert: m.insert.text }, selection: { anchor: m.insert.at + lead }, scrollIntoView: true, userEvent: "input.insert" });
  };

  /** Turns lyric lines [from, to) into comments. */
  const commentOut = (from: number, to: number) => {
    if (!view) return;
    const lines = scanLyricLines(view.state.doc.toString()).slice(from, to);
    view.focus();
    view.dispatch({ changes: lines.map((l) => ({ from: l.from, insert: "# " })), userEvent: "input.comment" });
  };

  /** Rewrites what does not belong in the text of copied lyrics, as one undoable edit; the side panel lists the changes. */
  const cleanUp = () => {
    const { text, changes } = cleanup();
    if (!view || changes.length === 0) return;
    setCleaned(changes);
    view.focus();
    view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: text }, selection: { anchor: 0 }, scrollIntoView: true, userEvent: "input.cleanup" });
  };

  /**
   * Rewrites the kanji/kana lines as romaji (server: Mecari): the selected lines, or the whole text when nothing is selected. Only
   * the lines that change are replaced, in one undoable edit; the side panel lists them to review.
   */
  const convertJapanese = async () => {
    if (!view || converting()) return;
    const state = view.state;
    const range = selectedLineRange(state) ?? { first: 1, last: state.doc.lines };
    const from = state.doc.line(range.first).from;
    const to = state.doc.line(range.last).to;
    const before = state.doc.toString();
    const sent = state.sliceDoc(from, to);
    setConverting(true);
    try {
      const res = await fetch("/api/wizard/kana", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: sent }),
      });
      const body: unknown = await res.json();
      if (!isRecord(body) || body.ok !== true || typeof body.text !== "string" || !Array.isArray(body.changed)) {
        const error = isRecord(body) && typeof body.error === "string" ? body.error : isRecord(body) && typeof body.message === "string" ? body.message : `HTTP ${res.status}`;
        setConversion({ changed: [], error });
        return;
      }
      if (!view || view.state.doc.toString() !== before) {
        setConversion({ changed: [], error: "The lyrics changed while converting. Try again." });
        return;
      }
      const offset = range.first - 1;
      setConversion({ changed: (body.changed as KanaLineChange[]).map((c) => ({ ...c, lineNo: c.lineNo + offset })) });
      const oldLines = sent.split("\n");
      const newLines = body.text.split("\n");
      const changes =
        oldLines.length === newLines.length
          ? newLines.flatMap((text, i) => {
              if (text === oldLines[i]) return [];
              const line = view!.state.doc.line(range.first + i);
              return [{ from: line.from, to: line.to, insert: text }];
            })
          : [{ from, to, insert: body.text }];
      if (changes.length > 0) {
        view.focus();
        view.dispatch({ changes, userEvent: "input.convert" });
      }
    } catch (e: unknown) {
      setConversion({ changed: [], error: e instanceof Error ? e.message : String(e) });
    } finally {
      setConverting(false);
    }
  };

  /** `lineNo` counts from 0, as KanaLineChange does. */
  const jumpToLine = (lineNo: number) => {
    if (!view || lineNo < 0 || lineNo >= view.state.doc.lines) return;
    const line = view.state.doc.line(lineNo + 1);
    view.focus();
    view.dispatch({ selection: { anchor: line.from }, scrollIntoView: true });
  };

  /** Gives every unmarked copy of `word` the markup it has elsewhere (the suggestion is recomputed from the text as it is now). */
  const applyRepeat = (word: string) => {
    if (!view) return;
    const suggestion = findRepeatSuggestions(view.state.doc.toString(), props.language ?? "en", props.check?.autoSplit ?? []).find((r) => r.word === word);
    if (!suggestion) return;
    view.focus();
    view.dispatch({ changes: repeatChanges(view.state, suggestion, suggestion.targets) });
    setHoveredRepeat(null);
  };

  // Toggle word wrap
  createEffect(() => {
    const wrap = wordWrap();
    if (view) {
      view.dispatch({
        effects: wrapCompartment.reconfigure(wrap ? EditorView.lineWrapping : []),
      });
    }
  });

  const insertPipe = () => {
    if (!view) return;
    view.focus();
    const sel = view.state.selection.main;
    view.dispatch({
      changes: { from: sel.from, to: sel.to, insert: "|" },
      selection: { anchor: sel.from + 1 },
    });
  };

  const copyAll = async () => {
    if (!view) return;
    try {
      await navigator.clipboard.writeText(view.state.doc.toString());
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {}
  };

  const selectAll = () => {
    if (!view) return;
    view.focus();
    view.dispatch({
      selection: { anchor: 0, head: view.state.doc.length },
    });
  };

  const clearAll = () => {
    if (!view) return;
    if (view.state.doc.length > 0) {
      if (!window.confirm("Clear all lyrics?")) return;
      view.focus();
      view.dispatch({
        changes: { from: 0, to: view.state.doc.length, insert: "" },
      });
    }
  };

  const splitWordAtCursor = async () => {
    if (!view) return;
    const sel = view.state.selection.main;
    const doc = view.state.doc;
    const line = doc.lineAt(sel.from);
    const lineOffset = sel.from - line.from;

    // Find the word under or preceding the cursor
    const text = line.text;
    let wordStart = lineOffset;
    let wordEnd = lineOffset;

    if (sel.from === sel.to) {
      while (wordStart > 0 && /[A-Za-z|']/.test(text[wordStart - 1]!)) wordStart--;
      while (wordEnd < text.length && /[A-Za-z|']/.test(text[wordEnd]!)) wordEnd++;
    } else {
      wordStart = sel.from - line.from;
      wordEnd = sel.to - line.from;
    }

    if (wordStart >= wordEnd) return;

    const rawWord = text.slice(wordStart, wordEnd);
    const cleanWord = rawWord.replace(/\|/g, "").toLowerCase();
    const lang = props.language ?? "en";

    try {
      const res = await fetch(`/api/wizard/suggest?q=${encodeURIComponent(cleanWord)}&lang=${lang}`);
      if (res.ok) {
        const data: unknown = await res.json();
        if (isRecord(data) && Array.isArray(data.suggestions)) {
          const list = data.suggestions;
          for (const s of list) {
            if (isRecord(s) && typeof s.word === "string" && typeof s.split === "string" && s.word === cleanWord) {
              view.focus();
              view.dispatch({
                changes: { from: line.from + wordStart, to: line.from + wordEnd, insert: s.split },
                selection: { anchor: line.from + wordStart + s.split.length },
              });
              break;
            }
          }
        }
      }
    } catch {}
  };

  const add = async (key: string, word: string) => {
    const input = (drafts()[key] ?? "").trim();
    const err = await props.onAddPronunciation(word, input);
    setErrors({ ...errors(), [key]: err ?? "" });
    if (!err) setDrafts({ ...drafts(), [key]: "" });
  };

  return (
    <div class="daw-wizard-lyrics">
      <div class="daw-cm-editor-card">
        <header class="daw-cm-toolbar">
          <div class="daw-cm-toolbar-left">
            <span class="daw-cm-toolbar-title">
              <i class="bi bi-file-earmark-text" /> Lyrics
            </span>
          </div>
          <div class="daw-cm-toolbar-right">
            <Show when={props.onHear !== undefined}>
              <button
                class="win-button ds-btn-xs"
                title={
                  !props.onHear
                    ? "Choose the vocal stem first (step 2)"
                    : !hasText()
                      ? `Write down the words heard in the vocal stem${(props.language ?? "en") === "ja" ? ", in romaji" : ""}, for you to correct (Ctrl+Z undoes it)`
                      : hasJapaneseScript(props.text)
                        ? "Convert the Japanese text to romaji first"
                        : "Listen to the vocal stem and find where each line is sung, singing that the lyrics lack, and lines that are not sung. Your text is not changed."
                }
                disabled={hearing() || !props.onHear || (hasText() && hasJapaneseScript(props.text))}
                onClick={() => void (hasText() ? compareWithVocal() : draftFromVocal())}
              >
                <i class={`bi bi-${hearing() ? "hourglass-split" : "ear"}`} /> {hearing() ? "Listening…" : hasText() ? "Compare with vocal" : "Draft from vocal"}
              </button>
            </Show>
            <button
              class="win-button ds-btn-xs"
              title={
                cleanup().changes.length === 0
                  ? "For lyrics copied from a website or an .lrc file: nothing to clean up in this text"
                  : "Turn headings into [Section] headers, write out repeats such as (x2), and remove timestamps and website text (Ctrl+Z undoes it)"
              }
              disabled={cleanup().changes.length === 0}
              onClick={cleanUp}
            >
              <i class="bi bi-stars" /> Clean Up{cleanup().changes.length > 0 ? ` (${cleanup().changes.length})` : ""}
            </button>
            <Show when={(props.language ?? "en") === "ja"}>
              <button
                class="win-button ds-btn-xs"
                title={
                  !hasJapanese()
                    ? selectedLines()
                      ? "The selected lines have no kanji or kana"
                      : "Paste lyrics in kanji or kana first"
                    : `Rewrite the ${selectedLines() ? "selected " : ""}lines written in kanji or kana as romaji, for you to review (Ctrl+Z undoes it). Select lines to convert only those.`
                }
                disabled={converting() || !hasJapanese()}
                onClick={() => void convertJapanese()}
              >
                <i class={`bi bi-${converting() ? "hourglass-split" : "translate"}`} /> {converting() ? "Converting…" : selectedLines() ? "Convert selection to romaji" : "Convert from Japanese text"}
              </button>
            </Show>
            <button class="win-button ds-btn-xs" title="Select all text (Ctrl+A)" onClick={selectAll}>
              <i class="bi bi-check2-all" /> Select All
            </button>
            <button class="win-button ds-btn-xs" title="Copy all lyrics to clipboard" onClick={copyAll}>
              <i class={`bi bi-${copied() ? "check-lg" : "clipboard"}`} /> {copied() ? "Copied!" : "Copy All"}
            </button>
            <button class="win-button ds-btn-xs" title="Split syllables in word at cursor" onClick={splitWordAtCursor}>
              <i class="bi bi-scissors" /> Split Word
            </button>
            <button class="win-button ds-btn-xs" title="Insert syllable divider (|) at cursor" onClick={insertPipe}>
              <b>|</b> Pipe
            </button>
            <button
              class="win-button ds-btn-xs"
              classList={{ active: wordWrap() }}
              title={wordWrap() ? "Line wrapping enabled (click to disable)" : "Line wrapping disabled (click to enable)"}
              onClick={() => setWordWrap(!wordWrap())}
            >
              <i class="bi bi-text-wrap" /> Wrap
            </button>
            <button class="win-button ds-btn-xs daw-btn-err daw-btn-ghost" title="Clear lyrics text" onClick={clearAll}>
              <i class="bi bi-trash3" />
            </button>
          </div>
        </header>

        <div class="daw-cm-host daw-cm-numbered" ref={editorContainer} />
      </div>

      <aside class="daw-wizard-check">
        <div class="daw-check-status" classList={{ "daw-check-ok": props.check?.ok === true, "daw-check-bad": props.check?.ok === false }}>
          <i class={`bi bi-${!props.check && props.checking ? "hourglass-split" : props.check?.ok ? "check-circle-fill" : props.check ? "exclamation-triangle-fill" : "pencil"}`} />
          {checkStatusText()}
        </div>

        <Show when={props.check && !props.check.ok && props.check.error}>
          <div class="daw-wizard-error">{props.check?.error ?? ""}</div>
        </Show>

        <Show when={comparison()}>
          {(c) => (
            <ComparePanel
              result={c().result}
              stale={c().text !== props.text}
              lineNos={scanLyricLines(c().text).map((l) => l.lineNo)}
              onPlay={props.onPlay}
              onInsert={insertMissing}
              onCommentOut={commentOut}
              onGoTo={jumpToLine}
            />
          )}
        </Show>
        <Show when={compared()}>
          {(c) => {
            const error = () => {
              const v = c();
              return "error" in v ? v.error : null;
            };
            return (
              <Show when={error()}>
                <header class="daw-section-title">Compare with vocal</header>
                <div class="daw-wizard-error">{error()}</div>
              </Show>
            );
          }}
        </Show>

        <Show when={cleaned()}>{(c) => <CleanupPanel changes={c()} onGoTo={jumpToLine} />}</Show>

        <Show when={drafted()}>
          {(h) => (
            <>
              <header class="daw-section-title">Drafted from the vocal</header>
              <Show when={h().error} fallback={<p class="daw-wizard-note">About one word in four is wrong or missing, and lines may break in the wrong place. Listen and correct it before you go on.</p>}>
                <div class="daw-wizard-error">{h().error}</div>
              </Show>
            </>
          )}
        </Show>

        <Show when={conversion()}>
          {(c) => (
            <>
              <header class="daw-section-title">Converted from Japanese text</header>
              <Show when={c().error}>
                <div class="daw-wizard-error">{c().error}</div>
              </Show>
              <Show when={!c().error}>
                <p class="daw-wizard-note">
                  {c().changed.length === 0
                    ? "No line was in kanji or kana."
                    : `${c().changed.length} line${c().changed.length === 1 ? "" : "s"} rewritten as romaji. Check each reading against how it is sung; Ctrl+Z undoes the conversion.`}
                </p>
                <For each={c().changed}>
                  {(ch) => (
                    <div class="daw-dict-row" style={{ cursor: "pointer" }} title="Go to this line" onClick={() => jumpToLine(ch.lineNo)}>
                      <div class="daw-dict-word">
                        <span>{ch.before}</span>
                      </div>
                      <div>
                        <code>{ch.after}</code>
                      </div>
                      <Show when={ch.foreign.length > 0}>
                        <p class="daw-wizard-note">Read as Japanese, check: {ch.foreign.join(", ")}</p>
                      </Show>
                    </div>
                  )}
                </For>
              </Show>
            </>
          )}
        </Show>

        <Show when={unknownWords().length > 0}>
          <header class="daw-section-title">Not in the dictionary</header>
          <p class="daw-wizard-note">
            Say how each one sounds: dictionary words that sound like it (<code>fay ding</code>) or its phones (<code>f ey d ih ng</code>).
          </p>
          <For each={unknownWords()}>
            {(u) => (
              <div class="daw-dict-row">
                <div class="daw-dict-word">
                  <span class="daw-hl-unknown">{u.word}</span>
                  <Show when={u.count > 1}>
                    <span class="daw-dict-count">×{u.count}</span>
                  </Show>
                </div>
                <div class="daw-dict-add">
                  <input
                    class="daw-text-input"
                    placeholder="sounds like…"
                    value={drafts()[u.key] ?? ""}
                    onInput={(e) => setDrafts({ ...drafts(), [u.key]: e.currentTarget.value })}
                    onKeyDown={(e) => e.key === "Enter" && void add(u.key, u.word)}
                  />
                  <button class="win-button ds-btn-sm primary" disabled={(drafts()[u.key] ?? "").trim() === ""} onClick={() => void add(u.key, u.word)}>
                    Add
                  </button>
                </div>
                <Show when={errors()[u.key]}>
                  <div class="daw-dict-error">{errors()[u.key]}</div>
                </Show>
              </div>
            )}
          </For>
        </Show>

        <Show when={otherIssues().length > 0}>
          <header class="daw-section-title">Other problems</header>
          <For each={otherIssues()}>
            {(i) => (
              <div class="daw-dict-issue">
                <Show when={i.word !== ""}>
                  <b>
                    line{i.lines.length > 1 ? "s" : ""} {i.lines.join(", ")}, “{i.word}”
                  </b>
                  :{" "}
                </Show>
                {i.message}
              </div>
            )}
          </For>
        </Show>

        <Show when={Object.keys(props.pronunciations).length > 0}>
          <header class="daw-section-title">Added pronunciations</header>
          <For each={Object.entries(props.pronunciations)}>
            {([key, phones]) => (
              <div class="daw-dict-entry">
                <span class="daw-hl-custom">{key}</span>
                <code>{phones.join(" ")}</code>
                <button class="win-button ds-btn-icon" title="Remove" onClick={() => props.onRemovePronunciation(key)}>
                  <i class="bi bi-x-lg" />
                </button>
              </div>
            )}
          </For>
        </Show>

        <Show when={props.check}>
          {(c) => (
            <>
              <header class="daw-section-title">Summary</header>
              <div class="daw-kv"><span>Lines</span><b>{c().lines}</b></div>
              <div class="daw-kv"><span>Syllables</span><b>{c().syllables}</b></div>
              <div class="daw-kv daw-kv-top">
                <span>Sections</span>
                <b>
                  <Show when={c().sections.length > 0} fallback="none">
                    <For each={c().sections}>
                      {(s) => (
                        <div>
                          {s.name} <span class="daw-muted">{s.lines > 0 ? `${s.lines} line${s.lines === 1 ? "" : "s"}` : "instrumental"}{s.at === undefined ? "" : ` · from about ${formatSectionTime(s.at)}`}</span>
                        </div>
                      )}
                    </For>
                  </Show>
                </b>
              </div>
              <Show when={c().autoSplit.length > 0}>
                <p class="daw-wizard-note">
                  Split automatically. Click a pill to apply the split:
                </p>
                <div class="daw-chip-row daw-chip-row-flush">
                  <For each={c().autoSplit}>
                    {(a) => (
                      <button
                        type="button"
                        class="daw-chip daw-chip-clickable"
                        title={`Click to split "${a.word}" on line ${a.line + 1} into "${a.syllables.join("|")}"`}
                        onClick={() => applyAutoSplit(a)}
                        onMouseEnter={() => setHoveredAutoSplit({ line: a.line, word: a.word })}
                        onMouseLeave={() => setHoveredAutoSplit(null)}
                      >
                        {a.syllables.join("|")}
                      </button>
                    )}
                  </For>
                </div>
              </Show>
              <Show when={repeats().length > 0}>
                <p class="daw-wizard-note">
                  Marked elsewhere. Click to give every unmarked copy the same markup, or hover a dotted word in the text:
                </p>
                <div class="daw-chip-row daw-chip-row-flush">
                  <For each={repeats()}>
                    {(r) => (
                      <button
                        type="button"
                        class="daw-chip daw-chip-clickable"
                        title={`Use "${r.pattern}" for the ${r.targets.length} unmarked "${r.word}" in the text`}
                        onClick={() => applyRepeat(r.word)}
                        onMouseEnter={() => setHoveredRepeat(r.word)}
                        onMouseLeave={() => setHoveredRepeat(null)}
                      >
                        {r.pattern} ×{r.targets.length}
                      </button>
                    )}
                  </For>
                </div>
              </Show>
            </>
          )}
        </Show>
      </aside>
    </div>
  );
}
