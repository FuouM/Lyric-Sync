// packages/lyricsync/web/src/components/wizard/ListenBar.tsx
// The player above the wizard's lyrics editor, for typing what one hears: the vocal stem or the mix with its waveform, slower speeds at
// the same pitch, a stretch that repeats, and rough marks for where the sections start. Its keys are Alt + a letter, so they work while the cursor is in the text.
import { createEffect, createMemo, createSignal, For, on, onCleanup, onMount, Show } from "solid-js";
import { LcdDigits } from "soulwindow/solid/pro";
import { readTokens } from "soulwindow/runtime";
import { formatSectionTime } from "../../../../src/lyrics/scan.ts";
import { formatTimecode } from "../../lib/doc-edit";
import { markRange, sectionToMark, type SectionMark } from "../../lib/section-marks";
import { drawPeaks, fitCanvas } from "../../lib/wave";
import { swState } from "../../soulwindow";

export type ListenSource = "vocal" | "mix";

/** What the player keeps while the wizard shows another step. */
export interface ListenState {
  at: number;
  source: ListenSource;
  rate: number;
  loop: { from: number; to: number } | null;
}

export const LISTEN_START: ListenState = { at: 0, source: "vocal", rate: 1, loop: null };

export interface ListenTrack {
  url: string;
  /** Undefined while the file is being read. */
  peaks: Float32Array | undefined;
}

export interface ListenBarProps {
  vocal: ListenTrack | null;
  mix: ListenTrack | null;
  peaksPerSec: number;
  state: ListenState;
  onState: (s: ListenState) => void;
  /** The [Section] headers of the lyrics, with their rough start times. */
  sections: SectionMark[];
  /** 0-based line of the text cursor. */
  cursorLine: number | null;
  onMarkSection: (lineNo: number, at: number | null) => void;
  /** Each new value plays from there. */
  playFrom: { at: number } | null;
  /** Goes to the step where the files are chosen. */
  onChooseAudio: () => void;
}

const VIEW_SEC = 12;
const WAVE_H = 72;
const OVER_H = 20;
const SKIP_SEC = 3;
/** "Repeat" with nothing marked repeats this much of what was just heard. */
const LOOP_SEC = 4;
const MIN_LOOP_SEC = 0.2;
/** The flag of a section mark on the waveform. */
const MARK_H = 15;
const MARK_FONT = "600 11px 'Segoe UI', sans-serif";
const RATES = [1, 0.75, 0.5] as const;
const SOURCES: ReadonlyArray<{ id: ListenSource; label: string; icon: string }> = [
  { id: "vocal", label: "Vocal", icon: "mic-fill" },
  { id: "mix", label: "Mix", icon: "music-note-beamed" },
];

export function ListenBar(props: ListenBarProps) {
  const track = (id: ListenSource) => (id === "vocal" ? props.vocal : props.mix);
  /** The chosen source, or the other one when only that has a file. */
  const source = (): ListenSource => (track(props.state.source) ? props.state.source : props.state.source === "vocal" ? "mix" : "vocal");
  return (
    <Show
      when={track(source())}
      fallback={
        <div class="daw-listen-empty">
          <i class="bi bi-headphones" /> Choose the audio to listen while you type.
          <button class="win-button ds-btn-sm" onClick={() => props.onChooseAudio()}>Choose audio</button>
        </div>
      }
    >
      {(current) => <Player {...props} source={source()} track={current()} has={(id) => track(id) !== null} />}
    </Show>
  );
}

function Player(props: ListenBarProps & { source: ListenSource; track: ListenTrack; has: (id: ListenSource) => boolean }) {
  let audio!: HTMLAudioElement;
  let wrap!: HTMLDivElement;
  let wave!: HTMLCanvasElement;
  let overview!: HTMLCanvasElement;
  const [time, setTime] = createSignal(props.state.at);
  const [duration, setDuration] = createSignal(0);
  const [playing, setPlaying] = createSignal(false);
  const [failed, setFailed] = createSignal(false);
  const [width, setWidth] = createSignal(600);
  /** A stretch being marked with the pointer; the view stands still meanwhile. */
  const [marking, setMarking] = createSignal<{ from: number; to: number; view: number } | null>(null);

  /** A section mark being dragged; the view stands still meanwhile. */
  const [dragMark, setDragMark] = createSignal<{ k: number; at: number; view: number } | null>(null);
  const [overMark, setOverMark] = createSignal(false);

  const patch = (p: Partial<ListenState>) => props.onState({ ...props.state, ...p });
  const songEnd = () => duration() || (props.track.peaks ? props.track.peaks.length / props.peaksPerSec : 0);
  const viewStart = () => marking()?.view ?? dragMark()?.view ?? time() - VIEW_SEC / 2;
  const markAt = (k: number) => (dragMark()?.k === k ? dragMark()!.at : props.sections[k]!.at);
  const nextToMark = createMemo(() => sectionToMark(props.sections, time(), props.cursorLine));
  const markHere = () => {
    const k = nextToMark();
    if (k !== null) props.onMarkSection(props.sections[k]!.lineNo, time());
  };

  // Switching between vocal and mix loads the other file: the position, the speed and playing carry over.
  let resume = false;
  const onLoaded = () => {
    setDuration(audio.duration);
    audio.currentTime = Math.min(time(), audio.duration);
    audio.playbackRate = props.state.rate;
    if (resume) play();
    resume = false;
  };
  const setSource = (id: ListenSource) => {
    if (id === props.source) return;
    resume = !audio.paused;
    patch({ source: id });
  };
  createEffect(() => {
    void props.track.url;
    setFailed(false);
  });

  /** Song time at the last frame. */
  let last = 0;
  const play = () => void audio.play().catch((e: unknown) => !(e instanceof DOMException && e.name === "AbortError") && setFailed(true));
  const togglePlay = () => (audio.paused ? play() : audio.pause());
  const seek = (t: number) => {
    const to = Math.max(0, Math.min(songEnd(), t));
    audio.currentTime = to;
    last = to; // a jump past the end of the repeat is not playing past it
    setTime(to);
  };
  createEffect(
    on(
      () => props.playFrom,
      (p) => {
        if (!p) return;
        if (audio.readyState >= HTMLMediaElement.HAVE_METADATA) {
          seek(p.at);
          play();
          return;
        }
        // Still loading: onLoaded goes there.
        setTime(p.at);
        resume = true;
      },
      { defer: true }
    )
  );
  const setRate = (rate: number) => {
    audio.playbackRate = rate;
    patch({ rate });
  };
  const toggleLoop = () => {
    if (props.state.loop) return patch({ loop: null });
    const to = Math.min(songEnd(), Math.max(time(), LOOP_SEC));
    const from = Math.max(0, to - LOOP_SEC);
    patch({ loop: { from, to } });
    seek(from);
  };

  let raf = 0;
  const frame = () => {
    raf = requestAnimationFrame(frame);
    if (audio.readyState < HTMLMediaElement.HAVE_METADATA) return; // the other file is loading: its clock is at 0
    const t = audio.currentTime;
    const loop = props.state.loop;
    // Only on passing the end: one can still listen on from after the marked stretch.
    if (loop && last < loop.to && t >= loop.to) audio.currentTime = loop.from;
    last = audio.currentTime;
    setTime(last);
  };

  const onKey = (e: KeyboardEvent) => {
    if (!e.altKey || e.ctrlKey || e.metaKey) return;
    // By position (e.code): Option + letter types another character on a Mac.
    if (e.code === "KeyK") e.repeat || togglePlay();
    else if (e.code === "KeyJ") seek(time() - SKIP_SEC);
    else if (e.code === "KeyL") seek(time() + SKIP_SEC);
    else if (e.code === "KeyR") e.repeat || toggleLoop();
    else if (e.code === "KeyM") e.repeat || markHere();
    else return;
    e.preventDefault();
    e.stopPropagation();
  };

  onMount(() => {
    window.addEventListener("keydown", onKey, true);
    const ro = new ResizeObserver(() => setWidth(wrap.clientWidth));
    ro.observe(wrap);
    onCleanup(() => ro.disconnect());
  });
  onCleanup(() => {
    window.removeEventListener("keydown", onKey, true);
    cancelAnimationFrame(raf);
    audio.pause();
    patch({ at: time() });
  });

  const palette = createMemo(() => (swState.theme(), swState.accent(), readTokens("--tl-")));
  createEffect(() => {
    const tl = palette();
    const w = width();
    const { peaks } = props.track;
    const color = props.source === "vocal" ? tl.waveVocal! : tl.waveMix!;
    const v0 = viewStart();
    const loop = marking() ?? props.state.loop;
    const x = (t: number) => ((t - v0) / VIEW_SEC) * w;

    const ctx = fitCanvas(wave, w, WAVE_H);
    ctx.fillStyle = tl.bg!;
    ctx.fillRect(0, 0, w, WAVE_H);
    if (loop) {
      ctx.fillStyle = tl.clipSelected!;
      ctx.globalAlpha = 0.22;
      ctx.fillRect(x(loop.from), 0, x(loop.to) - x(loop.from), WAVE_H);
      ctx.globalAlpha = 1;
      ctx.fillRect(x(loop.from) - 1, 0, 2, WAVE_H);
      ctx.fillRect(x(loop.to) - 1, 0, 2, WAVE_H);
    }
    ctx.fillStyle = color;
    if (peaks) drawPeaks(ctx, peaks, props.peaksPerSec, v0, v0 + VIEW_SEC, w, (WAVE_H - 12) / 2, (WAVE_H - 20) / 2);
    ctx.fillStyle = tl.rulerText!;
    ctx.font = "10px 'Segoe UI', sans-serif";
    for (let s = Math.max(0, Math.ceil(v0)); s <= Math.min(songEnd(), v0 + VIEW_SEC); s++) {
      ctx.fillRect(Math.round(x(s)), WAVE_H - (s % 5 === 0 ? 7 : 4), 1, 7);
      if (s % 5 === 0) ctx.fillText(`${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`, x(s) + 3, WAVE_H - 2);
    }
    ctx.fillStyle = tl.playhead!;
    ctx.fillRect(Math.round(x(time())), 0, 1.5, WAVE_H);
    const markColor = swState.isDark() ? "#c4adff" : "#5b21b6";
    ctx.font = MARK_FONT;
    props.sections.forEach((s, k) => {
      const at = markAt(k);
      if (at === null || x(at) > w || x(at) < -200) return;
      const px = Math.round(x(at));
      ctx.fillStyle = markColor;
      ctx.fillRect(px - 1, 0, 2, WAVE_H);
      ctx.fillRect(px, 0, ctx.measureText(s.name).width + 10, MARK_H);
      ctx.fillStyle = swState.isDark() ? "#1a1030" : "#ffffff";
      ctx.fillText(s.name, px + 5, MARK_H - 4);
    });

    const o = fitCanvas(overview, w, OVER_H);
    o.fillStyle = tl.overviewBg!;
    o.fillRect(0, 0, w, OVER_H);
    const total = songEnd();
    if (!peaks || total === 0) return;
    if (loop) {
      o.fillStyle = tl.clipSelected!;
      o.globalAlpha = 0.4;
      o.fillRect((loop.from / total) * w, 0, Math.max(2, ((loop.to - loop.from) / total) * w), OVER_H);
      o.globalAlpha = 1;
    }
    o.fillStyle = color;
    drawPeaks(o, peaks, props.peaksPerSec, 0, total, w, OVER_H / 2, OVER_H / 2 - 2);
    o.fillStyle = markColor;
    props.sections.forEach((_, k) => markAt(k) !== null && o.fillRect((markAt(k)! / total) * w - 1, 0, 2, OVER_H));
    o.fillStyle = tl.playhead!;
    o.fillRect((time() / total) * w, 0, 1.5, OVER_H);
  });

  /** The section mark under the pointer: its line, or its flag. */
  const markUnder = (e: PointerEvent): number | null => {
    const ctx = wave.getContext("2d")!;
    ctx.font = MARK_FONT;
    for (let k = props.sections.length - 1; k >= 0; k--) {
      const at = props.sections[k]!.at;
      if (at === null) continue;
      const dx = e.offsetX - ((at - viewStart()) / VIEW_SEC) * width();
      if (Math.abs(dx) <= 4 || (e.offsetY <= MARK_H && dx > 0 && dx < ctx.measureText(props.sections[k]!.name).width + 10)) return k;
    }
    return null;
  };

  // Waveform: click = go there, drag = mark a stretch to repeat, drag a section mark = move it, wheel = scroll. Overview: press or drag = go there.
  let press: { x: number; at: number; view: number; section: number | null } | null = null;
  const onDown = (e: PointerEvent) => {
    if (e.button !== 0) return;
    const view = viewStart();
    press = { x: e.offsetX, at: view + (e.offsetX / width()) * VIEW_SEC, view, section: markUnder(e) };
    wave.setPointerCapture(e.pointerId);
  };
  const onMove = (e: PointerEvent) => {
    if (!press) return void setOverMark(markUnder(e) !== null);
    if (!marking() && !dragMark() && Math.abs(e.offsetX - press.x) < 4) return;
    if (press.section !== null) {
      const [from, to] = markRange(props.sections, press.section, songEnd());
      const at = props.sections[press.section]!.at! + ((e.offsetX - press.x) / width()) * VIEW_SEC;
      return void setDragMark({ k: press.section, at: Math.max(from, Math.min(to, at)), view: press.view });
    }
    const t = Math.max(0, Math.min(songEnd(), press.view + (e.offsetX / width()) * VIEW_SEC));
    setMarking({ from: Math.max(0, Math.min(press.at, t)), to: Math.max(press.at, t), view: press.view });
  };
  /** Also alone, when the browser takes the pointer away: an unfinished drag changes nothing. */
  const endDrag = () => {
    press = null;
    setMarking(null);
    setDragMark(null);
  };
  const onUp = () => {
    const m = marking();
    const moved = dragMark();
    if (moved) props.onMarkSection(props.sections[moved.k]!.lineNo, moved.at);
    else if (press && !m) seek(press.section === null ? press.at : props.sections[press.section]!.at!);
    if (m && m.to - m.from >= MIN_LOOP_SEC) {
      patch({ loop: { from: m.from, to: m.to } });
      seek(m.from);
    }
    endDrag();
  };
  let scrubbing = false;
  const scrub = (e: PointerEvent) => scrubbing && seek((e.offsetX / width()) * songEnd());

  return (
    // A press here leaves the cursor in the text.
    <div class="daw-listen" ref={wrap} onMouseDown={(e) => e.preventDefault()}>
      <audio
        ref={audio}
        src={props.track.url}
        onLoadedMetadata={onLoaded}
        onError={() => setFailed(true)}
        onPlay={() => {
          setPlaying(true);
          last = audio.currentTime;
          cancelAnimationFrame(raf);
          raf = requestAnimationFrame(frame);
        }}
        onPause={() => {
          setPlaying(false);
          cancelAnimationFrame(raf);
        }}
      />
      <div class="daw-listen-controls">
        <button class="win-button ds-btn-icon" title={`Back ${SKIP_SEC} s (Alt+J)`} onClick={() => seek(time() - SKIP_SEC)}>
          <i class="bi bi-rewind-fill" />
        </button>
        <button class="win-button ds-btn-icon" classList={{ active: playing() }} title="Play / pause (Alt+K)" onClick={togglePlay}>
          <i class={`bi bi-${playing() ? "pause-fill" : "play-fill"}`} />
        </button>
        <button class="win-button ds-btn-icon" title={`Forward ${SKIP_SEC} s (Alt+L)`} onClick={() => seek(time() + SKIP_SEC)}>
          <i class="bi bi-fast-forward-fill" />
        </button>
        <span class="daw-lcd daw-listen-time">
          <span class="daw-lcd-glass">
            <LcdDigits class="daw-lcd-main" text={formatTimecode(time())} />
          </span>
        </span>
        <button
          class="win-button ds-btn-sm"
          classList={{ active: props.state.loop !== null }}
          aria-pressed={props.state.loop !== null}
          title={props.state.loop ? "Stop repeating (Alt+R)" : `Repeat the last ${LOOP_SEC} s (Alt+R), or drag over the waveform to mark what repeats`}
          onClick={toggleLoop}
        >
          <i class="bi bi-repeat" /> Repeat
        </button>
        <span class="daw-listen-group" role="group" aria-label="Speed">
          <For each={RATES}>
            {(r) => (
              <button class="win-button ds-btn-sm" classList={{ active: props.state.rate === r }} aria-pressed={props.state.rate === r} title="Speed, at the same pitch" onClick={() => setRate(r)}>
                {r * 100}%
              </button>
            )}
          </For>
        </span>
        <span class="daw-listen-group" role="group" aria-label="What you hear">
          <For each={SOURCES}>
            {(s) => (
              <button class="win-button ds-btn-sm" classList={{ active: props.source === s.id }} aria-pressed={props.source === s.id} disabled={!props.has(s.id)} onClick={() => setSource(s.id)}>
                <i class={`bi bi-${s.icon}`} /> {s.label}
              </button>
            )}
          </For>
        </span>
        <span class="daw-listen-keys daw-tempo-keys">
          <Show when={!failed()} fallback={<span class="daw-warn">The browser cannot play this file.</span>}>
            <kbd>Alt</kbd>+<kbd>K</kbd> play · <kbd>J</kbd> <kbd>L</kbd> ±{SKIP_SEC} s · <kbd>R</kbd> repeat · <kbd>M</kbd> mark section
          </Show>
        </span>
      </div>
      <div class="daw-tempo-wave">
        <canvas
          ref={wave}
          class="daw-listen-wave"
          classList={{ "daw-listen-wave--mark": overMark() }}
          title={overMark() ? "Drag to move the section" : "Click to go there, drag to mark what repeats"}
          onPointerDown={onDown}
          onPointerMove={onMove}
          onPointerUp={onUp}
          onPointerCancel={endDrag}
          onWheel={(e) => {
            e.preventDefault();
            seek(time() + ((e.deltaY || e.deltaX) / width()) * VIEW_SEC);
          }}
        />
        <canvas
          ref={overview}
          class="daw-tempo-overview"
          onPointerDown={(e) => {
            scrubbing = e.button === 0;
            overview.setPointerCapture(e.pointerId);
            scrub(e);
          }}
          onPointerMove={scrub}
          onPointerUp={() => (scrubbing = false)}
          onPointerCancel={() => (scrubbing = false)}
        />
        <Show when={!props.track.peaks}>
          <div class="daw-tempo-loading">Reading the audio…</div>
        </Show>
      </div>
      <div class="daw-listen-sections">
        <Show
          when={props.sections.length > 0}
          fallback={<span class="daw-muted">Type headers such as [Verse 1] in the lyrics to mark where each section starts.</span>}
        >
          <button
            class="win-button ds-btn-sm"
            disabled={nextToMark() === null}
            title="Mark where this section starts, roughly: within 5 seconds is enough, and you can leave sections out (Alt+M)"
            onClick={markHere}
          >
            <i class="bi bi-bookmark-plus" /> {nextToMark() === null ? "Mark section" : `${props.sections[nextToMark()!]!.name} starts here`}
          </button>
          <For each={props.sections}>
            {(s, k) => (
              <Show
                when={markAt(k()) !== null}
                fallback={<span class="daw-section-mark daw-section-mark--none" title="Not marked: the aligner finds it by itself">{s.name}</span>}
              >
                <span class="daw-section-mark">
                  <button title={`Go to ${s.name}`} onClick={() => seek(markAt(k())!)}>
                    {s.name} <b>{formatSectionTime(markAt(k())!)}</b>
                  </button>
                  <button title={`Remove the mark of ${s.name}`} aria-label={`Remove the mark of ${s.name}`} onClick={() => props.onMarkSection(s.lineNo, null)}>
                    <i class="bi bi-x" />
                  </button>
                </span>
              </Show>
            )}
          </For>
        </Show>
      </div>
    </div>
  );
}
