// packages/lyricsync/web/src/components/wizard/TempoStep.tsx
// Tempo, tempo changes and first downbeat for the new-song wizard: the mix's waveform with the beat grid the current values give, a
// tap pad (Space) that measures the tempo (taps go to the hits of the song; a song that drifts gets the time of every tapped bar), bar
// lines to drag onto the music, tempo changes put at the play position, and the first downbeat ("1" of the first bar) set by the first
// tap, double-click, drag or the D key.
import { createEffect, createMemo, createSignal, For, Index, onCleanup, onMount, Show } from "solid-js";
import { floorIndex, formatTimecode } from "../../lib/doc-edit";
import { barsGrid, MAX_BPM, MIN_BPM, parseTempoRows, tempoAt, tempoGrid, tempoOfDraggedBeat, type TempoRow } from "../../lib/tempo-grid";
import { LcdDigits } from "soulwindow/solid/pro";
import { readTokens } from "soulwindow/runtime";
import { persistedSignal } from "../../lib/persisted-signal";
import { addTap, drifts, MAX_TAP_GAP, MIN_TAPS, tapGrid, type TapGrid, type TappedBar } from "../../lib/tap-tempo";
import type { Hit } from "../../lib/hits";
import { drawPeaks, fitCanvas } from "../../lib/wave";
import { swState } from "../../soulwindow";

export interface TempoStepProps {
  mixUrl: string | null;
  /** Mix peaks at PEAKS_PER_SEC, or undefined while decoding. */
  peaks: Float32Array | undefined;
  bpm: string;
  onBpm: (v: string) => void;
  downbeat: string;
  onDownbeat: (v: string) => void;
  /** Tempo changes after the start of the song, as typed. */
  changes: TempoRow[];
  onChanges: (rows: TempoRow[]) => void;
  /** Exact BPM is on: no beat tracker, so tempo changes and tapped bars are not used. */
  exact: boolean;
  /** The hits of the mix, or null while they are being looked for (or cannot be). */
  hits: Hit[] | null;
  /** Taps on the song for its starting tempo, in song time. The wizard makes `tapped` and `bars` of them and sets the BPM and the downbeat. */
  taps: number[];
  onTaps: (taps: number[]) => void;
  tapped: TapGrid | null;
  /** The bars that follow the taps; empty with one BPM for the whole song. */
  bars: TappedBar[];
  follow: boolean;
  onFollow: (v: boolean) => void;
  snap: boolean;
  onSnap: (v: boolean) => void;
  /** Halves or doubles the starting tempo, and the beats per tap with it. */
  onScale: (factor: number) => void;
}

export const TEMPO_PEAKS_PER_SEC = 100;
const VIEW_SEC = 8;
/** A tap more than this after the previous one starts a new measurement, before the 4th tap. */
const TAP_RESET_MS = 2000;
/** The click is silent this long after a tap, so one taps to the song and not to the click. */
const CLICK_REST_MS = 1500;
/** Clicks are scheduled this far ahead (seconds), so they are on the beat and not on a screen frame. */
const CLICK_AHEAD_S = 0.12;
/** Taps shown in the early / late plot. */
const PLOT_TAPS = 32;

/** A measurement that is not of the song's starting tempo: tapped without the song (wall clock, seconds), or for a tempo change. */
interface TapRun {
  clock: "song" | "wall";
  /** tapTarget() when the measurement started. */
  target: number;
  taps: number[];
}

export function TempoStep(props: TempoStepProps) {
  let audio!: HTMLAudioElement;
  let canvas!: HTMLCanvasElement;
  let overview!: HTMLCanvasElement;
  let wrap!: HTMLDivElement;
  let audioCtx: AudioContext | null = null;
  const [time, setTime] = createSignal(0);
  const [duration, setDuration] = createSignal(0);
  const [playing, setPlaying] = createSignal(false);
  const [tapRun, setTapRun] = createSignal<TapRun | null>(null);
  const [flash, setFlash] = createSignal(0);
  const [click, setClick] = persistedSignal("lyricsync.wizard.metronomeClick", true);
  const [width, setWidth] = createSignal(600);

  const bpmNum = () => Number(props.bpm);
  const downbeatNum = () => (props.downbeat.trim() === "" ? null : Number(props.downbeat));

  const parsed = createMemo(() => parseTempoRows(props.changes));
  const changesUsed = () => (props.exact ? [] : parsed().changes);
  const songEnd = createMemo(() => duration() || (props.peaks ? props.peaks.length / TEMPO_PEAKS_PER_SEC : 0));
  /** The beat grid of the tempo, its changes and the first downbeat, or null while one of them is missing or invalid. */
  const grid = createMemo(() => {
    const d = downbeatNum();
    const b = bpmNum();
    if (d === null || !(d >= 0) || !(b >= MIN_BPM && b <= MAX_BPM) || parsed().error !== null || songEnd() === 0) return null;
    return props.bars.length > 0 ? barsGrid(props.bars, b, changesUsed(), songEnd()) : tempoGrid(d, b, changesUsed(), songEnd());
  });

  /** Beat index at t from the grid (0 = the first downbeat), or null without a grid. */
  const beatAt = (t: number) => {
    const g = grid();
    return g === null ? null : floorIndex(g.times, t + 1e-6) - g.first;
  };

  const setRow = (i: number, patch: Partial<TempoRow>) => props.onChanges(props.changes.map((r, j) => (j === i ? { ...r, ...patch } : r)));
  const addChange = () => {
    const current = tempoAt(time(), bpmNum(), parsed().changes);
    props.onChanges([...props.changes, { at: time().toFixed(3), bpm: current >= MIN_BPM ? String(current) : "" }]);
  };
  /** Index of the change in force at the play position, or -1 while the starting tempo is. */
  const tapTarget = () => {
    let best = -1;
    for (const [i, r] of props.changes.entries()) {
      const at = r.at.trim() === "" ? NaN : Number(r.at);
      if (at > 0 && at <= time() && (best < 0 || at > Number(props.changes[best]!.at))) best = i;
    }
    return best;
  };
  const tapTargetLabel = () => (tapTarget() < 0 ? "the starting tempo" : `the tempo change at ${props.changes[tapTarget()]!.at} s`);

  const runGrid = createMemo(() => {
    const run = tapRun();
    return run ? tapGrid(run.taps, props.snap && run.clock === "song" ? (props.hits ?? []) : []) : null;
  });
  /** What the readout is about: the run that was tapped last, else the taps of the starting tempo. */
  const shown = () => (tapRun() ? { grid: runGrid(), count: tapRun()!.taps.length } : { grid: props.tapped, count: props.taps.length });
  const resetTaps = () => {
    lastTap = null;
    if (tapRun()) setTapRun(null);
    else props.onTaps([]);
  };

  // Song clock for taps: the play position extrapolated with the wall clock from the last play/seek, so taps are not
  // quantized to the media element's currentTime updates.
  let clockAt = { perf: 0, song: 0 };
  const anchorClock = () => (clockAt = { perf: performance.now(), song: audio.currentTime });
  const songNow = () => clockAt.song + ((performance.now() - clockAt.perf) / 1000) * audio.playbackRate;

  let lastTap: { wall: number; at: number } | null = null;
  const tap = () => {
    const wall = performance.now();
    const clock = playing() ? "song" : "wall";
    const target = tapTarget();
    const at = clock === "song" ? songNow() : wall / 1000;
    const pause = lastTap !== null && wall - lastTap.wall > TAP_RESET_MS;
    const previous = pause ? null : (lastTap?.at ?? null);
    lastTap = { wall, at };
    dropClicks();
    setFlash(flash() + 1);
    if (clock === "song" && target < 0) {
      setTapRun(null);
      props.onTaps(addTap(pause && props.taps.length < MIN_TAPS ? [] : props.taps, at, previous));
      return;
    }
    const run = tapRun();
    const goOn = run !== null && run.clock === clock && run.target === target && !(pause && (clock === "wall" || run.taps.length < MIN_TAPS));
    setTapRun({ clock, target, taps: goOn ? addTap(run.taps, at, previous) : [at] });
    const grid = runGrid();
    if (!grid) return;
    if (target >= 0) setRow(target, { bpm: String(grid.steadyBpm) });
    else {
      // Without the song there are only beats to count: they replace what was tapped on it.
      if (props.taps.length > 0) props.onTaps([]);
      props.onBpm(String(grid.steadyBpm));
    }
  };
  const scale = (factor: number) => {
    props.onScale(factor);
    // Beats counted without the song have given their tempo: the next tap starts a new count instead of bringing the old tempo back.
    if (tapRun()?.clock === "wall" && tapRun()!.target < 0) resetTaps();
  };
  /** How early (negative) or late each of the last taps was, around the tapper's own average, in ms. */
  const tapPlot = createMemo(() => {
    const { grid } = shown();
    if (!grid) return [];
    const beat = 60 / grid.steadyBpm;
    const off = grid.taps.map((t) => ({ ms: 1000 * (t.tapped - (grid.late === null ? grid.origin + beat * t.beat : t.at + grid.late)), snapped: t.snapped }));
    return off.slice(-PLOT_TAPS);
  });
  const plotRange = () => Math.max(50, ...tapPlot().map((p) => Math.abs(p.ms)));
  const advice = () => {
    const { grid, count } = shown();
    if (count === 0) return "Play the song and tap every beat. Start on beat 1 of a bar.";
    if (!grid || grid.taps.length < 8) return "Keep tapping.";
    const pace = drifts(grid) ? `Drifts from ${grid.low.toFixed(0)} to ${grid.high.toFixed(0)} BPM.` : "Steady.";
    if (tapRun()) return pace;
    const end = props.bars.at(-1)?.at;
    if (end !== undefined && grid.taps.at(-1)!.at - end > (MAX_TAP_GAP * 60) / grid.bpm) return `${pace} The taps after ${formatTimecode(end)} are too far from the others to count the beats between: tap through the gap.`;
    const wrongMode = drifts(grid) && !props.exact && !props.follow ? " Follow the song instead." : "";
    if (!props.snap) return pace + wrongMode;
    if (!props.hits) return `${pace}${wrongMode} Looking for hits in the song…`;
    if (grid.late === null) return `${pace}${wrongMode} No clear hits to snap to.`;
    const ms = Math.round(Math.abs(grid.late) * 1000);
    return `${pace}${wrongMode} ${ms < 5 ? "Your taps are on time." : `You tap ${ms} ms ${grid.late > 0 ? "late" : "early"}, corrected.`}`;
  };

  const togglePlay = () => (audio.paused ? void audio.play() : audio.pause());
  const seek = (t: number) => {
    audio.currentTime = Math.max(0, Math.min(duration() || Infinity, t));
    setTime(audio.currentTime);
  };
  const markDownbeat = (t: number) => props.onDownbeat(Math.max(0, t).toFixed(3));

  // Metronome on the grid while playing: the beats of the next moment are scheduled on the audio clock.
  let clicks: OscillatorNode[] = [];
  let clickedTo = 0;
  const clickAt = (when: number, accent: boolean) => {
    const ctx = audioCtx!;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.frequency.value = accent ? 1600 : 1050;
    gain.gain.setValueAtTime(0.25, when);
    gain.gain.exponentialRampToValueAtTime(0.001, when + 0.05);
    osc.connect(gain).connect(ctx.destination);
    osc.start(when);
    osc.stop(when + 0.05);
    osc.onended = () => (clicks = clicks.filter((c) => c !== osc));
    clicks.push(osc);
  };
  const dropClicks = () => {
    for (const c of clicks) c.stop();
    clicks = [];
    clickedTo = 0;
  };
  const scheduleClicks = () => {
    const now = songNow();
    const from = Math.max(now, clickedTo);
    const to = now + CLICK_AHEAD_S;
    clickedTo = to;
    const g = grid();
    if (!click() || g === null || (lastTap !== null && performance.now() - lastTap.wall < CLICK_REST_MS)) return;
    audioCtx ??= new AudioContext();
    for (let i = floorIndex(g.times, from) + 1; i < g.times.length && g.times[i]! <= to; i++) {
      const k = i - g.first;
      if (k >= 0) clickAt(audioCtx.currentTime + g.times[i]! - now, k % 4 === 0);
    }
  };

  let raf = 0;
  const frame = () => {
    setTime(audio.currentTime);
    // The media clock and the wall clock can part (a stall, a busy machine).
    if (Math.abs(songNow() - audio.currentTime) > 0.06) anchorClock();
    scheduleClicks();
    raf = requestAnimationFrame(frame);
  };

  const onKey = (e: KeyboardEvent) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
    const k = e.key.toLowerCase();
    if (k === " ") {
      if (!e.repeat) tap();
    }
    else if (k === "p") togglePlay();
    else if (k === "d") markDownbeat(audio.currentTime);
    else if (k === "r") resetTaps();
    else if (k === "arrowleft") seek(audio.currentTime - 1);
    else if (k === "arrowright") seek(audio.currentTime + 1);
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
    void audioCtx?.close();
  });

  // ── Drawing ─────────────────────────────────────────────────────────────
  const DETAIL_H = 130;
  const OVER_H = 26;
  /** `--tl-*` canvas colours; readTokens reads every stylesheet, so only on a theme or accent change. */
  const palette = createMemo(() => (swState.theme(), swState.accent(), readTokens("--tl-")));
  /** Colours the `--tl-*` tokens have none for: each must read on that theme's waveform background. */
  const marks = () =>
    swState.isDark()
      ? { bar: "rgba(255,195,90,0.9)", beat: "rgba(111,182,255,0.45)", number: "#ffc35a", bar1: "#ffb703", change: "#e879f9" }
      : { bar: "rgba(202,118,8,0.95)", beat: "rgba(0,103,192,0.4)", number: "#92400e", bar1: "#d97706", change: "#c026d3" };

  createEffect(() => {
    const w = width();
    const t = time();
    const peaks = props.peaks;
    const g = grid();
    const ch = changesUsed();
    const d = downbeatNum();
    const tl = palette();
    const mk = marks();

    // Detail: VIEW_SEC around the play position
    const ctx = fitCanvas(canvas, w, DETAIL_H);
    ctx.fillStyle = tl.bg!;
    ctx.fillRect(0, 0, w, DETAIL_H);
    const v0 = t - VIEW_SEC / 2;
    const x = (s: number) => ((s - v0) / VIEW_SEC) * w;
    if (peaks) {
      ctx.fillStyle = tl.waveMix!;
      drawPeaks(ctx, peaks, TEMPO_PEAKS_PER_SEC, v0, v0 + VIEW_SEC, w, DETAIL_H / 2 + 8, DETAIL_H / 2 - 14);
    }
    if (g !== null) {
      for (let i = Math.max(0, floorIndex(g.times, v0)); i < g.times.length && g.times[i]! <= v0 + VIEW_SEC; i++) {
        const k = i - g.first;
        const bx = Math.round(x(g.times[i]!)) + 0.5;
        const bar = ((k % 4) + 4) % 4 === 0;
        ctx.strokeStyle = bar ? mk.bar : mk.beat;
        ctx.lineWidth = bar ? 2 : 1;
        ctx.beginPath();
        ctx.moveTo(bx, 16);
        ctx.lineTo(bx, DETAIL_H);
        ctx.stroke();
        if (bar && k >= 0) {
          ctx.fillStyle = mk.number;
          ctx.font = "600 10px 'Segoe UI', sans-serif";
          ctx.fillText(String(k / 4 + 1), bx + 3, 12);
        }
      }
    }
    // The taps, where they were put: filled when on a hit of the song
    const run = tapRun();
    const taps = run?.clock === "song" ? (runGrid()?.taps ?? run.taps.map((at) => ({ at, snapped: false }))) : (props.tapped?.taps ?? props.taps.map((at) => ({ at, snapped: false })));
    ctx.fillStyle = ctx.strokeStyle = tl.clipPinned!;
    ctx.lineWidth = 1.25;
    for (const p of taps) {
      const px = x(p.at);
      if (px < -6 || px > w + 6) continue;
      ctx.beginPath();
      ctx.moveTo(px, DETAIL_H - 9);
      ctx.lineTo(px - 5, DETAIL_H - 1);
      ctx.lineTo(px + 5, DETAIL_H - 1);
      ctx.closePath();
      if (p.snapped) ctx.fill();
      ctx.stroke();
    }
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = mk.change;
    ctx.fillStyle = mk.change;
    ctx.lineWidth = 1.5;
    ctx.font = "600 10px 'Segoe UI', sans-serif";
    for (const c of ch) {
      const cx = Math.round(x(c.at)) + 0.5;
      if (cx < -60 || cx > w) continue;
      ctx.beginPath();
      ctx.moveTo(cx, 0);
      ctx.lineTo(cx, DETAIL_H);
      ctx.stroke();
      ctx.fillText(`${c.bpm} BPM`, cx + 3, DETAIL_H - 4);
    }
    ctx.setLineDash([]);
    if (d !== null) {
      const fx = x(d);
      ctx.fillStyle = mk.bar1;
      ctx.fillRect(fx - 1, 0, 3, DETAIL_H);
      ctx.beginPath();
      ctx.moveTo(fx + 2, 0);
      ctx.lineTo(fx + 16, 7);
      ctx.lineTo(fx + 2, 14);
      ctx.fill();
    }
    ctx.fillStyle = tl.playhead!;
    ctx.fillRect(Math.round(w / 2), 0, 1.5, DETAIL_H);

    // Overview: whole song, the detail window, the play position
    const o = fitCanvas(overview, w, OVER_H);
    o.fillStyle = tl.overviewBg!;
    o.fillRect(0, 0, w, OVER_H);
    const total = songEnd();
    if (peaks && total > 0) {
      o.fillStyle = tl.waveMix!;
      drawPeaks(o, peaks, TEMPO_PEAKS_PER_SEC, 0, peaks.length / TEMPO_PEAKS_PER_SEC, w, OVER_H / 2, 11);
      const vx = (v0 / total) * w;
      const vw = Math.max(6, (VIEW_SEC / total) * w);
      o.fillStyle = tl.overviewBorder!;
      o.globalAlpha = 0.15;
      o.fillRect(vx, 0, vw, OVER_H);
      o.globalAlpha = 1;
      o.strokeStyle = tl.overviewBorder!;
      o.lineWidth = 1;
      o.strokeRect(vx + 0.5, 0.5, vw - 1, OVER_H - 1);
      o.fillStyle = tl.playhead!;
      o.fillRect((t / total) * w, 0, 1.5, OVER_H);
      if (d !== null) {
        o.fillStyle = mk.bar1;
        o.fillRect((d / total) * w, 0, 2, OVER_H);
      }
      o.fillStyle = mk.change;
      for (const c of ch) o.fillRect((c.at / total) * w, 0, 2, OVER_H);
    }
  });

  // ── Detail interaction: drag = scroll, click = go there, double-click = downbeat, drag the flag = move downbeat, drag a bar line =
  // the tempo that puts it there ──
  interface BarDrag {
    /** Where the bar was, and the tempo it was at. */
    from: number;
    bpm: number;
    changes: ReturnType<typeof changesUsed>;
    rows: TempoRow[];
  }
  let drag: { kind: "pan" | "flag" | "bar"; x0: number; t0: number; moved: boolean; bar: BarDrag | null } | null = null;
  const tAtX = (px: number) => time() - VIEW_SEC / 2 + (px / width()) * VIEW_SEC;
  const near = (t: number, px: number) => Math.abs(((t - (time() - VIEW_SEC / 2)) / VIEW_SEC) * width() - px) < 7;
  const onFlag = (px: number) => downbeatNum() !== null && near(downbeatNum()!, px);
  /** The bar line under the pointer that sets a tempo when dragged. Tapped bars are where the song has them, so they stay. */
  const barAtX = (px: number): number | null => {
    const g = grid();
    if (g === null || props.bars.length > 0) return null;
    for (let i = ((g.first % 4) + 4) % 4; i < g.times.length; i += 4) {
      const t = g.times[i]!;
      if (near(t, px) && tempoOfDraggedBeat(downbeatNum()!, bpmNum(), changesUsed(), t, t)) return t;
    }
    return null;
  };
  const dragBar = (b: BarDrag, to: number) => {
    const fit = tempoOfDraggedBeat(downbeatNum()!, b.bpm, b.changes, b.from, to);
    if (!fit) return;
    // A whole number when the pointer cannot tell it from the exact one.
    const next = tempoOfDraggedBeat(downbeatNum()!, b.bpm, b.changes, b.from, to + VIEW_SEC / width());
    const whole = Math.round(fit.bpm);
    const bpm = next && Math.abs(whole - fit.bpm) <= Math.abs(next.bpm - fit.bpm) ? String(whole) : fit.bpm.toFixed(3);
    if (fit.change < 0) props.onBpm(bpm);
    else {
      const at = b.changes[fit.change]!.at;
      props.onChanges(b.rows.map((r) => (Number(r.at) === at ? { ...r, bpm } : r)));
    }
  };
  const onDown = (e: PointerEvent) => {
    const from = onFlag(e.offsetX) ? null : barAtX(e.offsetX);
    const bar = from === null ? null : { from, bpm: bpmNum(), changes: changesUsed(), rows: props.changes };
    if (bar) audio.pause(); // the view follows the play position, and the bar has to stay under the pointer
    drag = { kind: onFlag(e.offsetX) ? "flag" : bar ? "bar" : "pan", x0: e.clientX, t0: time(), moved: false, bar };
    canvas.setPointerCapture(e.pointerId);
  };
  const onMove = (e: PointerEvent) => {
    const resize = drag ? drag.kind !== "pan" : onFlag(e.offsetX) || barAtX(e.offsetX) !== null;
    canvas.style.cursor = resize ? "ew-resize" : drag ? "grabbing" : "grab";
    if (!drag) return;
    const dx = e.clientX - drag.x0;
    if (Math.abs(dx) > 2) drag.moved = true;
    if (drag.kind === "pan") seek(drag.t0 - (dx / width()) * VIEW_SEC);
    else if (drag.kind === "flag") markDownbeat(tAtX(e.offsetX));
    else if (drag.moved) dragBar(drag.bar!, drag.bar!.from + (dx / width()) * VIEW_SEC);
  };
  const onUp = (e: PointerEvent) => {
    if (drag && !drag.moved && drag.kind !== "flag") seek(tAtX(e.offsetX));
    drag = null;
  };

  // ── Overview: press and drag like the editor's overview bar. Grabbing the view window keeps the grab point under the
  // pointer; pressing outside it centres the view (the play position) there.
  let overGrab: number | null = null;
  const overT = (e: PointerEvent) => (e.offsetX / width()) * songEnd();
  const onOverDown = (e: PointerEvent) => {
    if (e.button !== 0 || songEnd() === 0) return;
    const t = overT(e);
    overGrab = Math.abs(t - time()) <= VIEW_SEC / 2 ? t - time() : 0;
    overview.setPointerCapture(e.pointerId);
    overview.style.cursor = "grabbing";
    seek(t - overGrab);
  };
  const onOverMove = (e: PointerEvent) => {
    if (overGrab !== null) seek(overT(e) - overGrab);
  };
  const onOverUp = () => {
    overGrab = null;
    overview.style.cursor = "";
  };

  const lightBeat = () => {
    const b = beatAt(time());
    return b === null || b < 0 ? -1 : b % 4;
  };

  return (
    <div class="daw-tempo">
      <audio
        ref={audio}
        src={props.mixUrl ?? undefined}
        onPlay={() => {
          setPlaying(true);
          anchorClock();
          raf = requestAnimationFrame(frame);
        }}
        onPlaying={anchorClock}
        onSeeked={() => {
          anchorClock();
          dropClicks();
        }}
        onRateChange={anchorClock}
        onPause={() => {
          setPlaying(false);
          cancelAnimationFrame(raf);
          dropClicks();
        }}
        onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)}
      />

      <div class="daw-tempo-wave" ref={wrap}>
        <canvas ref={canvas} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onDblClick={(e) => markDownbeat(tAtX(e.offsetX))} />
        <canvas ref={overview} class="daw-tempo-overview" onPointerDown={onOverDown} onPointerMove={onOverMove} onPointerUp={onOverUp} onPointerCancel={onOverUp} />
        <Show when={!props.peaks}>
          <div class="daw-tempo-loading">Reading the mix…</div>
        </Show>
      </div>

      <div class="daw-tempo-transport">
        <button class="daw-tbtn daw-tbtn-play" classList={{ "daw-on": playing() }} title="Play / pause (P)" onClick={(e) => { togglePlay(); e.currentTarget.blur(); }}>
          <i class={`bi bi-${playing() ? "pause-fill" : "play-fill"}`} />
        </button>
        <span class="daw-lcd daw-wizard-time">
          <span class="daw-lcd-glass">
            <LcdDigits class="daw-lcd-main" text={formatTimecode(time())} />
          </span>
        </span>
        <div class="daw-beat-lights">
          <For each={[0, 1, 2, 3]}>{(i) => <span class="daw-beat-light" classList={{ "daw-beat-light--on": lightBeat() === i, "daw-beat-light--one": i === 0 }}>{i + 1}</span>}</For>
        </div>
        <button class="win-button" classList={{ active: click() }} title="Click on the grid while playing (silent while you tap)" onClick={(e) => { setClick(!click()); e.currentTarget.blur(); }}>
          <i class="bi bi-bell-fill" /> Click
        </button>
        <span class="daw-wizard-note daw-tempo-hint">Drag to scroll · click to jump · double-click to put beat 1 there</span>
      </div>

      <div class="daw-tempo-cards">
        <section class="daw-tempo-card">
          <header class="daw-section-title">Tempo</header>
          <button class="daw-tap-pad" classList={{ "daw-tap-pad--flash": flash() % 2 === 1, "daw-tap-pad--flash2": flash() > 0 && flash() % 2 === 0 }} onPointerDown={(e) => { e.preventDefault(); tap(); }}>
            <span class="daw-tap-label">TAP</span>
            <span class="daw-tap-key">Space</span>
          </button>
          <div class="daw-tap-readout">
            <div class="daw-tap-bpm">{shown().grid ? (props.follow && !tapRun() && drifts(shown().grid!) ? shown().grid!.bpm.toFixed(1) : shown().grid!.steadyBpm) : "—"}</div>
            <div class="daw-tap-meta">
              {shown().count} tap{shown().count === 1 ? "" : "s"}
              <Show when={shown().grid}>{(g) => ` · ±${g().error.toFixed(2)}`}</Show>
              <div>{advice()}</div>
            </div>
            <div class="daw-tap-plot" role="img" aria-label="How early or late each tap was" title="Each dot is a tap: above the line early, below it late. Filled: on a hit of the song.">
              <For each={tapPlot()}>{(p) => <span classList={{ "daw-tap-plot--snapped": p.snapped }} style={{ top: `${50 + (p.ms / plotRange()) * 42}%` }} />}</For>
            </div>
          </div>
          <div class="daw-field">
            <span>The song</span>
            <button class="win-button ds-btn-sm" classList={{ active: props.follow && !props.exact }} aria-pressed={props.follow && !props.exact} disabled={props.exact} title="Every tapped bar is put where the song has it: for live music and other songs that drift" onClick={() => props.onFollow(true)}>
              Follow the song
            </button>
            <button class="win-button ds-btn-sm" classList={{ active: !props.follow || props.exact }} aria-pressed={!props.follow || props.exact} title="One tempo from the first to the last bar" onClick={() => props.onFollow(false)}>
              One BPM
            </button>
            <button class="win-button ds-btn-sm" classList={{ active: props.snap }} aria-pressed={props.snap} title="Put the taps on the drum hits and notes of the song" onClick={() => props.onSnap(!props.snap)}>
              <i class="bi bi-magnet-fill" /> Snap to hits
            </button>
          </div>
          <div class="daw-field">
            <span>BPM</span>
            <input class="daw-num" value={props.bpm} onInput={(e) => props.onBpm(e.currentTarget.value)} />
            <button class="win-button ds-btn-sm" title="Half tempo" onClick={() => scale(0.5)}>×½</button>
            <button class="win-button ds-btn-sm" title="Double tempo" onClick={() => scale(2)}>×2</button>
            <button class="win-button ds-btn-sm" title="Clear the taps (R)" onClick={resetTaps}>Reset</button>
          </div>
          <p class="daw-wizard-note">
            Tap along while the song plays; the click comes in when you stop, so you can check the grid. The first tap is beat 1 unless you set the
            first downbeat yourself. A skipped beat is fine; to correct a part, go back and tap over it. Tapping sets {tapTargetLabel()}.
          </p>
          <p class="daw-wizard-note">
            <Show when={props.bars.length > 0} fallback="Without tapping: type a rough BPM, set beat 1, then drag a gold bar line onto the music. The further it is from beat 1, the finer the tempo.">
              {props.bars.length} bar{props.bars.length === 1 ? " follows" : "s follow"} your taps, and the beat tracker keeps to them. After your last tap it follows the music by itself.
            </Show>
          </p>
        </section>

        <section class="daw-tempo-card">
          <header class="daw-section-title">First downbeat (optional)</header>
          <p class="daw-wizard-note">
            Beat <b>1</b> of the first full bar. It decides which beat counts as "1"; your first tap sets it, and without either the tracker guesses. To set it yourself, play and press <kbd>D</kbd> on the
            first strong beat, or double-click the waveform there; drag the gold flag to fine-tune.
          </p>
          <div class="daw-btn-row">
            <button class="win-button primary" onClick={(e) => { markDownbeat(time()); e.currentTarget.blur(); }}>
              <i class="bi bi-flag-fill" /> Beat 1 here (D)
            </button>
            <button class="win-button" disabled={downbeatNum() === null} onClick={() => seek((downbeatNum() ?? 0) - 1)}>
              <i class="bi bi-skip-backward-fill" /> Go to it
            </button>
          </div>
          <div class="daw-field">
            <span>Time (s)</span>
            <button class="win-button ds-btn-icon" title="−10 ms" disabled={downbeatNum() === null} onClick={() => markDownbeat((downbeatNum() ?? 0) - 0.01)}>
              <i class="bi bi-chevron-left" />
            </button>
            <input class="daw-num" placeholder="not set" value={props.downbeat} onInput={(e) => props.onDownbeat(e.currentTarget.value)} />
            <button class="win-button ds-btn-icon" title="+10 ms" disabled={downbeatNum() === null} onClick={() => markDownbeat((downbeatNum() ?? 0) + 0.01)}>
              <i class="bi bi-chevron-right" />
            </button>
            <button class="win-button ds-btn-sm" disabled={downbeatNum() === null} onClick={() => props.onDownbeat("")}>Clear</button>
          </div>
          <p class="daw-wizard-note">With both set, the gold bar lines and the click should land on the music. If they drift, the tempo is off.</p>
        </section>

        <section class="daw-tempo-card">
          <header class="daw-section-title">Tempo changes (optional)</header>
          <p class="daw-wizard-note">
            If the song changes tempo (a bridge in double time, a slower outro), play to the first beat of the new tempo and add a change there. The grid
            then follows it, and the beat tracker expects that tempo from then on. Tap along to set a change's tempo.
          </p>
          <div class="daw-btn-row">
            <button class="win-button primary" onClick={(e) => { addChange(); e.currentTarget.blur(); }}>
              <i class="bi bi-plus-lg" /> Tempo change here
            </button>
          </div>
          <Index each={props.changes}>
            {(r, i) => (
              <div class="daw-field">
                <span>At (s)</span>
                <input class="daw-num" value={r().at} onInput={(e) => setRow(i, { at: e.currentTarget.value })} />
                <span>BPM</span>
                <input class="daw-num" value={r().bpm} onInput={(e) => setRow(i, { bpm: e.currentTarget.value })} />
                <button class="win-button ds-btn-icon" title="Go there" disabled={!(Number(r().at) > 0)} onClick={() => seek(Number(r().at))}>
                  <i class="bi bi-skip-backward-fill" />
                </button>
                <button class="win-button ds-btn-icon" title="Remove" onClick={() => props.onChanges(props.changes.filter((_, j) => j !== i))}>
                  <i class="bi bi-x-lg" />
                </button>
              </div>
            )}
          </Index>
          <Show when={parsed().error}>
            <p class="daw-wizard-note daw-warn">{parsed().error}</p>
          </Show>
        </section>
      </div>
      <div class="daw-wizard-note daw-tempo-keys">
        <kbd>Space</kbd> tap · <kbd>P</kbd> play/pause · <kbd>D</kbd> beat 1 here · <kbd>←</kbd><kbd>→</kbd> ±1 s · <kbd>R</kbd> reset taps
      </div>
    </div>
  );
}
