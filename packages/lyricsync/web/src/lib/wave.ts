// packages/lyricsync/web/src/lib/wave.ts
// Canvas helpers of the new-song wizard's waveforms (the tempo step and the lyrics step's player).

/** Sizes a canvas to `w` x `h` CSS pixels at the screen's resolution, cleared; drawing is in CSS pixels. */
export function fitCanvas(c: HTMLCanvasElement, w: number, h: number): CanvasRenderingContext2D {
  const dpr = window.devicePixelRatio || 1;
  c.width = Math.floor(w * dpr);
  c.height = Math.floor(h * dpr);
  c.style.width = `${w}px`;
  c.style.height = `${h}px`;
  const ctx = c.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

/** Draws the peaks of [t0, t1] seconds over the width `w`, mirrored around `mid`, `amp` pixels for a peak of 1, in the fill colour. */
export function drawPeaks(ctx: CanvasRenderingContext2D, peaks: Float32Array, perSec: number, t0: number, t1: number, w: number, mid: number, amp: number): void {
  const step = ((t1 - t0) * perSec) / w;
  for (let px = 0; px < w; px++) {
    const from = t0 * perSec + px * step;
    if (from + step <= 0 || from >= peaks.length) continue;
    const a = Math.max(0, Math.floor(from));
    const b = Math.min(peaks.length, Math.max(a + 1, Math.floor(from + step)));
    let m = 0;
    for (let i = a; i < b; i++) if (peaks[i]! > m) m = peaks[i]!;
    ctx.fillRect(px, mid - m * amp, 1, m * amp * 2);
  }
}
