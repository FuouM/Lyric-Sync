// packages/lyricsync/web/src/lib/spectrogram-cache.ts
// Spectrograms of decoded audio, computed in a worker the first time they are asked for and kept until the song is closed.
import { createSignal, type Accessor } from "solid-js";
import type { Spectrogram } from "./spectrogram";
import type { SpectrogramReply, SpectrogramRequest } from "./spectrogram.worker";

/** All channels averaged into a new array (the caller may transfer it). */
function mixDown(buffer: AudioBuffer): Float32Array<ArrayBuffer> {
  const out = new Float32Array(buffer.length);
  const n = buffer.numberOfChannels;
  for (let c = 0; c < n; c++) {
    const ch = buffer.getChannelData(c);
    for (let i = 0; i < out.length; i++) out[i]! += ch[i]! / n;
  }
  return out;
}

export class SpectrogramCache {
  private worker: Worker | null = null;
  private entries = new Map<AudioBuffer, Accessor<Spectrogram | undefined>>();
  private pending = new Map<number, (s: Spectrogram) => void>();
  private nextId = 0;

  constructor(private onError: (message: string) => void) {}

  /** Reactive: undefined until the worker is done (the first call starts it). */
  get(buffer: AudioBuffer): Spectrogram | undefined {
    let entry = this.entries.get(buffer);
    if (!entry) {
      const [value, setValue] = createSignal<Spectrogram | undefined>();
      entry = value;
      this.entries.set(buffer, entry);
      const id = this.nextId++;
      this.pending.set(id, setValue);
      const samples = mixDown(buffer);
      const request: SpectrogramRequest = { id, samples, sampleRate: buffer.sampleRate };
      this.startWorker().postMessage(request, [samples.buffer]);
    }
    return entry();
  }

  /** Forgets every spectrogram and stops the running work. */
  clear() {
    this.worker?.terminate();
    this.worker = null;
    this.entries.clear();
    this.pending.clear();
  }

  private startWorker(): Worker {
    if (this.worker) return this.worker;
    const worker = new Worker(new URL("./spectrogram.worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (e: MessageEvent<SpectrogramReply>) => {
      this.pending.get(e.data.id)?.(e.data.spectrogram);
      this.pending.delete(e.data.id);
    };
    worker.onerror = (e) => this.onError(e.message || "the worker did not start");
    this.worker = worker;
    return worker;
  }
}
