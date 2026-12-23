// packages/lyricsync/web/src/lib/spectrogram.worker.ts
// Computes spectrograms off the main thread, one request at a time (see spectrogram-cache.ts).
import { computeSpectrogram, type Spectrogram } from "./spectrogram";

export interface SpectrogramRequest {
  id: number;
  samples: Float32Array<ArrayBuffer>;
  sampleRate: number;
}

export interface SpectrogramReply {
  id: number;
  spectrogram: Spectrogram;
}

self.onmessage = (e: MessageEvent<SpectrogramRequest>) => {
  const { id, samples, sampleRate } = e.data;
  const spectrogram = computeSpectrogram(samples, sampleRate);
  const reply: SpectrogramReply = { id, spectrogram };
  self.postMessage(reply, { transfer: [spectrogram.data.buffer] });
};
