// src/formats/vsq.ts
// VOCALOID2 .vsq files: a Standard MIDI file whose tracks carry an INI-like text (Shift_JIS), cut into text events "DM:<n>:<text>".
// The note times are absolute ticks of the MIDI file, so the tempo map of the file gives their seconds. The pre-measure bars count.
// VOCALOID3 and later (.vsqx, .vpr) are other formats.
// No Node or Bun imports: the editor's browser code can use this module too.
import { parseMidi, type Midi } from "./midi.ts";

export interface VsqNote {
  /** Start tick from the start of the file (the pre-measure included). */
  tick: number;
  /** Length in ticks. */
  len: number;
  /** MIDI note number (Note#). */
  pitch: number;
  /** The lyric, usually one kana. */
  lyric: string;
  /** The VOCALOID phonemes, separated by spaces ("k a"). */
  phonemes: string;
  /** 0..127. */
  dynamics: number;
}

export interface VsqTrack {
  name: string;
  /** Sorted by tick. */
  notes: VsqNote[];
}

export interface Vsq {
  /** The MIDI file: tempo map, time signatures and `midiTickToSeconds`. */
  midi: Midi;
  /** Bars before bar 1 of the song (PreMeasure). */
  preMeasure: number;
  /** The vocal tracks (the master track is not one of them). */
  tracks: VsqTrack[];
}

type Section = Map<string, string>;

/** The text of one track: the text events in order, without their "DM:<n>:" prefix. A character can span two events. */
function trackText(events: readonly Uint8Array[]): string {
  const bodies = events.map((b) => {
    if (b[0] !== 0x44 || b[1] !== 0x4d || b[2] !== 0x3a) return b.subarray(0, 0);
    return b.subarray(b.indexOf(0x3a, 3) + 1);
  });
  const all = new Uint8Array(bodies.reduce((n, b) => n + b.length, 0));
  let at = 0;
  for (const b of bodies) {
    all.set(b, at);
    at += b.length;
  }
  return new TextDecoder("shift_jis").decode(all);
}

function sectionsOf(text: string): Map<string, Section> {
  const sections = new Map<string, Section>();
  let cur: Section | null = null;
  for (const line of text.split(/\r?\n/)) {
    const head = /^\[(.+)\]$/.exec(line);
    if (head) {
      cur = new Map();
      sections.set(head[1]!, cur);
      continue;
    }
    const eq = line.indexOf("=");
    if (cur && eq > 0) cur.set(line.slice(0, eq), line.slice(eq + 1));
  }
  return sections;
}

function int(section: Section, key: string, where: string): number {
  const value = section.get(key);
  const n = value === undefined || value === "" ? Number.NaN : Number(value);
  if (!Number.isInteger(n)) throw new Error(`VSQ: ${where} ${key} must be an integer (got ${value ?? "nothing"}).`);
  return n;
}

function trackNotes(sections: ReadonlyMap<string, Section>, track: string): VsqNote[] {
  const events = sections.get("EventList");
  if (!events) throw new Error(`VSQ: ${track} has no [EventList].`);
  const notes: VsqNote[] = [];
  for (const [key, ids] of events) {
    for (const id of ids.split(",")) {
      const event = sections.get(id);
      if (event?.get("Type") !== "Anote") continue;
      const where = `${track} [${id}]`;
      const handle = event.get("LyricHandle");
      const lyric = /^"([^"]*)","([^"]*)"/.exec(sections.get(handle ?? "")?.get("L0") ?? "");
      if (!lyric) throw new Error(`VSQ: ${where} has no lyric (LyricHandle ${handle ?? "missing"}).`);
      notes.push({
        tick: Number(key),
        len: int(event, "Length", where),
        pitch: int(event, "Note#", where),
        lyric: lyric[1]!,
        phonemes: lyric[2]!,
        dynamics: int(event, "Dynamics", where),
      });
    }
  }
  return notes.sort((a, b) => a.tick - b.tick);
}

/** Parses the bytes of a VOCALOID2 .vsq file. */
export function parseVsq(bytes: Uint8Array): Vsq {
  const midi = parseMidi(bytes);
  const tracks: VsqTrack[] = [];
  let preMeasure: number | null = null;
  for (const t of midi.tracks) {
    const sections = sectionsOf(trackText(t.texts.filter((e) => e.kind === "text").map((e) => e.bytes)));
    const common = sections.get("Common");
    if (!common) continue;
    // Only the first vocal track has [Master].
    const master = sections.get("Master");
    if (master) preMeasure = int(master, "PreMeasure", "[Master]");
    const name = common.get("Name") ?? "";
    tracks.push({ name, notes: trackNotes(sections, `track ${tracks.length + 1} "${name}"`) });
  }
  if (tracks.length === 0) throw new Error("VSQ: the file has no VOCALOID track (a plain MIDI file, or another VOCALOID version).");
  if (preMeasure === null) throw new Error("VSQ: no [Master] section.");
  return { midi, preMeasure, tracks };
}
