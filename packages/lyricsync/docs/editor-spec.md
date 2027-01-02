# lyricsync Editor: specification (draft)

Status: proposal. Nothing here is built yet. Section 11 lists what must be proven before the editor is built on top of it.

## 1. Goal

A standalone web app, hosted on GitHub Pages, that takes a song from inputs to a checked, syllable-timed lyrics file:

1. Pick a **library folder** on disk. Everything is stored there: models, songs, results.
2. Put a song's inputs in a folder in the library: **full audio** (the mix), **vocal extract** (an isolated vocal stem) and **lyrics**.
3. **Prepare** in the browser: beats from the mix, then audio evidence and the boundary model from the vocal.
4. **Solve**, then **review and correct** in a timeline editor. A correction marks a time as calibrated, and the solver re-decodes everything around it.
5. Two results, kept apart (section 3a): `lyrics.calibrated.json`, which is human-owned (what a person or agent confirmed), and `out/lyrics.json`, which is entirely generated (the solver's output, overwritten on every solve).

Agents work on the same library with the `lyricsync` CLI. The editor picks up their changes, and they pick up the editor's.

## Non-goals

- Browsers other than Chrome and Edge (desktop). The File System Access API and WebGPU decide this.
- Uploads, accounts or a server. Nothing leaves the machine except the model downloads.
- Video rendering, or project files of the video editor in this repository.
- Editing the lyrics text in the editor. The text comes from `lyrics.txt`; changing it means editing that file and preparing again, as with the CLI.

## 2. Architecture

```mermaid
flowchart LR
  subgraph Browser["Chrome tab (GitHub Pages)"]
    UI["Editor UI<br/>(main thread)"] <-->|messages| W["Worker<br/>lyricsync core + browser runtime"]
  end
  W <-->|File System Access| L[("Library folder")]
  CLI["lyricsync CLI<br/>(agents, Node)"] <-->|node:fs| L
  W -->|first run| P["Pages: /models/&lt;tag&gt;/"]
  CLI -->|first run| R["GitHub release &lt;tag&gt;"]
  R -.->|mirrored at deploy| P
```

- **One core, several hosts.** The solver and evidence code in `src/` gets no direct `node:` or `onnxruntime-node` imports. Everything platform-specific goes behind a `Runtime` interface (section 5). There are two implementations to start with: Node (CLI, tests, scripts) and browser (worker). A Tauri host is a third implementation of the same interface, not a rewrite (section 12).
- **The library folder is the only shared state.** Both sides read and write the same workspace files, with the same formats and the same evidence version. Evidence computed by one can be solved and edited by the other.
- **The worker does all heavy work:** model loading, prepare and solve. The UI thread only draws and handles input. A `FileSystemDirectoryHandle` can be posted to a worker.

## 3. Library folder

```
<library>/
  .lyricsync/
    library.json            {"version": 1}: marks the library root
    models/<tag>/…          downloaded model files (section 4), shared by the editor and the CLI
  <song>/                   any folder that contains a lyricsync.json (searched 2 levels deep)
    mix.wav                 full audio      (any name and any format Chrome decodes; chosen at setup)
    vocal.wav               vocal extract
    lyrics.txt              same format as the CLI (see README)
    lyricsync.json          workspace manifest (paths relative to the workspace)
    lyrics.calibrated.json  human-owned calibration (section 3a; the dev build keeps it in user_input/)
    anchors.json            the CLI's pins (section 3a)
    lyrics.def.json, beats.json, evidence/, sliced/, out/   (out/lyrics.json is generated only)
```

- **A song folder is a workspace.** Its input paths must resolve inside the library: the browser can only reach what is under the folder the user picked. The repository's `projects/<id>/lyricsync` layout (inputs in `../generated`) works when `projects/` is the library.
- **The CLI finds models through the library.** It walks up from the workspace to the nearest `.lyricsync/library.json`. Outside a library it stops with an error that says to run `lyricsync library init <dir>`.
- **New song (editor):** "New Song" creates the folder. Inputs are either already in it (copied there with the OS) or added with "Copy Files In", a local copy through a file picker, not an upload. The setup form then asks for:
  - the full audio and the vocal (dropdowns of the audio files in the folder);
  - the lyrics file;
  - the language;
  - the BPM (required: it is a tight prior);
  - an optional first downbeat.
- **Permission:** the directory handle is kept in IndexedDB, so a returning user reopens the library with one permission click. Chrome's "Allow on every visit" removes even that click.

## 3a. Calibration: the human file and the generated file

The calibrated file is the important artefact: it is the only place human (or agent) work is stored. Generated output never overwrites it, and it never feeds back into the generated output except as pins.

**`<song>/lyrics.calibrated.json` (human-owned):**
- Shape: the one the video project's editor already uses, so it can be copied into a project's `user_input/` as is.
  - Lines: `{i, text, start, end, calibrated, words[]}`.
  - Words: `{w, start, end, calibrated, syl: [s, e][], sylText[], sylCalibrated: boolean[], sylJoin?: boolean[]}`. `sylJoin[k]` is true when syllables k and k+1 are shown as one unit (Japanese `+` in the lyrics text; display only, see formats.md).
  - Top level: `sections[]`.
- **The flags are the truth:**
  - `line.calibrated` means every syllable of the line is confirmed.
  - `sylCalibrated[k]` means syllable k's start and end are confirmed.
  - Unflagged times in the file are a snapshot of the last solve, there for a complete, playable file. They carry no weight.
- **Written only on a human or agent action:**
  - a drag;
  - `[` / `]`;
  - confirm or unconfirm a syllable or line;
  - a section edit;
  - an agent's CLI command.
  - After a solve, its unflagged times are refreshed to the new solve. That is the only automatic write, and it never touches a flagged time.
- **Pins from flags** (the mapping the video project's realign route uses today, `importCalibrated`):
  - a calibrated line pins all its syllables;
  - a flagged syllable pins both its edges.

**`<song>/out/lyrics.json` (generated):**
- The solver's output for the current evidence and pins, rewritten on every solve. Never edited by hand or by the editor.
- Consumers that want "best available" timings read the calibrated file. Consumers that measure the solver read this one.

**Merge rule in the editor view:**
- A flagged syllable shows the calibrated time.
- Every other syllable shows `out/lyrics.json`.
- After a solve the two agree on flagged syllables by construction (they are pins).

**Pins outside the editor stay in `anchors.json` (decided; the earlier plan to fold them into the calibrated file is dropped):**
- The workspace has one pin store, `anchors.json`, written by `lyricsync anchor` and `Session.saveAnchors` and read by `solve`. It keeps per-boundary pins (`--boundary L:J=S` pins one boundary only), which the per-syllable flags cannot express.
- The editor does not write the workspace: it turns the calibrated file's flags into anchors (`importCalibrated`) and passes them to `solve({ anchors })`, which uses them for that solve only.
- A half-finished copy of the plan (solve reading a workspace `lyrics.calibrated.json` ahead of `anchors.json`, and writing it after every solve) made `solve()` ignore pins saved with `saveAnchors` once a solve had run. It was removed.

**Granularity limit:** flags are per syllable, as in the existing shape. Dragging one boundary moves the end of syllable k-1 and the start of syllable k, so both get flagged, and their other edges are pinned at their current times; this is the behaviour the video project's editor already has. Unflag a syllable to release its far edge. Per-edge flags would need a shape change and are left out.

## 4. Models

- **What moves:** all large binaries leave the package:
  - the ONNX models: HuBERT base and combined, RMVPE, HarmoF0, Swift-F0, the boundary model and Beat This!;
  - the mel filterbank `.bin` files.
- **What stays in the package:** small text assets in `assets/`: dictionaries, vocabularies, model configs and the DP weights. These are loaded through `new URL(…, import.meta.url)`, which works in Node (read from disk) and in Vite (bundled).
- **Release:** one GitHub release per model set (tag `models-v1`), assets uploaded flat. `src/assets/models.json` lists every file's name, byte size and sha256. The release tag and the repository live in one config file (`release.json`), which is set once the repository exists.
- **Download paths:**
  - **CLI:** from `https://github.com/<repo>/releases/download/<tag>/<name>` into `<library>/.lyricsync/models/<tag>/`.
  - **Editor:** from the Pages site (`./models/<tag>/<name>`) into the same folder. GitHub release downloads send no CORS headers (checked: neither the 302 from github.com nor the asset host answers with `Access-Control-Allow-Origin`), so the browser cannot fetch them directly. The Pages deploy workflow copies the release assets into the site.
- **Checks:** every file is verified by sha256 after download and its size is checked on load. A mismatch deletes nothing; the file is re-downloaded and the error is shown.
- **Offline / development:** `lyricsync models import <dir>` copies model files from a local folder into the library (this repository keeps them under `models/lyricsync/<tag>/` in Git LFS). The Vite dev server serves `/models/<tag>/` from that folder too.
- **Size:** about 805 MB in total, under the 1 GB limit on a Pages site. A second model set (`models-v2`) would not fit next to it: older tags are not kept on the site.

## 5. Runtime interface (core)

```ts
interface Runtime {
  files: FileStore;          // rooted at the library; POSIX-style relative paths, no escaping the root
  models: ModelStore;        // bytes(name, onProgress): downloaded on first use, verified, cached in the library
  onnx: OnnxBackend;         // session(name, { gpu }): run(feeds) -> outputs; release()
  decodeAudio(file: string, sampleRate: 44100): Promise<Float32Array>;   // mono
  sha256(data: Uint8Array | string): Promise<string>;                    // WebCrypto in both runtimes
}
interface FileStore {
  readText, readBytes, writeText, writeBytes, exists, list, remove;
  stat(path): Promise<{ size: number; mtimeMs: number }>;
}
```

| | Node | Browser (worker) |
|---|---|---|
| Files | `node:fs` | `FileSystemDirectoryHandle` |
| ONNX | `onnxruntime-node`, DirectML on Windows when `gpu`, otherwise CPU | `onnxruntime-web`, WebGPU when `gpu`, otherwise wasm. Ops WebGPU lacks (e.g. GRU) fall back to wasm per node. |
| Audio | WAV natively, other formats through ffmpeg | `OfflineAudioContext.decodeAudioData` (wav, mp3, flac, m4a, ogg) |
| Hash | WebCrypto (Node 20+) | WebCrypto |

**Consequences for the API:**
- `Session` becomes async throughout: `init`, `open`, `status`, `loadAnchors` and `saveAnchors`.
- `computeEvidenceKey` becomes async.
- beatsync stays its own package. It gets the same treatment: a platform-neutral core that takes an injected ONNX session and samples, plus its Node entry for its own CLI. The new repository becomes a two-package workspace.

**Parity:** the two runtimes will not be bit-identical (WebGPU float math, the browser's audio decoder and resampler). Section 11 measures how much that costs.

## 6. Editor UI

Design system: **SoulWindow** (WinForms style, [FuouM/soulwindow](https://github.com/FuouM/soulwindow)), Light, Dark and High contrast themes, dense (12 px text, `data-density="compact"`, group boxes rather than cards, no emoji).

- **Framework:** SolidJS + Vite + TypeScript, the stack of DynastyReader and Project-Curator.
- **SoulWindow is a dependency, never copied** (`soulwindow` in `web/package.json`, pinned to a tag):
  - CSS: `soulwindow/css` (tokens, themes, density, reset, base, components) and `soulwindow/css/pro/daw.css` (menu bar, transport, VFD readout, docks, tabs, splitter, timeline frame, status bar, chips). `web/src/styles/daw.css` holds only the editor's own rules, all in `@layer app`.
  - Runtime: `createSoulWindow` (`web/src/soulwindow.ts`) owns theme, accent and density; the Vite plugin (`soulwindow/vite`) paints the saved theme before first paint. Options live in `web/src/soulwindow-options.ts`; the `ds-` storage prefix keeps the theme saved before the move.
  - Components: `soulwindow/solid` (`GroupBox`, `Modal`, `ProgressBar` …) and `soulwindow/solid/pro` (`MenuBar`, `LcdDigits`). Buttons are `.win-button` (`.primary`, `.active`, `.ds-btn-sm`, `.ds-btn-xs`, `.ds-btn-icon`); the monitor switch is `.ds-segmented-switch`.
  - Canvas colours (timeline, tempo wizard) come from the `--tl-*` tokens through `readTokens("--tl-")`, read again on a theme or accent change.
  - Missing a primitive? Add it to SoulWindow first, tag a release, bump the dependency.
- **Still to carry over from DynastyReader:** the `hotkeys/` registry (rebindable shortcuts, conflict detection, cheatsheet).
- **Icons:** Bootstrap Icons, bundled from npm (no CDN).

The layout is the one of a DAW / NLE: menu bar, transport, three docks, a resizable multi-track timeline.

```
lyricsync  File  Edit  Playback  View  Solve                     breaked — user_input/lyrics.calibrated.json ●
[|<][<<][ > ][>>]  [ 00:21.378 | 17.3 200 BPM ]  [Vocal|Mix]  [Snap][Click][Follow][Razor]  [-][+][fit]   [Auto-time unpinned] [Save]
+----------------------+--------------------------------------------+------------------------+
| LINES | REVIEW | SECT.| PROGRAM (karaoke monitor)                  | INSPECTOR              |
|  0 00:19.520 i look… |   00:21.378                       VERSE 1  | Song: pinned n/m, BPM  |
|  1 00:25.640 i don't |     i look·ing at the walls …              | Syllable: start/end,   |
|  ...                 |     i don't know what's real or fake any   |  nudge ±10 ms, [ ] ,   |
|                      |              BAR 17  ● ○ ○ ○               |  Pin, Play             |
|                      |                                            | Line: Play, Pin edges, |
|                      |                                            |  Freeze; shortcuts     |
+----------------------+--------------------------------------------+------------------------+
| Bars · Time | ruler: bar numbers + time, playhead handle (drag = scrub)                       |
| Sections  + | section regions, drag a start to move it                                        |
| Mix  🔈 M S | mix waveform; gain, mute, solo                                                  |
| Vocal ⤴🔈 M S | vocal waveform + RMVPE pitch contour; gain, mute, solo                        |
| te_a_1#1 ⧉ | vocal lanes, one per placement: clips of the render's waveform at their times            |
| block  M S |  (drag a clip = move it on the beat grid; Razor = cut); scroll the lanes with the wheel     |
| Lyrics [te▾]| word clips, syllables inside; drag an edge to retime; uncertain boundaries ▼    |
|  ca         | other singers, faint, read-only (one row each)                                  |
|  ko         |                                                                                 |
| Lines       | line bars (drag a bar = move the whole line; its edges get pinned)              |
| Overview    | whole song, view window (drag to scroll)                                        |
+-------------------------------------------------------------------------------------------+
| status bar                                                                                |
```

**Editing model:** an edit **calibrates**, never a free-form rewrite of `out/lyrics.json`. Calibration flags become the solver's pins (section 3a), so the editor and agents speak the same language. Partial calibration is the normal case: the user pins some syllables, "Auto-time unpinned" re-times every other syllable around the pins, the user pins more, and so on.

| Action | Effect |
|---|---|
| Drag a syllable edge, or `[` / `]` at the playhead | sets the time and pins the syllable. Inside a line, an edge touching the neighbour's moves both (roll edit) and pins both; hold Alt to move it alone. Lines never roll together, so a gap can open between them. Where two edges meet, grabbing left of the point takes the end before it, right of it the start after it |
| Inspector nudge / typed time | same as a drag |
| C / Shift+C | pin or unpin the syllable / freeze or unfreeze the whole line |
| Drag a section start (white grip on the Sections track), or type it / "Start here" in the Sections tab | moves it; the previous section's end follows (sections tile the song) |
| Drag a line bar (Lines lane) | moves the whole line: every syllable shifts with it. Its start snaps like an edge drag (beats, bars, playhead, other lines' syllable edges), and the line stays between the lines around it. The line's first and last syllables become pinned and all others unpinned, so Auto-time re-times the middle between the new edges. One drag is one undo step; a click without moving selects the line and moves the playhead to its start |
| M, or + in the Sections header | splits the section under the playhead |
| E, or the Split field in the Inspector | re-splits the selected word: type its syllables separated by bars (`syl\|la\|bles`), Enter applies (Escape reverts). The same count only renames the syllables; another count divides the word's span evenly and unpins the word |
| Re-analyze (transport, Solve menu) | shown when a word's split differs from the song's analysis (or the analysis is out of date): saves, writes the splits to the lyrics, and updates the analysis (incremental in < 100 ms on CPU when audio is unchanged, or full GPU prepare when audio changed). Auto-time stays off until then |
| Auto-time unpinned | solves around the pins; unpinned syllables take the solver's times, pinned ones stay exactly; `out/lyrics.json` and `out/review.json` are regenerated |
| Solve › Snap Auto-timing to Beats (on by default, remembered) | on: solved boundaries within 55 ms of a beat move onto it (sent as `snapToBeats` to `/api/realign`); off: the solver's acoustic times. Auto-time gets both versions of its solve (`lines` and `alternate`), so switching the setting after an Auto-time re-times the unpinned syllables at once, as one undoable edit. Pinned syllables, and syllables moved by hand since the Auto-time, stay where they are. Before the first Auto-time of a song the setting applies to the next one |
| Solve › Run Models on GPU (on by default; the label names the GPU provider, e.g. DirectML) | where the dev server runs the models for New Song, Re-analyze, Edit Lyrics and Auto-time (`device` in `GET/POST /api/config`; `bun run dev --device cpu` starts with it off). Off: CPU only, about 4x slower, same results up to float rounding. The setting lasts until the server stops. Greyed out while a solve or an analysis runs |
| Drag a vocal lane clip | moves that clip only (the other clips of the lane stay). The clip's anchor snaps: its first musical point, UST tick `max(from, 0)`, so a clip that holds tick 0 snaps tick 0 (not its silent lead-in) and a clip cut after tick 0 snaps its cut. The anchor goes to a beat by default, Shift snaps it to a bar, Alt places it freely (no snapping at all). The start and end of every placed clip of every lane (not the moved clip) also pull the anchor within 8 px; the nearest target wins. The snap guide shows BEAT, BAR or CLIP. The clip keeps its tick range; its `atBeat` becomes the beat of UST tick 0 for the new place (`atBeat = beatOf(T − anchor × secPerTick)` for the snapped anchor time `T`, kept to 1e-6 beat): an integer with beat or bar snap when the anchor is tick 0, fractional otherwise. A parked (not placed) clip waits grey at the left edge of the view and is not heard; drag it onto the timeline to place it. One drag is one undo step. The Snap toggle (`S`) does not change clip snapping. While the razor is on, clips do not drag |
| Razor (`R`, the Razor toggle of the transport, View › Razor Tool) | turns the razor tool on or off; Escape also turns it off. The cursor becomes a crosshair over the vocal lanes. Over a placed clip a red line shows where the cut goes, snapped like a clip move (beat; Shift = bar; Alt = free; the edges of the other placed clips pull within 8 px) with the snap guide and its label. A click cuts the clip there into two clips that stay where they were (nothing moves, nothing sounds different); the cut tick is kept to 1e-3 tick, and the new right clip gets the id `<lane id>/<n>` with the next free `n`. A cut must be strictly inside the clip. One cut is one undo step |
| Lyric block field of a lane | sets the lane's `block`: the first line (romaji) of the lyric block that the lane sings (D24). Empty = the lane sings no lyrics. Type a line, or pick a block that another lane uses |
| ⧉ of a lane | adds a lane for the same UST under it, with the next free id (`ko_0#2` after `ko_0#1`) and the same lyric block. The new lane has one parked clip of the whole wav |
| × of a lane | removes the lane. Only a lane whose UST another lane also plays has it |
| Singer selector (Lyrics lane header; only when `user_input/singers.json` exists) | lists the singers, the lead first. The selected singer's calibration file (`calibratedFileFor`: the lead's is `lyrics.calibrated.json`, another singer's `lyrics.calibrated.<id>.json`) is the document of the Lyrics and Lines lanes, the Inspector, the project panel, undo and save. The title bar shows its path. Each singer keeps its own undo steps and its own unsaved flag, so a switch loses nothing. A singer without a file starts as an empty document; the file is written by the first save that has lines or sections. The selection starts at the lead on every open |
| Other singers (rows under the Lyrics lane) | every other singer whose file exists draws its syllables faint, one row per singer, named in the header. The rows are read-only: no selection, no edge drag, no hit testing (a click only moves the playhead) |
| Auto-time, Re-analyze, Edit Lyrics (with another singer than the lead selected) | off, with the tooltip "lead singer only for now": the solver runs on the lyricsync workspace of the lead. Snap Auto-timing to Beats then applies from the next Auto-time of the lead |
| Ctrl+S | without `singers.json`: writes `lyrics.calibrated.json` (when it exists or holds lines or sections). With `singers.json`: writes every singer file with unsaved edits (a missing file only when it holds lines or sections); files without edits are not written. When the song has renders, also `user_input/placements.json`. The placements are validated before anything is written |

- **Snapping** (`S`): within 8 px of a bar, beat, the playhead or another syllable edge. A snapped edit shows the snap guide and the target type. Clip moves and razor cuts snap by their own rules (see the table) and do not follow `S`.
- **Navigation:** dragging empty timeline space scrolls it (a click without moving selects and moves the playhead); dragging the ruler scrubs. Follow (`F`) keeps the playhead in the middle while playing; scrolling by hand during playback turns it off.
- **Bar 1:** "Set here (B)" in the transport (also Edit › Set Bar 1 at Playhead, and the Inspector) makes the beat nearest the playhead bar 1, as the video editor's stem timeline does: beat times stay, every 4th beat from it is a downbeat, earlier bars are pickup bars (0, -1, …). It is saved at once as `first_downbeat_s` in `user_input/prompt.yaml` and applied when the song opens; the ruler marks bar 1 with a gold flag.
- **Tempo map** (dev server only): the Tempo track under the ruler shows the song's tempo map as blocks, the BPM at the start and then one block per tempo change, with a magenta grip on each change. Drag a grip to move a change; a change can also be added at the playhead (`T`, the + of the track, Edit › Add Tempo Change at Playhead: put it on the first beat of the new tempo; it starts at the tempo in force there) and edited in the Inspector's Tempo Map group (the start BPM, each change's time and BPM, go to, remove). Every edit (on drop, Enter or leaving the row) is sent to `POST /api/project/<id>/tempo` `{ nearestBpm, tempoChanges }` (`GET` reads it; `web/server/beats.ts`). The server re-fits the beats: the beat model's logits are kept in `generated/beat_logits.json` (made once per mix, or by the New Song build), so a re-fit is a few milliseconds of beat-tracker DP with the new tempo prior (beatsync `beatsFromLogits`). It rewrites `generated/timing.ai.json` (what the editor reads), `lyricsync/evidence/beats.json` and the `nearest_bpm` / `tempo_changes` of `user_input/prompt.yaml`, and the editor replaces the grid at once (bar 1 stays the beat nearest `first_downbeat_s`). The lyric timing is not touched: the beats are part of the analysis, so the editor then offers Re-analyze (a prepare, about 20 s on the GPU), after which Auto-time re-times the unpinned syllables to the new beats. Re-fitting is refused while a build or a re-analysis runs. The beat tracker holds each tempo only within about ±12 %: a change makes the prior follow the song, it does not force a beat onto a spot.
- **Exact BPM** (dev server only): the Exact BPM button of the Inspector's Tempo Map group turns the beat tracker off. The grid is then the start BPM exactly: beat k at bar 1 + k · 60 / BPM, with pickup beats back to 0 s (`grid: fixed` in `user_input/prompt.yaml`, see formats.md). Turning it on saves the bar 1 on screen as `first_downbeat_s`, so the exact grid starts where the tracked one had bar 1. While it is on, dragging a bar line moves the whole grid (bar 1 moves by as much, kept at 0 s or later), Set Bar 1 picks another beat as bar 1, editing the start BPM re-makes the grid, and tempo changes and fixed bars are hidden and not used (they stay in `prompt.yaml` for when it is turned off). The tempo request carries it as `grid: "tracked" | "fixed"` (absent: tracked).
- **Fixing bars** (dev server only): the beat tracker can be off by a little in places. Drag a bar line in the top strip of the ruler (the cursor becomes ↔) to where the bar starts in the music: that beat is fixed there (a magenta diamond marks it; Alt+click frees it, the Inspector's Fixed Bars group lists, frees or clears them). Only the bars that need fixing are touched: the beats between fixed bars are re-fitted by the beat tracker with their count kept (so a fixed bar keeps its bar number), the tempo between two fixed bars is the one they imply, and after the last one the tracker carries on with the tempo prior. The drag is limited to the neighbouring beats (±1 beat: fix a long drift bar by bar, or with a tempo change). Pins are saved as `beat_pins: [{ beat, at }]` (beat 0 = the first beat) in `user_input/prompt.yaml` with the tempo map and applied by the same `POST /api/project/<id>/tempo` (field `beatPins`); pins that leave no room for the beats between them are refused. As with tempo changes, Re-analyze then Auto-time brings the lyric timing to the new beats.
- **Keys:** Space play/pause; Enter play syllable; P play line; `,` `.` previous/next syllable; ↑ ↓ previous/next line; Tab next line that is not frozen; ← → seek (Shift: 2 s); Home/End; `+` `-` zoom (Ctrl+wheel at the cursor); F follow playhead; M section marker; E edit the word's syllable split; R razor tool (Escape leaves it); Ctrl+Z / Ctrl+Y; Ctrl+S; Ctrl+O.
- **Program monitor:** a karaoke stage in a WinForms look (sunken panel, a GroupBox with an etched border, a white well for the lyrics, StatusStrip panels; flat, no glow or transitions; light and dark): sung syllables blue, the syllable being sung shown selected (system highlight), coming ones gray, a progress bar under every syllable (green once sung when pinned), a status strip naming the word, syllable and percentage being sung, and the next line. Per frame only what moves is touched: the line, word, syllable state and percentage are memos that change at boundaries, and the sung fill is a `scaleX` transform. The lyric size follows the stage height (container units).
- **Timeline rendering:** the lanes, grid, ruler, waves and clips are painted into an off-screen scene about twice as wide as the view (same px/s), and each frame blits it at the scroll offset and draws the playhead, snap guide, hovered edge, razor cut line, the parked vocal lane clips and overview over it, so a frame costs one `drawImage` however far the view is zoomed out. The scene is repainted when its data change (document, beats, peaks or spectrograms, selection, tempo, vocal lanes and clips, mute and solo, lane scroll, zoom, size, theme) or when the view leaves it (about every three quarters of a view width of playback).
- **Spectrogram** (the button in the Bars · Time header, View › Spectrogram; off by default, remembered): the Mix, the Vocal and the vocal lane clips show a mel spectrogram (60 Hz to 11 kHz, 100 frames per second, 65 dB below the track's loudest cell, treble lifted 3 dB per octave) instead of the waveform, in the track's colour (clips: the text colour). It is computed in a worker (`web/src/lib/spectrogram.ts`, `spectrogram-cache.ts`) the first time it is shown and kept until another song opens; the waveform stays until it is ready. Over the spectrogram the pitch contour is drawn on the spectrogram's frequency axis, so it runs along the sung fundamental; over the waveform it is scaled to the song's pitch range.
- **Review tab:** lines ranked by the solver's expected error (`out/review.json`); each uncertain boundary is a chip that seeks to it, and a red mark on the Lyrics track.
- **Playback:** a WebAudio mixer (`web/src/lib/audio-player.ts`). The mix, the vocal stem and the wav of every vocal lane are decoded into AudioBuffers and play together. The mix and the vocal stem are one clip of their whole buffer at song time 0; a vocal lane gets one source per placed clip (a parked clip is silent). The clock comes from `AudioContext.currentTime`. On play and on every seek, all sources start from one common context time, each from the sample that matches the playhead, so their offsets are sample-exact (a clip that starts before the playhead starts mid-clip, and stops at its end). A clip moved or cut during playback restarts at once at its new place. Each track has gain, mute and solo (M, S and the slider in its header); mute and solo act on the whole lane. When a track is soloed, only the soloed tracks sound. A lane without a placed clip does not play and its solo has no effect. The speaker buttons and the Vocal / Mix switch of the transport are presets: Vocal mutes the mix, Mix mutes the vocal stem, and both clear the solo of these two tracks. The lanes keep their state. A song without a vocal stem opens with the Mix preset.
- **Playback speed:** the speed buttons of the transport (.25×, 0.5×, 1.0×, 2.0×; also in the Playback menu, `Shift+J` slower, `Shift+L` faster) play every track at that speed. The pitch follows the speed, as in the video editor's studio. The metronome click stays on the beats.
- **Vocal lanes:** when the song folder has `generated/renders/index.json` (rendered vocal tracks, for example UTAU renders), the timeline shows one lane per entry of `user_input/placements.json` under the Vocal track. Without that file the editor shows one lane per render with one parked clip of the whole wav, and the first save writes the file. Without a render index the editor has no lanes. A lane holds clips; a clip plays the UST ticks `[from, to)` of the render (480 ticks per quarter note, at the render tempo; negative ticks are the lead-in before tick 0, which holds the first consonant). UST tick 0 of a clip is at `beatTime(atBeat)` on the song beat grid (linear between beats, linear past the first and the last beat). Inside a clip the render tempo is fixed: the clip starts at `tick0 + from × secPerTick` and ends at `tick0 + to × secPerTick` (`secPerTick = 60 / tempo / 480`), and it plays the wav from sample `leadSamples + from × samplesPerTick`. Each clip draws the peaks of its own wav range; a small gap shows where two clips touch, and a solid line marks tick 0 when it is inside the clip. When the mean grid tempo over the beats a placed clip covers differs from the UST tempo by more than 0.5 %, the clip has an orange outline and the lane a warning (⚠ in its header): a fixed-tempo render cannot follow the grid. Clip and lane edits (move, cut, lyric block, add, remove) join the undo history of the selected singer and mark the song as changed. A lane edit removes the lane steps from the other singers' undo histories (undoing one of them would also take back the new edit). Gain, mute and solo are not saved.
- **Deliverables in place:** `lyrics.calibrated.json` (human) and `out/lyrics.json` (generated). "Export Copy…" uses `showSaveFilePicker` for anywhere else.
- **Persisted settings:** editor toggles and choices are stored in `localStorage` (`persistedSignal` in `web/src/lib/persisted-signal.ts`) and kept across reloads: Follow playhead (`follow`), Snapping (`snap`), Metronome click (`metronome`), Pitch contour display (`showPitch`), Spectrogram display (`showSpectrogram`), Listen preset (`monitor`: vocal/mix), Playback speed (`speed`), Project panel tab (`panelTab`), Timeline height (`timelineH`), and Wizard metronome click (`click`). Defaults are used if storage is empty or invalid.

### 6a. Development build (current state)
Until the browser runtime exists (phase 2), the editor runs against a local server and a **songs folder** (a folder of song folders):

- **Start:** `bun run dev` at the repository root (or in `packages/lyricsync/web`; runs `dev.ts` under Bun: Vite plus the local endpoints). `--songs <dir>` picks the songs folder (default `<repository>/songs`, created when missing), `--port <n>` the port (default 3000). To edit another project's songs in place, point `--songs` at its folder of song folders (e.g. probable-video-editor's `projects/`). `GET /api/config` returns the songs folder.
- **Song folder** (File › Open Song Folder…, or a library folder of song folders):
  - `project.json`: `assets.song.src` is the mix;
  - `user_input/lyrics.calibrated.json`: the file the editor edits and saves (project "words" shape, section 3a; missing flags mean "not pinned"). When it does not exist, the editor opens an empty document and writes the file at the first save after a lyric edit;
  - `user_input/singers.json` (optional, `src/singers.ts`): the singers, exactly one `lead`. With it, the file above is the lead's calibration and every other singer has `user_input/lyrics.calibrated.<id>.json` (same shape and rules). The singer selector picks the file to edit;
  - `generated/timing.ai.json`: the song beat grid (`beats`, `downbeats`);
  - `user_input/prompt.yaml`: `first_downbeat_s` (bar 1);
  - `generated/renders/index.json` and its wavs (optional): the rendered vocal tracks for the vocal lanes. `wav` is relative to `generated/renders/`;
  - `user_input/placements.json` (optional): the vocal lanes and their clips, `{ "v": 2, "lanes": [{ "id": "ko_0#1", "ust": "ko_0.ust", "block": "nanne nmaeka", "clips": [{ "id": "ko_0#1/1", "atBeat": 240, "from": -1920, "to": 30720 }] }] }` (`docs/formats.md`). `block` is the lane's lyric block (empty = no lyrics); `atBeat: null` = the clip is parked. The editor validates the file before it writes it, with 2-space indents;
  - `lyricsync/lyricsync.json` (optional, the lyricsync workspace): its `vocal` path is the vocal stem. Without a workspace the song has no vocal stem and no pitch contour, and Vocal shows "No vocal stem";
  - `lyricsync/evidence/meta.json`: pitch contour of the workspace (the wizard builds it; by hand: `lyricsync prepare <song>/lyricsync`);
  - `lyricsync/out/review.json`: review, after the first solve.
- **Auto-time** posts the lines to `POST /api/realign` on the dev server (`web/server/realign.ts`): lyricsync's full Node solve for `<songs>/<folder name>`. The returned lines go into the document as an undoable edit; the user saves them. Lead singer only (the workspace is the lead's).
- **Syllable splits:** the analysis (evidence) is made for the workspace's syllables, so a re-split word needs a new analysis. On open the editor reads the analysed splits (`GET /api/lyrics/<id>/splits`: syllables per editor line and word, and whether the evidence is current) and marks words whose split differs. Re-analyze posts the document's splits (`POST /api/lyrics/<id>/reanalyze`, `web/server/syllables.ts`); the server validates them like lyrics input (Japanese syllables must be single morae of the word), writes them to `user_input/lyrics.sync.json` and the workspace (`Session.setSyllables`: `lyrics.def.json`; `anchors.json` keeps pins outside the changed words at shifted indices and drops those inside), then runs `prepare` as a job (`GET /api/lyrics/job`). Because the audio is unchanged, `prepare` runs incrementally: it keeps all heavy acoustic models (RMVPE, HuBERT posteriors, boundary frames) and only recomputes the boundary query vectors (`queries.onnx` on CPU) and syllable mappings in $< 100\text{ ms}$ without GPU contention. `lyrics.txt` is not rewritten.
- **New Song wizard** (File › New Song…, or the welcome screen) builds a song folder from scratch in five steps:
  1. song id (the folder `<songs>/<id>`) and language;
  2. the full mix and the vocal stem (WAV);
  3. the lyrics as text (`[Section]` headers, `syl|la|bles`, `(backing)` words; Japanese also `ko+n`, which shows two syllables as one unit, see formats.md). "Draft from vocal" fills an empty editor with the words heard in the vocal stem, Japanese in romaji (`POST /api/wizard/draft`, one undoable edit, see [draft.md](draft.md)). With text in the editor the button is "Compare with vocal" (`POST /api/wizard/compare`): the side panel then shows how many lines were found in the vocal, singing that the lyrics lack (Play, Insert) and lines that are perhaps not sung (Comment out), and follows each change; the stem is heard once. "Clean Up" turns lyrics copied from a website or an .lrc file into lyrics text, also in Edit Lyrics. For Japanese, "Convert from Japanese text" rewrites lines written in kanji or kana as romaji (`POST /api/wizard/kana`, Mecari's WebAssembly build fetched by `bun run fetch-models`) in one undoable edit (only the selected lines when there is a selection; the button then reads "Convert selection to romaji"), and the side panel lists each changed line, with any English words read the Japanese way, for review. Edit Lyrics (on a Japanese song) has the same button, since it uses this editor: select a pasted line in kanji or kana and convert just that line. They are checked as you type (`POST /api/wizard/check`): words the dictionary does not know are marked red in the text, other word problems orange. The dictionary panel adds a pronunciation for each unknown word, typed as dictionary words that sound like it ("fay ding") or as phones ("f ey d ih ng") (`POST /api/wizard/pronounce`); added words are marked blue and their phones go into `lyrics.sync.json`. Repeated words: a word marked with `|` or `+` once is entered, in memory only, in a dictionary that is rebuilt from the text on every edit (`src/lyrics/repeats.ts`), so editing the marked copy changes the suggestion. Its unmarked copies get a dotted underline; hovering one offers "Use <markup>" for that copy or "All N", and the side panel has one chip per word that applies it to every copy. Nothing is applied automatically, a word marked two different ways has no suggestion, and a copy that the automatic split already splits the same way is left out. Above the text is a player (`web/src/components/wizard/ListenBar.tsx`) for typing what one hears: the vocal stem or the mix with its waveform, 100 / 75 / 50 % speed at the same pitch, and a stretch that repeats (drag over the waveform, or Repeat for the last 4 s). Its keys work while the cursor is in the text: `Alt+K` play / pause, `Alt+J` and `Alt+L` 3 s back and forward, `Alt+R` repeat, `Alt+M` mark a section. Below the waveform is one chip per `[Section]` header. A mark says roughly where that section starts, and any section can be left out: play or click to the place and press "<section> starts here" (`Alt+M`), which takes the section the text cursor is in, or the next one without a mark. A mark is a flag on the waveform that drags; its chip jumps to it or removes it. Marks are written on the headers in the text (`[Chorus] @ 0:48`, `web/src/lib/section-marks.ts`), so they can also be typed there, are undone with the text, and Edit Lyrics keeps and changes them; guided.md says what the solver does with them. The position is kept when one goes to another step;
  4. tempo and first beat: the mix's waveform with the beat grid of the current values (bar lines gold, numbered), a tap pad (Space), ×½ / ×2, a metronome click on the grid (silent while one taps), and the first downbeat (`D` at the play position, double-click on the waveform, or drag the gold flag; ±10 ms nudges). Taps on the playing song go to its hits (`web/src/lib/hits.ts`, spectral flux of the mix in a worker) after the tapper's steady delay is taken off (`web/src/lib/tap-tempo.ts`); "Snap to hits" turns that off. The first tap is the first downbeat unless one was set by hand, and tapping over a part again replaces its taps. Typing a BPM drops the taps (the first downbeat stays). No bars are made up in a gap of more than 8 beats without taps, and on a drifting song the taps after a gap too long to count through are left out, with a note. "Follow the song" (default) gives every tapped bar the time it has in the song: the bars are written to `prompt.yaml` as `beat_pins` (field `beatPins`, a JSON list; a bar whose first beat is on no hit is left to the tracker), so the beat tracker keeps to them and carries on by itself after the last one. "One BPM" (and "Exact BPM") takes one tempo from the taps, a whole number when they cannot tell the difference. Without tapped bars, dragging a gold bar line sets the tempo that puts it there, with the first downbeat (or the start of the tempo change it is in) held. Optional tempo changes for a song that changes tempo in steps: "Tempo change here" adds a change (seconds, BPM) at the play position, shown as a dashed magenta line; the grid and click follow it, and tapping sets the tempo of the change in force at the play position. They are written to `prompt.yaml` as `tempo_changes: [{ at, bpm }]` and become the beat tracker's tempo prior from each time on (`POST /api/wizard/create` field `tempoChanges`, a JSON list). Each change is assumed to start on a beat; the tracker only uses the time and tempo; "Exact BPM" skips the beat tracker: the song gets `grid: fixed` (field `exactBpm` = `1`), the build writes the exact grid of the tempo from the first downbeat, and the tempo changes are kept but not used.
  5. build, on the dev server (`web/server/wizard.ts`): it writes `project.json`, `user_input/prompt.yaml`, the audio, `lyrics.txt` and `lyrics.sync.json` (with the rough starts of the lines found in the vocal, when it was heard: `generated/heard.json`), tracks the beats into `generated/timing.ai.json`, computes the audio feature envelopes into `generated/features.json` (beatsync `computeFeatures`), creates and prepares the `lyricsync/` workspace, solves with nothing pinned (`out/lyrics.json`, copied to `generated/lyrics.json`) and writes `user_input/lyrics.calibrated.json` from it, with one section per `[Section]` header: a section with lines starts at its first line, and headers without lines (intro, interlude, outro) share the gap between the lines around them.
  A stage whose output exists is skipped, so "Resume build" continues a failed build. When the build is done the song opens in the editor through the dev server (`GET/HEAD/PUT /api/project/<id>/file/<path>`, `web/server/project-files.ts`; only the calibration files (`user_input/lyrics.calibrated.json`, `user_input/lyrics.calibrated.<singer id>.json`), `user_input/prompt.yaml` and `user_input/placements.json` are writable), so no folder picker is needed. The folder follows the song-folder layout (`src/song-folder.ts`, exported as `lyricsync/song-folder`), which is also the probable-video-editor project layout, so that project's scripts work on it too.

## 7. Agents and change detection

- **Agents use the CLI** on the same song folder (`lyricsync anchor …` edits `anchors.json`, `--import` takes pins from a calibrated file; `lyricsync solve …` regenerates). `AGENTS.md` documents the library layout, the two files and the CLI's library lookup.
- **Detection:** the editor polls the open song every 2 s while the tab is visible. It reads `stat()` of `lyricsync.json`, `lyrics.calibrated.json`, `out/lyrics.json` and `evidence/meta.json`, and reloads what changed that it did not write itself. A **Refresh** button forces it.
- **Conflict rule:** last writer wins per file. Before every write the editor re-reads `lyrics.calibrated.json`. If it changed on disk since the editor last read it, the editor merges flag by flag (a syllable flagged on disk and not touched in the editor keeps the disk value) and says so in the status bar: "lyrics.calibrated.json changed on disk; merged.". The undo history starts again from the merged file.
- **Lock:** while the editor prepares a song, it writes `.lyricsync-busy` in that song's folder with what it is doing. The CLI refuses `prepare` on a busy song, and the editor refuses to prepare a song the CLI marked busy. A lock older than 30 minutes is treated as stale.

## 8. Errors and feedback

- Every long step reports progress: model download (bytes) and each prepare stage (the same messages as the CLI). Waits use SoulWindow's Loading, with gerund text: "Extracting RMVPE pitch contour…".
- Failures show the message and a way forward (Retry, Prepare again, Pick another file), never silence. Examples:
  - WebGPU unavailable: "WebGPU is not available; prepare runs on the CPU and takes longer."
  - Permission revoked: "Access to the library was lost. Reopen it."

## 9. Package layout (after)

```
packages/lyricsync/
  src/            core (platform-neutral) + runtime/node.ts + runtime/browser.ts + worker entry
  assets/         dictionaries, vocabularies, model configs, DP weights (small, in git)
  web/            editor UI (Vite, TypeScript, no framework), SoulWindow styles
  release.json    {"repository": "<owner>/<repo>", "modelsTag": "models-v1"}
  .github/workflows/pages.yml   build web/ and mirror the release's models into the site
  scripts/        stage-models (manifest + sha256), prepublish check
```

The npm package (CLI and library) stays usable on its own. It is smaller than today because it carries no models.

## 10. Testing

- **Core:** the existing unit tests, run against the Node runtime, plus a fake in-memory `FileStore` for `Session` tests.
- **Parity:** a script prepares the three annotated songs with the browser runtime in headless Chrome (WebGPU) and scores them with `bench_guided`. The browser's MAE must stay within 0.3 ms of the Node runtime's in both modes.
- **Editor:** smoke tests in Chrome cover these flows:
  - open a library fixture (an in-memory directory handle);
  - drag a boundary, check the flags in `lyrics.calibrated.json` and the re-solve, undo it;
  - an external write of `lyrics.calibrated.json` is merged and reloaded.

## 11. Phases, risks, go/no-go

| Phase | Deliverable | Go/no-go |
|---|---|---|
| 0. Spike | Prepare one song in Chrome: every model in onnxruntime-web, timed, scored against the Node evidence | Prepare under 5 min for a 3.5 min song on this machine (RTX 3060); MAE within 0.3 ms of Node |
| 1. Core refactor | `Runtime` interface, async `Session`, models from the library, CLI `library init`, `models fetch` and `models import` | CLI, unit tests, e2e and the bench unchanged |
| 2. Browser runtime + worker | prepare and solve in the worker, folder access, model download | Phase 0 numbers reproduced through the real code |
| 3. Editor UI | library, setup, timeline, pins, review, polling | the smoke flows in section 10 |
| 4. Release + Pages | `release.json`, staging script, Pages workflow, docs | a fork deploys and prepares a song end to end |

### Known risks

| Risk | Detail |
|---|---|
| **wasm threads** | GitHub Pages cannot send COOP/COEP headers. Without cross-origin isolation, onnxruntime-web's wasm backend runs single-threaded. The usual fix is a service worker that adds the headers (`coi-serviceworker`); it works in Chrome but needs one reload on the first visit. |
| **Op coverage** | GRU (RMVPE, the boundary model's head) has no WebGPU kernel, so those nodes run on wasm. RMVPE runs as one whole-song sequence, the slowest piece on CPU. Splitting it into windows would change its output, which is a parity question. |
| **int8 boundary weights** | `MatMulNBits` with 8-bit weights may lack a WebGPU kernel (wasm fallback). If that is too slow, ship the float16 file (197 MB) instead and pay the size. |
| **Memory** | float16-stored weights expand to float32 when loaded. Sessions are loaded one at a time and released; the peak is about one HuBERT model (around 0.8 GB). |
| **Pages size** | A model set of about 805 MB under the 1 GB site limit leaves room for one set. If that becomes a problem, host the browser downloads on a CORS-enabled host (Hugging Face, R2) and keep the GitHub release for the CLI. |

## 12. Web app or Tauri

This is not a start from scratch either way. Two sibling apps already cover most of a Tauri build:

- **Project-Curator** (`K:/REALAI/Project-Curator`), a Tauri 2 + Rust + SolidJS app, runs ONNX through the Rust `ort` crate:
  - `curator-ml/src/onnx.rs`, `device.rs`: lazy sessions, idle unload, DirectML on Windows, CoreML on macOS, CUDA on Linux, CPU fallback.
  - A model manifest with sha256, downloads from Hugging Face, temp file plus verify, cancellation and polled progress (`curator-service/src/handlers/models.rs`, `views/ModelsView.tsx`).
- **DynastyReader** (`K:/REALAI/DynastyReader`), the source of SoulWindow, has the distribution side Curator lacks:
  - a tag-triggered release workflow (Windows exe, AppImage/deb, checksums, provenance);
  - an updater that reads GitHub releases;
  - a sandboxed file layer (`paths.rs`);
  - a job/progress-event pattern (`download_queue.rs`, `local_import.rs`).

| | Web app (Pages) | Tauri host |
|---|---|---|
| Install / update | none; always the latest version | DynastyReader's release workflow and updater, reused |
| Compute | WebGPU plus wasm; some ops on CPU; threads need the COI workaround | native ONNX Runtime with DirectML / CoreML / CUDA, from Curator's `ort` code |
| Files | File System Access: one folder, permission per visit | unrestricted (DynastyReader's sandboxed command layer) |
| Models | mirrored on Pages (no CORS on release downloads) | straight from the GitHub release (or Hugging Face, as Curator does) |
| Agents | CLI on the same folder | CLI on the same folder |
| Main risk | prepare speed and parity in the browser (phase 0) | Rust side to maintain; per-OS builds; no code signing today in either sibling app |

**How a Tauri host would fit without a rewrite:** the TypeScript core runs in the webview exactly as in the browser build (worker plus SolidJS UI). Only three `Runtime` members change:
- `onnx` calls a Tauri command that runs `ort` with DirectML (Curator's session wrapper). Tensors go over Tauri 2's binary IPC.
- `files` uses DynastyReader-style file commands.
- `models` downloads in Rust from the release.

No Node sidecar is needed.

**Recommendation:** build the web host first, phases 0 to 3, because it exercises the same core, the same library format and the same UI that a Tauri host would reuse. Add the Tauri host if phase 0 shows prepare is too slow or diverges in the browser, or if direct release downloads and a native GPU are wanted anyway.

There is also a lighter fallback: keep the web editor and let **prepare** run through the CLI (`lyricsync prepare`, on the same folder). The editor then only solves and edits, which is pure TypeScript and fast. It shows "This song is not prepared. Run `lyricsync prepare <folder>`." until the evidence exists.

## 13. Open questions

- The GitHub repository name, which goes in `release.json`.
- The licenses of the bundled models for redistribution through a public release (see `docs/publishing.md`).
