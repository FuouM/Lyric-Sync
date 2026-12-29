# Builds the 44-song English benchmark of docs/guided.md: MUSDB18 test vocals (Zenodo 1117372), word starts (Zenodo 15547046) and lyrics
# in sections (Zenodo 3989267). Per song in <root>/songs/<id>/: vocal.wav, lyrics.txt (one section per line) and truth.json
# ([[line, word, start_s]] for every word both sources agree on).
# <root> holds musdb18.zip, ann/*_align.csv, lyrics/*.txt. usage: python research/eval/musdb_build.py <root>
import csv
import difflib
import json
import os
import re
import subprocess
import sys
import zipfile

root = sys.argv[1]
norm = lambda w: re.sub(r"[^a-z']", "", w.lower().replace("\u2019", "'")).strip("'")
songs = []
with zipfile.ZipFile(os.path.join(root, "musdb18.zip")) as z:
    # The label files write an apostrophe in a title as "_".
    lyrics = {f[: -len(".txt")].replace("'", "_"): os.path.join(root, "lyrics", f) for f in os.listdir(os.path.join(root, "lyrics")) if f.endswith(".txt")}
    names = {os.path.basename(n)[: -len(".stem.mp4")].replace("'", "_"): n for n in z.namelist() if n.startswith("test/") and n.endswith(".stem.mp4")}
    for f in sorted(os.listdir(os.path.join(root, "ann"))):
        title = f[: -len("_align.csv")]
        text = lyrics.get(title)
        if title not in names or not text:
            print("skipped", title, title in names, bool(text))
            continue
        sid = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")
        out = os.path.join(root, "songs", sid)
        os.makedirs(out, exist_ok=True)
        lines, last_end = [], -1.0
        for row in open(text, encoding="utf-8"):
            m = re.match(r"(\d+):(\d+) (\d+):(\d+) ([abcd]) (.*)", row.strip())
            if not m or m[5] == "d":
                continue
            words = [w for w in map(norm, m[6].split()) if w]
            if words:
                lines.append(words)
        labels = [(float(r[0]), norm(r[1])) for r in csv.reader(open(os.path.join(root, "ann", f), encoding="utf-8", errors="replace")) if len(r) >= 2 and norm(r[1])]
        flat = [(i, j, w) for i, ws in enumerate(lines) for j, w in enumerate(ws)]
        truth = []
        for a, b, n in difflib.SequenceMatcher(None, [w for _, _, w in flat], [w for _, w in labels], autojunk=False).get_matching_blocks():
            truth += [[flat[a + k][0], flat[a + k][1], labels[b + k][0]] for k in range(n)]
        with open(os.path.join(out, "lyrics.txt"), "w", encoding="utf-8", newline="\n") as g:
            g.write("\n".join(" ".join(ws) for ws in lines) + "\n")
        json.dump(truth, open(os.path.join(out, "truth.json"), "w"))
        wav = os.path.join(out, "vocal.wav")
        if not os.path.exists(wav):
            mp4 = os.path.join(root, "tmp.stem.mp4")
            with open(mp4, "wb") as g:
                g.write(z.read(names[title]))
            # Stem 4 of 0..4 (mixture, drums, bass, other, vocals).
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp4, "-map", "0:a:4", "-ac", "1", wav], check=True)
            os.remove(mp4)
        songs.append(sid)
        print("%-55s lyrics %4d labels %4d matched %4d" % (sid, len(flat), len(labels), len(truth)))
json.dump(songs, open(os.path.join(root, "songs.json"), "w"), indent=1)
print(len(songs), "songs")
