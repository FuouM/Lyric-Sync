# Fetches MUSDB18 song by song from a HuggingFace mirror of the original stem files (Zenodo 1117372, non-commercial research use).
#   train songs -> <out>/audio.int16 (vocals), <out>/backing.int16 (everything else), <out>/index.json: 16 kHz mono, unlabelled singing
#   test songs  -> --test-zip only, a new zip for research/eval/musdb_build.py. Never trained on.
# usage: python research/boundary/fetch_musdb.py <out dir> [--test-zip .cache/musdb/musdb18.zip]
import argparse
import json
import os
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

REPO = "https://huggingface.co/%sdatasets/artemisweb/MUSDB18/"


def get(url):
    while True:
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as err:
            if err.code != 429:
                raise
            time.sleep(float(err.headers.get("Retry-After") or 60))


def fetch(name):
    return get(REPO % "" + "resolve/main/" + urllib.parse.quote(name))


def decode(name):
    """-> (vocals, the other three stems summed), int16 at 16 kHz."""
    tmp = os.path.join(args.out, os.path.basename(name))
    with open(tmp, "wb") as f:
        f.write(fetch(name))
    parts = []
    for graph in ("[0:a:4]anull[o]", "[0:a:1][0:a:2][0:a:3]amix=inputs=3:normalize=0[o]"):
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", tmp, "-filter_complex", graph, "-map", "[o]", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                           check=True, stdout=subprocess.PIPE)
        parts.append(np.frombuffer(r.stdout, dtype=np.int16))
    os.remove(tmp)
    n = min(map(len, parts))
    return parts[0][:n], parts[1][:n]


ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--test-zip")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
songs = {part: sorted(e["path"] for e in json.loads(get(REPO % "api/" + "tree/main/" + part)) if e["path"].endswith(".stem.mp4")) for part in ("train", "test")}
assert (len(songs["train"]), len(songs["test"])) == (100, 50), {k: len(v) for k, v in songs.items()}
with ThreadPoolExecutor(4) as pool:
    index, at = [], 0
    with open(os.path.join(args.out, "audio.int16"), "wb") as fv, open(os.path.join(args.out, "backing.int16"), "wb") as fb:
        for name, (vocal, backing) in zip(songs["train"], pool.map(decode, songs["train"])):
            fv.write(vocal.tobytes())
            fb.write(backing.tobytes())
            index.append({"id": os.path.basename(name)[: -len(".stem.mp4")], "offset": at, "length": len(vocal)})
            at += len(vocal)
            if len(index) % 20 == 0:
                print("%d/100 train songs" % len(index), flush=True)
    json.dump(index, open(os.path.join(args.out, "index.json"), "w"))
    print("%d train songs, %.1f h" % (len(index), at / 16000 / 3600), flush=True)
    if args.test_zip:
        with zipfile.ZipFile(args.test_zip, "w", zipfile.ZIP_STORED) as z:
            for name, data in zip(songs["test"], pool.map(fetch, songs["test"])):
                z.writestr(name, data)
        print("%d test songs" % len(songs["test"]), flush=True)
