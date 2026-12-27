"""Prepare an independent evaluation-only excerpt. Never used for training or selection."""

import argparse
import unicodedata
import urllib.request

import numpy as np

from spec import ROOT, corpus, sha, targets

URL = "https://www.gutenberg.org/cache/epub/98/pg98.txt"
RAW_SHA = "d54c2b80d40a40b982cd88852c6180bb944d95acdb028af3d0e01a1750681784"
IDS_SHA = "0d315c9c2f21cb7808efa62ef142574198c4a6261b3431eee40486bb214891eb"


def dickens(verbose=False):
    path = ROOT / "data/pg98.txt"
    if not path.is_file():
        raise FileNotFoundError(
            "Run python prepare_data.py --fetch, or supply the UTF-8 Gutenberg #98 text at data/pg98.txt"
        )
    text = path.read_bytes()
    train, valid, test, vocab = corpus()
    size = targets(test) + 1
    original = text.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    original = original[original.index("It was the best of times, it was the worst of times") :]
    s = original.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-", "–": "-"}))
    s = "".join(x for x in unicodedata.normalize("NFKD", s) if not unicodedata.combining(x))[:size]
    replacements = sum(x not in vocab for x in s)
    out = np.array([vocab.index(x) if x in vocab else vocab.index(" ") for x in s], np.uint8)
    if len(out) != size or IDS_SHA and sha(out) != IDS_SHA:
        raise ValueError("Normalized test changed: check the edition before running")
    if verbose:
        print(f"raw SHA-256 {sha(text)}, edition match {sha(text) == RAW_SHA}")
        print(f"normalized ids {len(out)}, replacement spaces {replacements}, SHA-256 {sha(out)}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    path = ROOT / "data/pg98.txt"
    if a.fetch and not path.exists():
        raw = urllib.request.urlopen(URL, timeout=45).read(4000000)
        if b"START OF THE PROJECT GUTENBERG" not in raw:
            raise ValueError("invalid source")
        path.write_bytes(raw)
    dickens(True)
