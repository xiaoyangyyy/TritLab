"""Checksummed, public task inputs. No pickled dataset files or downloaded code."""

import argparse
import gzip
import hashlib
import io
import struct
import tarfile
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parent / "data"
FASHION = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
URLS = {
    "cora.tgz": "https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz",
    "tiny.txt": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
}
DIGESTS = {
    "cora.tgz": "0d4ed463d1627bb7f3e8420effe8f5545fd492ae8f88dab44ce86cee7b26d7e8",
    "tiny.txt": "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
}


def load_bytes(name, fetch=False):
    f = DIR / name
    if f.is_file():
        b = f.read_bytes()
    elif fetch:
        req = urllib.request.Request(
            URLS.get(name, FASHION + name), headers={"User-Agent": "TritLab research"}
        )
        with urllib.request.urlopen(req, timeout=90) as h:
            b = h.read(32 * 1024**2)
    else:
        raise FileNotFoundError(f"{f} missing. Run python datasets.py --fetch")
    if hashlib.sha256(b).hexdigest() != DIGESTS[name]:
        raise ValueError("Unexpected data checksum for " + name)
    if not f.is_file():
        DIR.mkdir(exist_ok=True)
        f.write_bytes(b)
    return b


@lru_cache(maxsize=1)
def cora():
    with tarfile.open(fileobj=io.BytesIO(load_bytes("cora.tgz")), mode="r:gz") as tf:
        rows = tf.extractfile("cora/cora.content").read().decode("ascii").splitlines()
        cites = tf.extractfile("cora/cora.cites").read().decode("ascii").splitlines()
    ids, features, labels = {}, [], []
    for i, s in enumerate(rows):
        name, x, y = s.split("\t", 1)[0], s.split("\t", 1)[1].rsplit("\t", 1)[0], s.rsplit("\t", 1)[1]
        ids[name] = i
        labels.append(y)
        features.append(np.fromstring(x, dtype=np.float32, sep=" "))
    x = np.stack(features)
    x /= x.sum(1, keepdims=True).clip(min=1)
    names, y = np.unique(labels, return_inverse=True)
    assert len(ids) == 2708 and x.shape == (2708, 1433) and len(cites) == 5429 and len(names) == 7
    edges = {(i, i) for i in range(len(x))}
    for s in cites:
        u, v = (ids[a] for a in s.split())
        edges.update([(u, v), (v, u)])
    e = np.array(sorted(edges), np.int64).T.copy()
    d = np.bincount(e[0]) ** (-0.5)
    values = (d[e[0]] * d[e[1]]).astype(np.float32)
    return x, y.astype(np.int64), e, values, names.tolist()


def graph_split(y, seed, budget=20):
    if not 1 <= budget <= 20:
        raise ValueError("Cora budget must be 1..20")
    rng = np.random.default_rng(seed + 40000)
    # Reserve all 20 per class before drawing validation/test. Nested budgets.
    pool = np.stack([rng.permutation(np.flatnonzero(y == c))[:20] for c in range(7)])
    rest = rng.permutation(np.setdiff1d(np.arange(len(y)), pool))
    return pool[:, :budget].flatten(), rest[:500], rest[500:1500]


@lru_cache(maxsize=1)
def text_data():
    b = load_bytes("tiny.txt")
    left, right = int(0.8 * len(b)), int(0.9 * len(b))
    vocab, enc = np.unique(np.frombuffer(b[:left], np.uint8), return_inverse=True)
    lut = np.full(256, -1, np.int64)
    lut[vocab] = np.arange(len(vocab))
    s = lut[np.frombuffer(b, np.uint8)]
    assert s.min() >= 0 and len(vocab) == 65 and len(s) == 1115394
    return s[:left], s[left:right], s[right:], bytes(vocab).decode("ascii")


def lm_windows(x, block):
    # Non-overlapping target blocks. Adjacent blocks share a context character only.
    n = ((len(x) - 1) // block) * block
    return x[:n].reshape(-1, block), x[1 : n + 1].reshape(-1, block)


@lru_cache(maxsize=1)
def fashion():
    def idx(prefix, n):
        b = gzip.decompress(load_bytes(prefix + "-images-idx3-ubyte.gz"))
        t = gzip.decompress(load_bytes(prefix + "-labels-idx1-ubyte.gz"))
        if struct.unpack(">IIII", b[:16]) != (2051, n, 28, 28) or struct.unpack(">II", t[:8]) != (
            2049,
            n,
        ):
            raise ValueError("Invalid IDX file")
        return np.frombuffer(b, np.uint8, offset=16).reshape(n, 1, 28, 28).copy(), np.frombuffer(
            t, np.uint8, offset=8
        ).astype(np.int64)

    x, y = idx("train", 60000)
    xt, yt = idx("t10k", 10000)
    rng = np.random.default_rng(7319)
    rows = np.stack([rng.permutation(np.flatnonzero(y == c)) for c in range(10)])
    assert rows.shape == (10, 6000)
    tr = rows[:, 500:].flatten()
    va = rows[:, :500].flatten()
    return (x[tr], y[tr]), (x[va], y[va]), (xt, yt)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true", help="download missing public dataset files")
    args = p.parse_args()
    for k in DIGESTS:
        print(k, len(load_bytes(k, args.fetch)), "OK")
    print("Cora", cora()[0].shape, cora()[2].shape)
    print("Shakespeare", [len(x) for x in text_data()])
    print("Fashion", [len(x) for x, _ in fashion()])
