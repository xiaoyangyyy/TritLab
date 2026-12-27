"""An independent-corpus and schedule check of a storage-budget interaction.
The design is in REPLICATION.md. All comparisons pair model seeds before averaging.
"""

import argparse
import gc
import itertools
import math
import random
import shutil
import statistics
import unicodedata
import urllib.request

import numpy as np

from analyze import ci, save_csv
from audit import check_record, demand, file_digest, near, strict_json
from gpu import GPU, HostPressure, commit_mib
from prepare_data import IDS_SHA
from resample import weights
from spec import BATCH, INTERVAL, PRIMARY_CAPS, ROOT, SEEDS, STEPS, T, corpus, fit_width, samples, sha
from sweep import desired
from train import atomic, run, tag

SOURCE = "https://www.gutenberg.org/cache/epub/2701/pg2701.txt"
TEXT_SHA = "05d922641040bdfc1731da885f7c76c39472f6f7c896d95b2c5fdabbe8c3133a"
MELVILLE = {
    "train": "85d0688eb78902dd9b5c14d5e7c0e2ad1f2299b20f0e6ab3250ab8a5c7a1f01f",
    "valid": "ae77c9412c6314fc044fcbf79b6ceaf5826eece785c69fb80db740f6295463a9",
    "test": "07aa912e2128ee63efc0ee1d3dbae39e36fed67cfc79d0620a552faba791954e",
}
LEVELS = (256 << 10, 2 << 20, 8 << 20)
FORMATS = ("FP16", "INT4", "T3")
CONDITIONS = (("tiny", 1), ("moby", 1), ("moby", 3), ("tiny", 3))
BASE = ROOT / "replica"
OUT = ROOT / "replication_tables"
PLAN = ROOT / "REPLICATION.md"
SPLITS = ("train", "valid", "test")


def melville(fetch=False):
    path = ROOT / "data/pg2701.txt"
    if not path.exists() and not fetch:
        raise FileNotFoundError("python replication.py --fetch")
    if path.exists():
        raw = path.read_bytes()
    else:
        with urllib.request.urlopen(SOURCE, timeout=60) as req:
            raw = req.read(4_000_000)
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    body = text[text.index("Call me Ishmael.") : text.index("*** END OF THE PROJECT GUTENBERG")]
    body = body.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-", "–": "-"}))
    normalized = "".join(x for x in unicodedata.normalize("NFKD", body) if not unicodedata.combining(x))[
        :1115394
    ]
    chars = corpus()[-1]
    ix = {c: i for i, c in enumerate(chars)}
    seq = np.fromiter((ix.get(c, ix[" "]) for c in normalized), np.uint8)
    demand(sha(seq) == TEXT_SHA, "different normalized edition")
    a = (seq[:892315], seq[892315:1003854], seq[1003854:], chars)
    demand({k: sha(v) for k, v in zip(SPLITS, a)} == MELVILLE, "unexpected text split")
    if not path.exists():
        atomic(path, raw)
    if fetch:
        print(
            "Raw", sha(raw), "normalized", sha(seq), "replacements", sum(x not in ix for x in normalized)
        )
    return a


def directory(text, ratio):
    if (text, ratio) == CONDITIONS[0]:
        return ROOT / "runs"
    return BASE / f"{text}-{ratio}x"


def jobs():
    # Complete the independent short-budget comparison first. Within a phase model order
    # is shuffled across capacities and formats. Long runs for both books are interleaved.
    for group in [CONDITIONS[1:2], CONDITIONS[2:]]:
        for seed in SEEDS:
            block = [(c, k, b, m, seed) for (c, k), b, m in itertools.product(group, LEVELS, FORMATS)]
            random.Random(187000 + seed + len(group) * 7).shuffle(block)
            yield from block


def filename(text, k, b, m, seed):
    return directory(text, k) / (tag(fit_width(b, m), m, seed) + ".json")


def document():
    df = list(jobs())
    assert len(df) == len({filename(*job) for job in df}) == 162
    assert all(b in PRIMARY_CAPS for b in LEVELS)
    print("Protocol SHA-256", file_digest(PLAN))
    print("Reused 54; planned", len(df), "new; complete", sum(filename(*j).exists() for j in df))
    print("Additional training targets", sum(k * BATCH * STEPS * T for c, k, b, m, s in df))
    for b in LEVELS:
        print(b, {m: fit_width(b, m) for m in FORMATS})


def freeze():
    """Record the local plan before looking at any new training results."""
    lock = BASE / "protocol.sha256"
    BASE.mkdir(exist_ok=True)
    stamp = (file_digest(PLAN) + "\n").encode("ascii")
    if lock.exists():
        demand(lock.read_bytes() == stamp, "protocol changed since the first job")
    else:
        demand(not any(filename(*j).exists() for j in jobs()), "missing protocol stamp")
        atomic(lock, stamp)
    return lock


def train_set(part="all", limit=None, reserve=960):
    schedule = [
        j
        for j in jobs()
        if part == "all" or part == "short" and j[1] == 1 or part == "long" and j[1] == 3
    ]
    freeze()
    books = {"moby": melville(), "tiny": corpus()}
    cache = {}
    count = deferred = 0
    if commit_mib() < reserve + 400:
        return 10
    g = GPU()
    try:
        for text, k, b, m, seed in schedule:
            if limit is not None and count >= limit:
                break
            if filename(text, k, b, m, seed).exists():
                continue
            if shutil.disk_usage(ROOT).free < 400 << 20:
                return 12
            d = fit_width(b, m)
            if (k, b, m) not in cache:
                cache[k, b, m] = desired(d, m, k * STEPS, BATCH, books[text])
            if commit_mib() < cache[k, b, m] + reserve:
                deferred += 1
                continue
            print("start", text, k, b, m, seed, "commit", commit_mib(), flush=True)
            result = run(
                g,
                directory(text, k),
                d,
                m,
                seed,
                steps=k * STEPS,
                interval=k * INTERVAL,
                data=books[text],
                keep=False,
                profile=False,
            )
            demand(len(result["train"]["trace"]) == 12, "unmatched validation budget")
            count += 1
            gc.collect()
    except HostPressure as e:
        print("Stopped between blocks", e)
        return 10
    finally:
        g.close()
    print("new", count, "deferred", deferred)
    return 10 if deferred else 0


def read_data(full=True):
    lock = BASE / "protocol.sha256"
    demand(lock.read_text("ascii").strip() == file_digest(PLAN), "protocol stamp")
    original = {k: sha(x) for k, x in zip(SPLITS, corpus())}
    original["dickens"] = IDS_SHA
    data = {}
    nums = {}
    records = []
    seen = {"moby": {}, "tiny": {}}
    original_pairs = {}
    for seed in SEEDS:
        short = samples(seed, 892315, STEPS, BATCH)
        long = samples(seed, 892315, 3 * STEPS, BATCH)
        demand(np.array_equal(short, long[:STEPS]), "unmatched training prefix")
    for text, k in CONDITIONS[1:]:
        folder = directory(text, k)
        names = {
            filename(text, k, b, m, seed).stem
            for b, m, seed in itertools.product(LEVELS, FORMATS, SEEDS)
        }
        for ext in ("npz", "json"):
            demand(
                {p.stem for p in folder.glob(f"d*-*.{ext}")} == names,
                f"unexpected or missing runs in {folder}",
            )
    for (text, k), b, m, seed in itertools.product(CONDITIONS, LEVELS, FORMATS, SEEDS):
        p = filename(text, k, b, m, seed)
        r = strict_json(p)
        hashes = MELVILLE if text == "moby" else original
        check_record(p.parent, r, hashes, full, seen[text], require_sweep=False)
        d = fit_width(b, m)
        demand((r["d"], r["mode"], r["seed"]) == (d, m, seed), "wrong run")
        demand(
            (r["steps"], r["batch"], r["interval"], r["lr_mul"])
            == (k * STEPS, BATCH, k * INTERVAL, 1.0),
            "schedule",
        )
        tr = r["train"]
        demand(len(tr["trace"]) == 12 and set(r["score"]) == set(hashes) - {"train"}, "malformed scores")
        demand(len(bytes.fromhex(r["model_sha256"])) == 32, "bad checkpoint signature")
        for a in ("init", "order", "cfg"):
            key = (a, d, seed, k if a != "init" else 0)
            demand(original_pairs.setdefault(key, tr["ids"][a]) == tr["ids"][a], "cross-book pairing")
        sc = r["score"]["test"]
        row = dict(
            corpus=text,
            schedule=k,
            capacity=b,
            mode=m,
            d=d,
            seed=seed,
            run=r["id"],
            params=r["params"],
            bytes=r["bytes"],
            tokens=r["tokens"],
            val_ppl=math.exp(tr["best_val"]),
            best_step=tr["best_step"],
            clip_fraction=tr["clipped_fraction"],
            test_bpc=sc["bpc"],
            test_ppl=sc["ppl"],
            test_acc=sc["acc"],
            sha256=r["model_sha256"],
        )
        records.append(row)
        data.setdefault((text, k, b, m), []).append(row)
        with np.load(p.with_suffix(".npz"), allow_pickle=False) as fs:
            nums.setdefault((text, k, b, m), []).append(fs["test_nll"] / math.log(2))
    blocks = {k: np.stack(v) for k, v in nums.items()}
    demand(len(blocks) == 36 and all(v.shape == (6, 1742) for v in blocks.values()), "unpaired runs")
    return data, blocks, records


def sign_test(values):
    """Exact two-sided sign test, excluding exact ties."""
    n = sum(v != 0 for v in values)
    k = min(sum(v > 0 for v in values), sum(v < 0 for v in values))
    return min(1.0, 2.0 * sum(math.comb(n, j) for j in range(k + 1)) / (2**n))


def summarize(data, blocks):
    out = []
    contrasts = []
    individual = []
    for (text, k, b, m), rows in data.items():
        bpc = statistics.fmean(x["test_bpc"] for x in rows)
        near(bpc, float(blocks[text, k, b, m].mean()))
        out.append(
            dict(
                corpus=text,
                schedule=k,
                capacity=b,
                mode=m,
                d=rows[0]["d"],
                n=len(rows),
                params=rows[0]["params"],
                bytes=rows[0]["bytes"],
                tokens=rows[0]["tokens"],
                test_bpc=bpc,
                test_ppl=2**bpc,
                validation_ppl=statistics.geometric_mean(x["val_ppl"] for x in rows),
                test_acc=statistics.fmean(x["test_acc"] for x in rows),
                clip_fraction=statistics.fmean(x["clip_fraction"] for x in rows),
                median_step=statistics.median(x["best_step"] for x in rows),
            )
        )
    wc, ws = weights(1742, 64, 6, 4096, seed=28589)

    def contrast(text, k, mode, metric, b, values):
        v = values.mean(1).tolist()
        estimate, lo, hi = ci(v)
        boot = ((wc @ values.astype(np.float32).T) * ws).sum(1)
        bot, top = map(float, np.quantile(boot, [0.025, 0.975]))
        info = dict(corpus=text, schedule=k, format=mode, metric=metric, capacity=b)
        main = text == "moby" and k == 1 and mode == "FP16" and metric == "C"
        contrasts.append(
            dict(
                **info,
                primary=int(main),
                n=len(v),
                bpc=estimate,
                low=lo,
                high=hi,
                block_low=bot,
                block_high=top,
                ratio=2**estimate,
                positive=sum(x > 0 for x in v),
                negative=sum(x < 0 for x in v),
                p_sign=sign_test(v),
            )
        )
        for seed, x in zip(SEEDS, v):
            individual.append(dict(**info, seed=seed, bpc=x))

    for text in ("tiny", "moby"):
        for baseline in ("FP16", "INT4"):
            endpoints = {}
            for k in (1, 3):
                delta = {}
                for b in LEVELS:
                    delta[b] = blocks[text, k, b, "T3"] - blocks[text, k, b, baseline]
                    contrast(text, k, baseline, "D", b, delta[b])
                endpoints[k] = delta[LEVELS[-1]] - delta[LEVELS[0]]
                contrast(text, k, baseline, "C", None, endpoints[k])
            contrast(text, None, baseline, "change_C", None, endpoints[3] - endpoints[1])
        for b, m in itertools.product(LEVELS, FORMATS):
            contrast(text, None, m, "long_minus_short", b, blocks[text, 3, b, m] - blocks[text, 1, b, m])
    demand(
        len(out) == 36 and len(contrasts) == 54 and sum(q["primary"] for q in contrasts) == 1,
        "contrasts",
    )
    return out, contrasts, individual


def analyze(dest=OUT, full=True):
    data, blocks, raw = read_data(full)
    result, tests, pairs = summarize(data, blocks)
    dest.mkdir(exist_ok=True)
    save_csv(dest / "replica_raw.csv", raw)
    save_csv(dest / "replica_summary.csv", result)
    save_csv(dest / "replica_contrasts.csv", tests)
    save_csv(dest / "replica_pairs.csv", pairs)
    print(len(raw), "measurements; new", len(list(jobs())))
    print("Primary", next(x for x in tests if x["primary"]))
    return result, tests, pairs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", action="store_true")
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--fetch", action="store_true")
    group.add_argument("--train", action="store_true")
    group.add_argument("--analyze", action="store_true")
    p.add_argument("--part", choices=("all", "short", "long"), default="all")
    p.add_argument("--limit", type=int)
    p.add_argument("--reserve", type=int, default=960)
    a = p.parse_args()
    if a.plan:
        document()
    if a.freeze:
        print(freeze().read_text("ascii").strip())
    if a.fetch:
        melville(True)
    if a.train:
        raise SystemExit(train_set(a.part, a.limit, a.reserve))
    if a.analyze:
        analyze()
