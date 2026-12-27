"""Build a completely paired interim edition from finished training tiers only."""

import argparse

from analyze import aggregate, save_csv, save_tables
from audit import audit, records
from bounded import choose, write_targets
from build_app import build
from efficiency import write as efficiency
from resample import summaries
from spec import CAPS, MODES, PRIMARY_CAPS, PRIMARY_WIDTHS, ROOT, SEEDS, WIDTHS, fit_width


def stage(n, out=None, all_levels=True):
    seeds = SEEDS[:n]
    data, _ = records(ROOT / "runs", partial=True)
    widths = [d for d in WIDTHS if all((d, m, s) in data for m in MODES for s in seeds)]
    caps = [c for c in CAPS if all((fit_width(c, m), m, s) in data for m in MODES for s in seeds)]
    if all_levels and (set(PRIMARY_WIDTHS) - set(widths) or set(PRIMARY_CAPS) - set(caps)):
        raise ValueError(f"Incomplete pairing. Found {widths} and {caps}")
    needed = {(w, m, s) for s in seeds for m in MODES for w in widths}
    needed.update((fit_width(c, m), m, s) for s in seeds for m in MODES for c in caps)
    subset = {k: v for k, v in data.items() if k in needed}
    folder = ROOT / "preview"
    opts, detail = choose(subset, caps, seeds)
    retained = sum((ROOT / "runs" / "weights" / (r["id"] + ".tdl")).exists() for r in subset.values())
    if CAPS[-1] in caps:
        retained += sum((ROOT / "runs" / "slots" / "32MiB" / (m + ".slot")).is_file() for m in MODES)
    result = audit(subset, retained)
    save_tables(folder, aggregate(subset, seeds, widths, caps), result)
    save_csv(folder / "bounded.csv", opts)
    save_csv(folder / "bounded_choices.csv", detail)
    if widths:
        write_targets(folder, subset, widths, seeds)
    efficiency(folder, subset, seeds, widths, caps)
    for length in (16, 64):
        estimates, changes = summaries(widths=widths, caps=caps, seeds=seeds, blocks=length)
        save_csv(folder / f"resample_{length * 64}.csv", estimates)
        save_csv(folder / f"resample_change_{length * 64}.csv", changes)
    print(result)
    return build(tables=folder, out=out, preview=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--some", action="store_true")
    a = p.parse_args()
    stage(a.seeds, all_levels=not a.some)
