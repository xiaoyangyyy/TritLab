"""Read back an offline HTML experiment. Check embedded models and table parity."""

import argparse
import base64
import json
from html.parser import HTMLParser
from pathlib import Path

from audit import demand, run_id, strict_json
from build_app import payload
from codec import parse
from spec import MODES, ROOT, fit_width, sha


class Assets(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.current = None
        self.scripts = {}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in {"script", "img", "iframe"}:
            demand("src" not in a, "unexpected dependency")
        if tag == "link" and "href" in a:
            demand(a["href"].startswith("data:"), "external asset")
        if tag == "script":
            self.current = a.get("id", "app")
            demand(self.current not in self.scripts, "duplicate code section")
            self.scripts[self.current] = ""

    def handle_data(self, data):
        if self.current:
            self.scripts[self.current] += data

    def handle_endtag(self, tag):
        if tag == "script":
            self.current = None


def check(path, tables, preview=False):
    text = path.read_text("utf8")
    assets = Assets()
    assets.feed(text)
    assets.close()
    demand(set(assets.scripts) == {"records", "weights", "engine", "app"}, "script sections")
    data = json.loads(assets.scripts["records"])
    expected = payload(ROOT / "runs", tables, preview, write_memory=False)
    demand(data == expected, "embedded results differ")
    scripts = "\n".join(
        (ROOT / f).read_text("utf8")
        for f in ("app.js", "views.js", "charts.js", "capacity.js", "support.js", "try.js")
    )
    demand(scripts.strip() in assets.scripts["app"], "stale JS")
    demand(assets.scripts["engine"] == (ROOT / "trial_worker.js").read_text("utf8"), "worker")
    demand((ROOT / "scale.css").read_text("utf8").strip() in text, "stale CSS")
    embedded = json.loads(assets.scripts["weights"])
    demand(set(embedded) == {"slot", "width"}, "model collections")
    for k, group in embedded.items():
        demand(set(group) == set(MODES), "model count")
        for m, s in group.items():
            d = 96 if k == "width" else fit_width(1 << 20, m)
            f = ROOT / "runs" / (run_id(d, m, 101) + ".json")
            r = strict_json(f)
            b = base64.b64decode(s, validate=True)
            demand(parse(b) == (d, m, len(b)) and sha(b) == r["model_sha256"], "embedded model")
    print(
        "HTML verified",
        len(data["individual"]),
        "runs,",
        len(data["summary"]),
        "summaries, 10 model payloads",
    )
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=Path)
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    default = ROOT / ("preview.html" if a.preview else "TritLab-Scale.html")
    check(a.file or default, ROOT / ("preview" if a.preview else "tables"), a.preview)
