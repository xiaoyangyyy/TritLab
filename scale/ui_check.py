"""Exercise actual offline interactions and compare all browser predictions with CPU logits."""

import argparse
import json
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from audit import run_id
from cpu import Decoder, softmax
from spec import MODES, ROOT, disk_bytes, fit_width


def check(file, shots=None, channel="chrome", full=False):
    evidence = []
    errors = []
    with sync_playwright() as w:
        b = w.chromium.launch(channel=channel, headless=True, args=["--disable-gpu"])
        p = b.new_page(offline=True, viewport={"width": 1440, "height": 1000}, accept_downloads=True)
        requests = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        p.on("request", lambda r: requests.append(r.url))
        p.set_default_timeout(20000)
        p.goto(file.resolve().as_uri())

        def verify(tag):
            if errors:
                raise AssertionError(errors)
            if not p.locator("#error").is_hidden():
                raise AssertionError(p.locator("#error").inner_text())
            sizes = p.evaluate(
                """()=>[innerWidth,document.documentElement.scrollWidth,document.documentElement.clientWidth]"""
            )
            if sizes[1] > sizes[0] + 1:
                raise AssertionError((tag, sizes))
            issues = p.evaluate(
                """()=>[...document.querySelectorAll(".paper,.field,.metric-pick,.bar,.read-row,.intro,.settings,.paper h2,.next-char,.demo-grid,.section-head,.legend,.arrows,.shift,#prompt")].filter(el=>el.clientWidth>0&&el.scrollWidth>el.clientWidth+2).map(el=>[el.tagName,el.className,el.clientWidth,el.scrollWidth])"""
            )
            if issues:
                raise AssertionError((tag, issues))

        def shot(tag):
            verify(tag)
            if shots:
                shots.mkdir(parents=True, exist_ok=True)
                p.screenshot(path=str(shots / (tag + ".png")), animations="disabled", full_page=True)

        def page(name):
            p.locator('nav a[href="#' + name + '"]').click()
            p.locator('nav a[href="#' + name + '"][aria-current]').wait_for()
            verify(name)

        def waitpredict():
            p.locator("#predictions article").last.wait_for(state="visible", timeout=30000)
            assert p.locator("#predictions article").count() == 5

        def predictions(k, text):
            p.locator("#prompt").fill(text)
            p.locator("#predict").click()
            waitpredict()
            actual = p.evaluate("""()=>new Promise((resolve,reject)=>{
              const cb=e=>{if(e.data.error){reject(e.data.error);return} resolve(e.data.answers)};
              runner.addEventListener("message",cb,{once:true});
              runner.postMessage({id:-88,seq:Array.from(document.querySelector('#prompt').value,a=>DATA.vocab.indexOf(a))});
            })""")
            for mode in MODES:
                d = 96 if k == "width" else fit_width(1 << 20, mode)
                dec = Decoder(ROOT / "runs" / "weights" / (run_id(d, mode, 101) + ".tdl"))
                seq = np.array([[dec.letters.index(c) for c in text]])
                expected = softmax(dec.forward(seq)[0, -1])
                obs = np.array(actual[mode]["probs"])
                np.testing.assert_allclose(obs.sum(), 1, atol=2e-6)
                maxerr = float(np.max(np.abs(obs - expected)))
                tv = float(0.5 * np.abs(obs - expected).sum())
                assert tv < 0.003, (mode, k, tv)
                evidence.append(
                    dict(
                        pair=k,
                        mode=mode,
                        d=d,
                        prefix=text,
                        max_error=maxerr,
                        tv=tv,
                        same_top=bool(obs.argmax() == expected.argmax()),
                    )
                )

        verify("initial")
        p.locator("#chart svg").wait_for()
        shot("overview")
        if p.locator("#int-tier").count():
            tiers = p.locator("#int-tier option").evaluate_all("opts=>opts.map(q=>q.value)")
            for tier in tiers:
                p.locator("#int-tier").select_option(tier)
                assert p.locator("#int-result tbody tr").count() == (
                    11 if tier in ("oneMiB", "largeSlot", "p345k", "d1024", "d2048") else 2
                )
                verify("int " + tier)
        if p.locator("#intervals").count():
            p.locator("#intervals summary").click()
            assert p.locator("#intervals tbody tr").count() == 8
            verify("intervals")
        if p.locator("#paired-speed").count():
            p.locator("#paired-speed summary").click()
            assert p.locator("#paired-speed tbody tr").count() == 12
            verify("paired-speed")
        p.locator('#basis [data-kind="slot"]').click()
        capacities = [64, 111, 256, 384, 512, 999, 1024, 3067, 4096, 8192, 20205, 32768, 55555, 65536]
        observed = p.evaluate(
            """caps=>caps.map(k=>FMT.map(m=>{const d=fitAt(k*1024,m);return [d,bytesAt(d,m)]}))""",
            capacities,
        )
        for k, items in zip(capacities, observed):
            for m, (d, size) in zip(MODES, items):
                assert d == fit_width(k * 1024, m) and size == disk_bytes(d, m)
        p.locator("#custom-cap").fill("783")
        assert p.locator("#calc-result tbody tr").count() == 5
        p.locator("#custom-cap").fill("9")
        assert p.locator("#calc-result .warn").count() == 1
        p.locator("#restore-cap").click()
        assert int(p.locator("#custom-cap").input_value()) * 1024 == int(
            p.locator("#level").input_value()
        )
        p.locator("#baseline").select_option("INT4")
        p.locator("#metric").select_option("decode_tps")
        p.locator('[data-setting="relative"][data-opt="true"]').click()
        shot("slot-speed")
        p.locator("#metric").select_option("ppl")
        p.locator('[data-setting="relative"][data-opt="true"]').click()
        p.locator('#chart [data-idx="0"]').click()
        verify("gap")
        assert p.locator("#level").input_value() == p.locator("#level option").first.get_attribute(
            "value"
        )
        p.locator('[data-shift="1"]').click()
        p.locator('[data-setting="relative"][data-opt="false"]').click()
        p.locator('[data-format="FP32"]').click()
        assert p.locator('[data-format="FP32"]').get_attribute("aria-pressed") == "false"
        p.locator('[data-format="FP32"]').click()
        p.locator("#download").click()
        with p.expect_download() as ev:
            p.locator('[data-key="summary"]').click()
        assert ev.value.suggested_filename.endswith("-summary.csv")
        p.locator('#basis [data-kind="width"]').click()
        page("learning")
        shot("learning")
        assert p.locator("#goal-table tbody tr").count() == 5
        assert p.evaluate("""() => DATA.targets.length===25 && DATA.targets.every(row=>{
            const got = smallestModels(row.target).find(x=>x.mode===row.mode);
            return Object.keys(got).every(k => got[k] === row[k] ||
              (Number.isFinite(row[k]) && Number.isFinite(got[k]) && Math.abs(got[k]-row[k]) < 1e-8));
        })""")
        p.locator("#goal-ppl").fill("4.50")
        assert p.locator("#goal-table tr.highlight td").nth(1).inner_text().startswith("0 /")
        p.locator("#goal-ppl").fill("1")
        assert p.locator("#goal-table .warn").count() == 1
        p.locator("#goal-reset").click()
        assert float(p.locator("#goal-range").input_value()) == 5.5
        p.locator('[data-setting="clock"][data-opt="true"]').click()
        p.locator("#val").select_option("train_bpc")
        verify("clock")
        page("memory")
        p.locator("#phase").select_option("train")
        shot("train-mem")
        p.locator("#phase").select_option("prefill")
        verify("prefill")
        page("try")
        waitpredict()
        shot("try")
        kinds = p.locator("#trialset option").evaluate_all("opts=>opts.map(q=>q.value)")
        for k in kinds:
            p.locator("#trialset").select_option(k)
            waitpredict()
            predictions(k, "KING:\nWhat ")
            p.locator("#choices button").first.click()
            waitpredict()
            assert len(p.locator("#prompt").input_value()) == 12
            predictions(k, "I remember the ")
            if full:
                predictions(k, "a")
                predictions(k, "One small light, a long road.  " * 2)
                predictions(k, "P" * 64)
        p.locator("#prompt").fill("中文")
        p.locator("#predict").click()
        assert "不包含" in p.locator("#worker-status").inner_text()
        p.locator("[data-example='0']").click()
        waitpredict()
        if full:
            page("compare")
            for kind in ("width", "slot"):
                p.locator(f'#basis [data-kind="{kind}"]').click()
                opts = p.locator("#metric option").evaluate_all("opts=>opts.map(q=>q.value)")
                for m in opts:
                    p.locator("#metric").select_option(m)
                    for v in ("true", "false"):
                        p.locator(f'[data-setting="relative"][data-opt="{v}"]').click()
                        assert not p.evaluate(
                            """()=>/NaN|Infinity|undefined/.test(document.querySelector("#stage").innerHTML)"""
                        ), (kind, m, v)
                        verify(kind + m)
                p.locator("#metric").select_option("ppl")
            p.locator('#basis [data-kind="width"]').click()
        for width in [1000, 820, 738, 480, 390, 350] if full else [390]:
            p.set_viewport_size({"width": width, "height": 844})
            p.evaluate(
                "()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(()=>ok(1))))"
            )
            for tab in ("compare", "learning", "memory", "try"):
                page(tab)
                if tab == "try":
                    waitpredict()
                if width == 390:
                    shot(tab + "-phone")
                else:
                    verify(tab + str(width))
        p.locator(".method").click()
        p.locator("details summary").first.click()
        verify("footer")
        if errors:
            raise AssertionError(errors)
        if any(url.startswith(("http://", "https://")) for url in requests):
            raise AssertionError(requests)
        b.close()
    print("browser predictions", len(evidence), "max TV", max(e["tv"] for e in evidence))
    return evidence


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=Path, default=ROOT / "TritLab-Scale.html")
    p.add_argument("--shots", type=Path)
    p.add_argument("--channel", default="chrome")
    p.add_argument("--full", action="store_true")
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    evidence = check(args.file, args.shots, args.channel, args.full)
    if args.save:
        args.save.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf8")
