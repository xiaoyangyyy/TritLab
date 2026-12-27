"""End-to-end UI tests for both releases, local file URI and offline Chromium."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test(path, channel):
    with TemporaryDirectory() as tmp, sync_playwright() as driver:
        browser = driver.chromium.launch(channel=channel, headless=True)
        page = browser.new_page(
            viewport={"width": 1440, "height": 930}, offline=True, accept_downloads=True
        )
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(12000)
        page.goto(path.resolve().as_uri())
        advanced = page.evaluate("!!DATA.mind")

        def click(s):
            page.locator(s).click()

        def select(view):
            if advanced:
                click('[data-pane="' + view + '"]')

        def back():
            click('nav a[href="#mind"]')
            page.locator("#mind").wait_for(state="visible")

        def run(expected):
            page.locator("#cpu").wait_for(state="visible")
            click("#run")
            page.wait_for_function("cpu.halted")
            assert page.evaluate("cpu.out.map(Number)") == expected
            back()

        def download(node, name):
            dest = Path(tmp) / name
            with page.expect_download() as event:
                click(node)
            event.value.save_as(str(dest))
            return dest

        def text(s):
            return page.locator(s).inner_text()

        def no_overflow():
            data = page.evaluate("[document.documentElement.scrollWidth,innerWidth]")
            assert data[0] <= data[1], data
            assert page.evaluate(
                "new Set([...document.querySelectorAll('[id]')].map(n=>n.id)).size===document.querySelectorAll('[id]').length"
            )

        if advanced:
            assert "S024" in text(".m-answer") and "选择 A" in text(".m-verdict")
            click("#mBuild")
            page.wait_for_function("!!mind.rebuilt")
            assert page.evaluate("mind.rebuilt") == 242
            click("#mCPU")
            run([24, 1, 1])
            page.select_option("#mFind", "rejected")
            assert "未接纳" in text(".m-sim") and "暂缓" in text(".m-answer")
            page.fill("#mRow", "8")
            page.press("#mRow", "Enter")
            page.wait_for_function("mind.row===8")
            click("#mRules")
            assert "成立" in text(".m-outcome")
            click("#kbCPU")
            run([1])
            select("symbols")
            click("#mTeach")
            assert text(".m-big") == "128"
            click("#lB")
            assert "待定" in text('.m-chipgrid button[aria-pressed="true"]')
            f = download("#lExport", "lesson.json")
            from mind.audit import demo
            from mind.session import Session
            from mind.symbols import grounded
            from tritlab.train import load_split

            s = Session.load(f)
            assert len(s.events) == 129
            m, _, _ = demo()
            x, _ = load_split("tes")
            assert grounded(s.book, s.feedback, m, x[8].tolist())["knowledge"].infer()["value"] == 0
            click("#lReset")
            assert text(".m-big") == "0"
            page.set_input_files("#lFile", str(f))
            page.wait_for_function("mind.manual.length===1")
            assert text(".m-big") == "128"
            click("#lBack")
            click("#mCPU")
            run([24, 1, 0])
            select("learn")
            click("#lUndo")
            assert not page.evaluate("mind.manual.length")
            page.select_option("#lOrder", "active")
            click('[data-budget="32"]')
            click("#lNext")
            assert text(".m-big") == "33"
            page.select_option("#lGate", "-1")
            click("#lBack")
            click("#mCPU")
            run([24, 1, -1])
            click("#mSketch")
            click("#clearDigit")
            click("#toMind")
            assert "自定义手写图" in text(".m-picture")
            assert page.evaluate("mind.custom.every(x=>x===0)")
            select("study")
            assert (
                "-0.66" in text(".m-diff") and "91.09%" in page.locator(".m-combo").first.inner_text()
            )
            page.select_option("#stHead", "mlp")
            page.select_option("#stTable", "3")
            assert "固定 80%" in text("#stMetric")
            page.select_option("#stSubset", "all")
            click("#stVerify")
            page.wait_for_function('!document.querySelector("#stVerify").disabled', timeout=90000)
            assert "自检通过" in text("#stStatus"), text("#stStatus")
            print(text("#stStatus"), flush=True)
            click("#stRule")
            assert "induced" in text(".m-rulelist")
            select("domains")
            assert "87.31%" in text(".m-three") and "60.10%" in text(".m-three")
            page.select_option("#dKind", "t3a3")
            for method in ["symbols", "query_symbols", "mlp", "head", "knn", "guarded"]:
                page.select_option("#dMethod", method)
                for metric in ["accuracy", "old", "novel", "fixed.utility"]:
                    page.select_option("#dMetric", metric)
                    assert "NaN" not in text("#labMain")
        select("logic")
        page.select_option("#kbCase", "parcel")
        assert "存在冲突" in text(".m-explanation") and "暂缓" in text(".m-outcome")
        click('[data-what="2"]')
        assert "原结论为未知" in text(".m-outcome")
        click("#kbCPU")
        run([1])
        click("#kbRestore")
        click('[data-remove="2"]')
        assert "成立" in text(".m-outcome")
        kb = download("#kbSave", "kb.json")
        assert len(json.loads(kb.read_text(encoding="utf8"))["observations"]) == 3
        click("#kbBack")
        assert "暂缓" in text(".m-outcome")
        page.set_input_files("#kbFile", str(kb))
        page.wait_for_function("lab.doc.observations.length===3")
        click("#kbAdd")
        page.select_option("#kbInput", "seal")
        page.fill("#kbSource", "第二复核")
        page.select_option("#kbValue", "-1")
        click("#kbFact button.primary")
        assert "存在冲突" in text(".m-explanation")
        click("#kbEdit")
        page.fill("#kbText", '{"format":"TLKB4","inputs":["test"],"goal":"bad","rules":[]}')
        click("#kbApply")
        assert "未声明" in text("#kbError")
        click("#kbCancel")
        page.select_option("#kbCase", "review")
        click("#kbCPU")
        run([0])
        for width in (1440, 1280, 1110, 1024, 900, 810, 670, 540, 390, 320):
            page.set_viewport_size({"width": width, "height": 870})
            for pane in ("logic", "symbols", "learn", "study", "domains") if advanced else ("logic",):
                select(pane)
                no_overflow()
        assert not errors, errors
        print("Cognitive UI OK", browser.version, "extended", advanced)
        browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--path", type=Path, default=ROOT / "TritLab.html")
    p.add_argument("--channel", default="chrome")
    args = p.parse_args()
    test(args.path, args.channel)
