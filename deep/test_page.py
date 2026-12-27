"""Offline smoke and interaction tests for the delivered standalone experiment."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright


def test(filename, shots, channel):
    with sync_playwright() as pw, TemporaryDirectory() as td:
        b = pw.chromium.launch(channel=channel, headless=True)
        page = b.new_page(offline=True, viewport={"width": 1400, "height": 975}, accept_downloads=True)
        errors = []
        requests = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda req: requests.append(req.url))
        page.set_default_timeout(12000)
        page.goto(filename.resolve().as_uri())
        assert not errors, errors
        page.locator("#prompt").wait_for()

        def verify():
            assert page.locator("#error").is_hidden(), page.locator("#error").inner_text()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), (
                page.evaluate("[innerWidth,document.documentElement.scrollWidth]")
            )
            issue = page.evaluate(
                """() => Array.from(document.querySelectorAll('table,section,.panel,.prediction,button,nav')).filter(e=>e.clientWidth && e.scrollWidth>e.clientWidth+2).map(e=>[e.tagName,e.className,e.scrollWidth,e.clientWidth])"""
            )
            assert not issue, issue
            assert not errors, errors

        def shot(name):
            verify()
            if shots:
                shots.mkdir(exist_ok=True, parents=True)
                page.screenshot(path=str(shots / (name + ".png")), full_page=True)

        def tab(t):
            page.locator(f'[data-task="{t}"]').click()
            verify()

        def select(k):
            page.locator("#format").select_option(k)
            verify()

        def primary():
            return page.locator(".prediction.alt .rating").first.inner_text()

        def csv(file):
            with page.expect_download() as info:
                page.locator("#download").click()
            saved = Path(td) / file
            info.value.save_as(saved)
            assert saved.read_bytes() == (filename.parent / "results" / file).read_bytes()

        shot("gpt")
        assert page.locator(".prediction").count() == 2
        csv("scores.csv")
        for kind in ["W4", "W8", "FP16", "B1", "PTQ", "T3"]:
            select(kind)
            assert primary()
        old = page.locator("#prompt").input_value()
        page.locator("#append").click()
        assert len(page.locator("#prompt").input_value()) == len(old) + 1
        page.locator("#prompt").fill("测试")
        assert page.locator("#validation").is_visible() and page.locator("#append").is_disabled()
        page.locator("#prompt").fill("a" * 64)
        assert page.locator("#append").is_disabled()
        page.locator("#change").click()
        assert page.locator("#append").is_enabled()
        page.locator('#size-switch [data-val="cap"]').click()
        shot("cap")
        for k in ["B1", "W8", "W4", "FP16", "T3"]:
            select(k)
        tab("cnn")
        shot("cnn")
        for v in ["W8", "FP16", "T3", "B1", "PTQ", "Cal"]:
            select(v)
        first = page.locator("#imageindex").inner_text()
        page.locator("#more").click()
        assert first != page.locator("#imageindex").inner_text()
        page.locator("#samples button").nth(6).click()
        orig = page.locator("#mainimg").evaluate("e=>e.toDataURL()")
        page.locator("#cover").fill("16")
        assert orig != page.locator("#mainimg").evaluate("e=>e.toDataURL()")
        assert "16" in page.locator("#nrows").inner_text()
        tab("gcn")
        shot("gcn")
        rate = page.locator("#graph-rate").inner_text()
        page.locator("#mix").fill("0")
        assert rate != page.locator("#graph-rate").inner_text()
        page.locator("#another").click()
        assert "2 / 50" in page.locator("#graph-id").inner_text()
        select("B1")
        tab("logic")
        shot("logic")
        csv("reasoning.csv")
        page.locator('#factor-1 [data-val="b"]').click()
        assert "未知" in page.locator("#expression").inner_text()
        page.locator('#space [data-val="bits"]').click()
        page.locator('#encoder [data-val="t3"]').click()
        assert "97.73%" in page.locator("#content").inner_text()
        for width in [1024, 891, 768, 390, 320]:
            page.set_viewport_size({"width": width, "height": 810})
            for t in ["gpt", "cnn", "gcn", "logic"]:
                tab(t)
                if t == "gpt":
                    page.locator('#size-switch [data-val="cap"]').click()
                    verify()
                    page.locator('#size-switch [data-val="fixed"]').click()
                if width == 390:
                    shot(t + "-small")
        assert not [r for r in requests if not r.startswith(("file:", "data:", "blob:"))]
        assert not errors, errors
        print("Offline test passed", b.version, "6 widths, all tasks, model selection, sliders, CSV")
        b.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=Path, default=Path("TritLab-Deep.html"))
    p.add_argument("--shots", type=Path)
    p.add_argument("--channel", default="chrome")
    opt = p.parse_args()
    test(opt.file, opt.shots, opt.channel)
