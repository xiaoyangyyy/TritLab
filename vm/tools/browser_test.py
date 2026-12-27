"""Optional end-to-end acceptance tests for the built standalone HTML (Playwright)."""

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def check(path, channel, shots=None):
    with sync_playwright() as runner:
        browser = runner.chromium.launch(channel=channel, headless=True)
        page = browser.new_page(viewport=dict(width=1440, height=960), offline=True)
        page.set_default_timeout(8000)
        errors = []
        page.on("pageerror", lambda e: (print(str(e)), errors.append(str(e))))

        def snap(name):
            if shots:
                shots.mkdir(exist_ok=True, parents=True)
                page.screenshot(path=str(shots / (name + ".png")), full_page=True)

        page.goto(path.resolve().as_uri() + "#cpu")

        def text(s):
            return page.locator(s).inner_text()

        def go(k):
            page.locator('nav a[href="#' + k + '"]').click()
            page.locator("#" + k).wait_for(state="visible")

        snap("cpu")
        assert text("#cpuStatus") == "示例暂停"
        assert text("#stepCount") == "010 步"
        page.click("#step")
        page.click("#back")
        assert text("#stepCount") == "010 步"
        page.click("#run")
        assert text("#cpuStatus") == "已停机"
        assert text("#decision .symbol") == "+1"
        page.click('[data-ev="0"]')
        assert text("#decision .symbol") == "0"
        assert "TDOT" not in text("#trace")
        page.click('[data-ev="-1"]')
        assert text("#decision .symbol") == "-1"
        page.select_option("#example", "learn_xor")
        page.click("#run")
        page.wait_for_function(
            'document.querySelector("#cpuStatus").textContent==="已停机"', timeout=30000
        )
        assert "283" in text("#decision") and "4/4" in text("#decision")
        page.select_option("#example", "add")
        page.click('[data-pc="2"]')
        page.click("#run")
        assert text("#cpuStatus") == "断点暂停"
        assert text("#stepCount") == "002 步"
        page.click("#run")
        assert text("#decision .symbol") == "13"
        page.click('[data-pc="2"]')
        page.click('[data-cell="1"]')
        page.fill("#memValue", "7")
        page.click("#memForm button.primary")
        page.click("#run")
        assert text("#decision .symbol") == "15"
        page.select_option("#base", "2")
        page.click("#run")
        assert text("#decision .symbol") == "15"
        page.select_option("#base", "3")
        page.select_option("#example", "overflow")
        page.click("#run")
        assert text("#decision .symbol") == "-9841"
        page.select_option("#overflow", "sat")
        page.click("#run")
        assert text("#decision .symbol") == "9841"
        page.select_option("#overflow", "trap")
        page.click("#run")
        assert "溢出" in text("#cpuError")
        page.click("#back")
        assert page.locator("#cpuError").is_hidden()
        page.select_option("#overflow", "auto")
        page.click("#edit")
        page.fill("#codeInput", "LI R1 4\nLI R2 3\nMUL R3 R1 R2\nOUT R3\nHALT")
        page.click("#editForm button.primary")
        page.click("#run")
        assert text("#decision .symbol") == "12"
        page.click("#guide")
        assert "ARGMAX" in text("#modalBody")
        page.keyboard.press("Escape")
        go("digits")
        snap("digits")
        page.fill("#sampleIndex", "42")
        page.click("#indexForm button")
        assert text(".pred-no") == "1"
        page.click("#toVM")
        page.locator("#cpu").wait_for(state="visible")
        page.click("#run")
        page.wait_for_function('document.querySelector("#cpuStatus").textContent==="已停机"')
        assert text("#decision .symbol") == "1"
        assert text("#stepCount") == "427 步"
        go("digits")
        page.click("#clearDigit")
        assert text(".pred-no") == "–"
        page.locator("#pixel").click()
        assert text(".pred-no") != "–"
        page.select_option("#modelName", "fp32")
        assert page.locator("#toVM").is_disabled()
        page.select_option("#modelName", "t3")
        page.click("#mistake")
        assert "预测错误" in text("#prediction")
        page.click('[data-unit="1,11"]')
        assert "乘积" in text("#modalBody")
        page.click("#jumpUnit")
        page.locator("#cpu").wait_for(state="visible")
        assert text("#pcText") == "PC 300" and "TDOT" in text(".here")
        page.click("#step")
        assert "ACC" in text("#trace")
        go("train")
        page.click("#onceTrain")
        assert "第 1 " in text("#epoch")
        page.click("#startTrain")
        page.wait_for_function("toy.epoch>=35")
        page.click("#startTrain")
        assert page.evaluate("trainer===null")
        snap("train")
        page.click("#tMap", position=dict(x=70, y=40))
        expect = page.evaluate("infer(toy.t.snap,toy.point).pred")
        page.click("#trainVm")
        page.locator("#cpu").wait_for(state="visible")
        page.click("#run")
        page.wait_for_function('document.querySelector("#cpuStatus").textContent==="已停机"')
        assert text("#decision .symbol") == str(expect)
        go("compare")
        assert page.locator("#cpuTiming .benchbar").count() == 5
        assert page.locator("#speed option").count() == 3
        assert page.locator("#failures button").count() == 33
        page.click('[data-case="37"]')
        page.locator("#digits").wait_for(state="visible")
        assert "预测错误" in text("#prediction")
        assert text(".pred-no") == "5"
        go("compare")
        assert page.evaluate(
            "new Set([...document.querySelectorAll('[id]')].map(el=>el.id)).size===document.querySelectorAll('[id]').length"
        )
        snap("compare")
        page.click("#liveTest")
        page.wait_for_function('!document.querySelector("#liveTest").disabled', timeout=90000)
        print(text("#liveState"))
        assert "通过" in text("#liveState")
        for width in (1280, 1024, 820, 390):
            page.set_viewport_size(dict(width=width, height=850))
            for k in ("compare", "train", "digits", "cpu"):
                go(k)
                if k == "cpu":
                    page.select_option("#example", "sensor")
                    page.click("#run")
                if width == 390 or k == "cpu" and width == 1280:
                    snap(k + "-" + str(width))
                layout = page.evaluate(
                    "({width:document.documentElement.scrollWidth,client:innerWidth})"
                )
                assert layout["width"] <= width, (width, k, layout)
        assert not errors, errors
        print("Offline browser tests OK", browser.version)
        browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--path", type=Path, default=ROOT / "TritLab.html")
    p.add_argument("--channel", default="chrome")
    p.add_argument("--shots", type=Path)
    a = p.parse_args()
    check(a.path, a.channel, a.shots)
