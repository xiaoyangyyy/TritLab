"""Reproduce the screenshots in both READMEs with Playwright and a local Chrome install."""

from pathlib import Path

from playwright.sync_api import sync_playwright

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[1]


def capture(browser, folder, name):
    page = browser.new_page(viewport={"width": 1216, "height": 940}, offline=True)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        page.set_default_timeout(20000)
        page.goto((ROOT / folder / name).as_uri())
        if folder == "deep":
            page.locator('[data-task="cnn"]').click()
            page.locator("#mainimg").wait_for()
        elif folder == "vm":
            page.locator("#mind").wait_for()
        else:
            page.locator("#chart svg").wait_for()
        page.evaluate("document.fonts.ready")
        page.evaluate(
            "new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok)))"
        )
        assert not errors, errors
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        height = {"vm": 578, "deep": 940, "scale": 780}[folder]
        page.screenshot(
            path=str(OUTPUT / (folder + "-demo.png")),
            animations="disabled",
            clip={"x": 0, "y": 0, "width": 1216, "height": height},
        )
    finally:
        page.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome",
            headless=True,
            args=["--disable-gpu", "--disable-background-networking"],
        )
        for folder, name in (
            ("vm", "TritLab.html"),
            ("deep", "TritLab-Deep.html"),
            ("scale", "TritLab-Scale.html"),
        ):
            capture(browser, folder, name)
        browser.close()
