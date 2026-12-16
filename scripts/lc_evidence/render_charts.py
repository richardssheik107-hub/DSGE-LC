"""Optional PNG export and offline Chromium smoke test of the verified overview."""

import argparse
import json
import struct
from pathlib import Path

from . import overview
from .record import audit, digest, private_directory, read, require, write_json

PICTURES = {"demand": "01_需求权重与期现价格.png", "cost": "02_生产成本与期现价格.png"}


def ready(tab, uri):
    issues = []
    tab.on("pageerror", lambda error: issues.append(str(error)))
    tab.goto(uri)
    tab.evaluate("document.fonts.ready")
    require(tab.locator("html").get_attribute("data-ready") == "yes" and not issues, "Rendering errors")
    require(tab.evaluate("document.body.scrollWidth<=window.innerWidth"), "Overflow")
    return issues


def browser_checks(browser, uri):
    results = {}
    for width in (390, 1280):
        tab = browser.new_page(viewport={"width": width, "height": 900}, accept_downloads=True)
        errors = ready(tab, uri)
        tab.locator('#window [data-v="68"]').click()
        tab.locator("#h").focus()
        tab.keyboard.press("End")
        require(tab.locator("#hLabel").inner_text() == "第 68 期", "Last month")
        tab.locator('#units [data-v="level"]').click()
        tab.locator('#shock [data-v="cost"]').click()
        require(
            tab.locator("#plots .values .cost").count() == 9
            and tab.locator("#plots .values .demand").count() == 0,
            "Target",
        )
        tab.locator("#reset").click()
        require(tab.locator("#hLabel").inner_text() == "第 0 期", "Reset")
        for index in range(5):
            tab.locator("#identity").select_option(index=index)
            for h in range(4):
                tab.locator(f'#treeH [data-v="{h}"]').click()
                body = tab.locator("#idTable").inner_text()
                require(
                    "总响应" in body and not any(s in body for s in ("undefined", "NaN", "Infinity")),
                    "Terms",
                )
        # Chromium uses a private, per-context download path. No web request.
        saved = {}
        for item, k in (
            ("csv", "response"),
            ("trees", "branch"),
            ("identityCsv", "account"),
            ("directions", "signs"),
        ):
            if item == "directions":
                tab.locator('[data-tab="signals"]').click()
            with tab.expect_download() as handle:
                tab.locator("#" + item).click()
            loc = handle.value.path()
            saved[k] = digest(loc)
            require(saved[k] == digest(audit(k).with_suffix(".csv"), True), "Export bytes differ")
        for k in [
            "dated_no_B",
            "index",
            "dated_growth",
            "dated_postclose_no_M",
            "dated_levels",
            "dated_no_M",
            "dated_price_now",
            "dated_postclose",
        ]:
            tab.locator("#clockRule").select_option(k)
            require(tab.locator("#releaseResults .bar").count() == 5, "Information panel")
        for name in ("signals", "market", "scope", "response"):
            tab.locator('[data-tab="' + name + '"]').click()
            require(tab.locator("#" + name).is_visible(), "Selected view")
            if name == "market":
                for v in ("survey", "end"):
                    tab.locator('#quote [data-v="' + v + '"]').click()
                    for e in [0, 25, 50, 100, 200, 500]:
                        tab.locator(f'#error [data-v="{e}"]').click()
                        require(tab.locator("#gauge svg").count() == 1, "Missing interval")
                for v in ("later_built_t_per_year", "design_t_per_year"):
                    tab.locator("#plant").select_option(v)
                    for i in range(10):
                        tab.locator("#bond").select_option(index=i)
            require(tab.evaluate("document.body.scrollWidth<=innerWidth"), "Viewport overflow")
            visible = tab.locator("#" + name).inner_text()
            require(
                not any(bad in visible for bad in ("undefined", "NaN", "Infinity", "@@DATA@@")),
                "Bad display",
            )
        require(not errors, "Console errors")
        results[str(width)] = {
            "downloads": saved,
            "equation_views": 20,
            "views": 4,
            "quote_cells": 12,
            "plant_cells": 20,
            "calendars": 8,
        }
        tab.close()
    return results


def produce(source, out, binary):
    from playwright.sync_api import sync_playwright

    overview.build()
    require(digest(source) == read(audit("overview"))["html_sha256"], "Rebuild local HTML")
    uri = source.resolve().as_uri()
    target = private_directory(out)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=str(binary) if binary else None)
        try:
            r = {
                "html": digest(source),
                "browser": browser.version,
                "checks": browser_checks(browser, uri),
                "pictures": {},
            }
            for key, file in PICTURES.items():
                tab = browser.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=2)
                errors = ready(tab, uri + "?sheet=" + key)
                require(tab.locator("#plots article:visible").count() == 8, "Panel layout")
                require(tab.evaluate("document.body.getBoundingClientRect().bottom<=900"), "Cropped export")
                require(
                    tab.evaluate(
                        "[...document.querySelectorAll('.plot .top')].every(e=>e.offsetHeight<=35 && e.scrollWidth<=e.clientWidth+1)"
                    ),
                    "Wrapped title",
                )
                raw = tab.screenshot(type="png")
                require(struct.unpack(">II", raw[16:24]) == (3200, 1800) and not errors, "Export")
                with (target / file).open("xb") as f:
                    f.write(raw)
                r["pictures"][file] = digest(target / file)
                tab.close()
        finally:
            browser.close()
    write_json(target / "浏览器检查.json", r)
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--html", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--browser", type=Path)
    args = cli.parse_args()
    print(json.dumps(produce(args.html, args.out, args.browser)["pictures"], ensure_ascii=False))
