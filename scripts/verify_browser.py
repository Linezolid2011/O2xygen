"""Comprehensive real-Chromium acceptance using only isolated temporary saves.

The script starts the actual application in-process on a random loopback port,
lets it materialize the built-in world in a TemporaryDirectory, and shuts down
both browser and server. It never reads or modifies the user's worlds.

Run: .venv/Scripts/python scripts/verify_browser.py
Optional: O2YGEN_SCREENSHOT_DIR=<directory> saves key browser screenshots.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOT_DIR = os.environ.get("O2YGEN_SCREENSHOT_DIR")
if SHOT_DIR:
    Path(SHOT_DIR).mkdir(parents=True, exist_ok=True)


def run():
    with tempfile.TemporaryDirectory(prefix="o2xygen-browser-") as temp:
        os.environ["O2YGEN_WORLDS_DIR"] = temp
        sys.path.insert(0, str(ROOT / "server"))
        import app

        server = app.Server(("127.0.0.1", 0), app.Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        result = {"base": base, "checks": {}, "pageerrors": [],
                  "console_errors": [], "http_errors": [], "request_failures": []}
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(
                    channel="chrome", headless=True,
                    args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
                )
                try:
                    page = browser.new_page(viewport={"width": 1440, "height": 900})
                    page.set_default_timeout(30000)
                    page.on("pageerror", lambda e: result["pageerrors"].append(str(e)))
                    page.on("console", lambda m: result["console_errors"].append(m.text)
                            if m.type == "error" else None)
                    page.on("response", lambda r: result["http_errors"].append(
                        {"url": r.url, "status": r.status}) if r.status >= 400 else None)
                    page.on("requestfailed", lambda r: result["request_failures"].append(
                        {"url": r.url, "failure": r.failure}))

                    def shot(name):
                        if SHOT_DIR:
                            page.screenshot(path=str(Path(SHOT_DIR) / f"{name}.png"), full_page=True)

                    def ready():
                        page.wait_for_selector("body.resources-ready", timeout=120000)
                        page.wait_for_timeout(300)

                    def select(name):
                        if page.locator("#body-name").text_content() != name:
                            page.locator("#catalog .bname").get_by_text(name, exact=True).click()
                            page.wait_for_function(
                                "name => document.querySelector('#body-name').textContent === name",
                                arg=name,
                            )
                        page.wait_for_timeout(150)

                    def world_file(name="白玫瑰"):
                        return Path(temp) / name / f"{name}.oxygen"

                    def api(path):
                        return page.evaluate(
                            "path => fetch(path).then(async r => ({status:r.status, data:await r.json()}))",
                            path,
                        )

                    started = time.perf_counter()
                    page.goto(base, wait_until="domcontentloaded")
                    ready()
                    result["checks"]["boot"] = {
                        "seconds": time.perf_counter() - started,
                        "world": page.locator("#world-select").input_value(),
                        "bodies": page.locator("#catalog li").count(),
                    }
                    assert result["checks"]["boot"]["world"] == "白玫瑰"
                    assert result["checks"]["boot"]["bodies"] == 6
                    shot("boot")

                    # Once initial selection/forced reads settle, idle clock ticks
                    # must not issue any more body requests.
                    page.wait_for_timeout(1000)
                    before = page.evaluate(
                        "performance.getEntriesByType('resource').filter("
                        "r => r.name.includes('/api/body/')).length"
                    )
                    page.wait_for_timeout(2400)
                    after = page.evaluate(
                        "performance.getEntriesByType('resource').filter("
                        "r => r.name.includes('/api/body/')).length"
                    )
                    result["checks"]["idle_body_requests"] = {"before": before, "after": after,
                                                               "delta": after - before}
                    assert after == before, result["checks"]["idle_body_requests"]

                    select("Múspellsheimr")
                    page.locator("#catalog .bname").get_by_text("Múspellsheimr", exact=True).click()
                    page.wait_for_function("document.querySelector('#body-name').textContent === '—'")
                    assert page.locator("#btn-edit-body").is_disabled()
                    page.locator("#catalog-filter").fill("Músp")
                    assert page.locator("#catalog li").count() == 1
                    page.locator("#catalog-filter").fill("")
                    select("Múspellsheimr")
                    page.locator('[data-mode="2d"]').click()
                    assert page.evaluate("__scene.is2D") is True
                    page.locator('[data-mode="3d"]').click()
                    page.locator("#btn-labels").click()
                    assert page.evaluate("__scene.labelsVisible") is False
                    page.locator("#btn-labels").click()
                    result["checks"]["selection_and_view"] = "ok"

                    # Temperature tab performs its real server integration and
                    # renders both the uPlot canvas and the sampled table.
                    page.locator('.ptab[data-tab="temperature"]').click()
                    # The full 10-year/400-sample integration is CPU-bound;
                    # SwiftShader competes for the same audit machine CPUs.
                    page.wait_for_selector("#tp-chart canvas", timeout=300000)
                    page.wait_for_function("document.querySelectorAll('#tp-table tr').length === 14",
                                           timeout=300000)
                    page.locator('.ptab[data-tab="intro"]').click()
                    assert page.locator("#tab-intro h4").first.text_content() == "Múspellsheimr"
                    page.locator('.ptab[data-tab="params"]').click()
                    result["checks"]["tabs_and_chart"] = {"temperature_rows": 13}
                    shot("temperature")

                    # Non-star editor: explicit action, draft commit, real file readback.
                    page.locator("#btn-edit-body").click()
                    page.wait_for_selector("#nonstar-editor:not([hidden])")
                    page.wait_for_function("!document.querySelector('#ns-save').disabled")
                    page.locator("#ns-albedo").fill("0.31")
                    page.locator("#ns-period").fill("18")
                    page.locator("#ns-save").click()
                    page.wait_for_selector("#nonstar-editor", state="hidden")
                    saved = app.world_mod.load_world(world_file())
                    assert saved.bodies["Múspellsheimr"].albedo == 0.31
                    assert saved.bodies["Múspellsheimr"].rotation_period_s == 18 * 3600

                    select("Αστραία")
                    page.locator("#btn-edit-body").click()
                    page.wait_for_selector("#star-editor:not([hidden])")
                    page.wait_for_function("!document.querySelector('#star-edit-save').disabled")
                    page.locator("#sx-period").fill("25")
                    page.locator("#star-edit-save").click()
                    page.wait_for_selector("#star-editor", state="hidden")
                    saved = app.world_mod.load_world(world_file())
                    assert saved.bodies["Αστραία"].rotation_period_s == 25 * 3600
                    result["checks"]["edit_persistence"] = {"nonstar_albedo": 0.31,
                                                             "nonstar_period_h": 18,
                                                             "star_period_h": 25}

                    # Create a markup-looking body name to prove catalog and
                    # template panels render it as text, then delete the body.
                    hostile_name = "Audit <b>planet"
                    page.locator("#btn-add-body").click()
                    page.wait_for_selector("#body-builder:not([hidden])")
                    page.wait_for_function("document.querySelector('.bb-status').textContent.includes('预览已更新')")
                    page.locator('[data-field="name"]').fill(hostile_name)
                    page.locator('[data-field="mass_value"]').fill("5e-1")
                    page.locator('[data-field="radius_value"]').fill("8e-1")
                    page.locator('[data-field="a_value"]').fill("9.5")
                    page.wait_for_function(
                        "name => window.__bodyBuilder.preview?.name === name && "
                        "document.querySelector('.bb-status').textContent.includes('预览已更新')",
                        arg=hostile_name,
                    )
                    shot("add-preview")
                    with page.expect_navigation(wait_until="domcontentloaded", timeout=120000):
                        page.locator(".bb-commit").click()
                    ready()
                    saved = app.world_mod.load_world(world_file())
                    assert hostile_name in saved.bodies
                    select(hostile_name)
                    page.locator('.ptab[data-tab="intro"]').click()
                    assert page.locator("#tab-intro h4").first.text_content() == hostile_name
                    assert page.locator("#tab-intro b").count() == 0
                    page.locator('.ptab[data-tab="params"]').click()
                    page.once("dialog", lambda d: d.accept())
                    with page.expect_navigation(wait_until="domcontentloaded", timeout=120000):
                        page.locator("#btn-delete-body").click()
                    ready()
                    saved = app.world_mod.load_world(world_file())
                    assert hostile_name not in saved.bodies
                    result["checks"]["add_delete_and_safe_name"] = "ok"

                    # Save-as creates a new file but must not pretend that the
                    # server switched worlds. Then exercise actual switching.
                    page.once("dialog", lambda d: d.accept("AuditCopy"))
                    page.locator("#btn-world-save").click()
                    page.wait_for_function(
                        "[...document.querySelectorAll('#world-select option')].some(o => o.value === 'AuditCopy')"
                    )
                    assert page.locator("#world-select").input_value() == "白玫瑰"
                    assert page.locator("#ws-name").text_content() == "白玫瑰"
                    assert api("/api/worlds")["data"]["current"] == "白玫瑰"
                    assert world_file("AuditCopy").exists()
                    with page.expect_navigation(wait_until="domcontentloaded", timeout=120000):
                        page.locator("#world-select").select_option("AuditCopy")
                    ready()
                    assert page.locator("#world-select").input_value() == "AuditCopy"
                    with page.expect_navigation(wait_until="domcontentloaded", timeout=120000):
                        page.locator("#world-select").select_option("白玫瑰")
                    ready()
                    result["checks"]["save_as_and_world_switch"] = "ok"

                    # Live observation creation through the current edit/live-only UI.
                    page.locator('[data-app-mode="live"]').click()
                    page.wait_for_selector(".live-panel")
                    page.wait_for_function("!document.querySelector('#btn-add-body').disabled")
                    page.locator("#btn-add-body").click()
                    page.wait_for_selector(".live-editor-mask:not([hidden])")
                    page.locator(".live-editor-form input").nth(0).fill("AuditObs")
                    page.locator(".live-editor-form select").select_option("Múspellsheimr")
                    page.locator(".live-editor-form input").nth(1).fill("12.5")
                    page.locator(".live-editor-form input").nth(2).fill("0")
                    page.locator('button[form="live-editor-form"]').click()
                    page.wait_for_selector(".live-editor-mask", state="hidden")
                    page.wait_for_function("window.__surface?.data?.point?.name === 'AuditObs'",
                                           timeout=120000)
                    assert page.locator(".live-body-table tbody tr").count() == 5
                    assert app.world_mod.load_world(world_file()).observation_points[0]["name"] == "AuditObs"
                    page.keyboard.press("Home")
                    assert page.evaluate("({yaw:__surface.yaw,pitch:__surface.pitch})") == {"yaw": 0, "pitch": 0}
                    result["checks"]["live_observation"] = {"point": "AuditObs", "body_rows": 5}
                    shot("live")

                    # Evolution survives a mode switch, pauses without clock drift,
                    # resumes, then pause+cancel reloads the last real save.
                    page.locator("#btn-evolve").click()
                    page.locator("#evolve-years").fill("0.1")
                    page.locator("#evolve-speed").fill("5")
                    page.locator("#evolve-save").uncheck()
                    page.locator("#evolve-start").click()
                    page.wait_for_function("document.querySelector('#btn-play').textContent === '❚❚'")
                    page.wait_for_timeout(600)
                    page.locator('[data-app-mode="edit"]').click()
                    page.wait_for_selector("body.mode-edit")
                    assert api("/api/evolve/status")["data"]["state"] == "running"
                    page.locator("#btn-play").click()
                    page.wait_for_function("document.querySelector('#btn-evolve').textContent.includes('取消推演')")
                    paused1 = api("/api/evolve/status")["data"]
                    page.wait_for_timeout(700)
                    paused2 = api("/api/evolve/status")["data"]
                    assert paused1["state"] == paused2["state"] == "paused"
                    assert paused1["done_days"] == paused2["done_days"]
                    page.locator("#btn-play").click()
                    page.wait_for_timeout(400)
                    assert api("/api/evolve/status")["data"]["state"] == "running"
                    page.locator('[data-app-mode="live"]').click()
                    page.wait_for_selector("body.mode-live")
                    page.locator("#btn-play").click()
                    page.wait_for_function("document.querySelector('#btn-evolve').textContent.includes('取消推演')")
                    page.once("dialog", lambda d: d.accept())
                    with page.expect_navigation(wait_until="domcontentloaded", timeout=120000):
                        page.locator("#btn-evolve").click()
                    ready()
                    assert api("/api/evolve/status")["data"]["state"] == "cancelled"
                    assert page.locator("#btn-play").is_disabled()
                    result["checks"]["evolution_pause_resume_cancel"] = {
                        "paused_days": paused1["done_days"], "mode_switches": 2,
                    }

                    # Delay only the fetch call, not the real server response, to
                    # prove interval ticks cannot overlap /api/state requests.
                    page.evaluate("""() => {
                      window.__originalFetch = window.fetch;
                      window.__stateProbe = {calls:0,active:0,maxActive:0};
                      const original = window.__originalFetch;
                      window.fetch = async (...args) => {
                        if (String(args[0]).split('?')[0] === '/api/state') {
                          const probe=window.__stateProbe;probe.calls++;probe.active++;
                          probe.maxActive=Math.max(probe.maxActive,probe.active);
                          await new Promise(resolve=>setTimeout(resolve,1200));
                          try { return await original.apply(window,args); }
                          finally { probe.active--; }
                        }
                        return original.apply(window,args);
                      };
                    }""")
                    page.wait_for_timeout(3800)
                    probe = page.evaluate("window.__stateProbe")
                    page.evaluate("window.fetch = window.__originalFetch; delete window.__originalFetch")
                    result["checks"]["state_single_flight"] = probe
                    assert probe["calls"] >= 2 and probe["maxActive"] == 1, probe

                    for name in ("Αστραία", "Πυρσός", "Múspellsheimr"):
                        select(name)
                    page.set_viewport_size({"width": 1280, "height": 720})
                    page.wait_for_timeout(500)
                    dims = page.evaluate("({client:document.querySelector('#gl').clientWidth,"
                                         "buffer:document.querySelector('#gl').width})")
                    assert dims["client"] == dims["buffer"] and dims["client"] > 0, dims
                    result["checks"]["resize_and_repeated_selection"] = dims
                    shot("final")

                    assert not result["pageerrors"], result["pageerrors"]
                    assert not result["console_errors"], result["console_errors"]
                    assert not result["http_errors"], result["http_errors"]
                    # EventSource/document aborts during intentional reloads are
                    # reported separately, not mistaken for application failures.
                    result["ok"] = True
                finally:
                    browser.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
        return result


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
