"""Real Chromium/WebGL2 live-mode acceptance on an isolated built-in world.

Starts an in-process server on a random port with a temporary worlds directory;
never reads or writes the user's saves. Screenshots default to ``shots/`` and
can be redirected with O2YGEN_SCREENSHOT_DIR.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading

from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
shot_dir = Path(os.environ.get("O2YGEN_SCREENSHOT_DIR", root / "shots"))
shot_dir.mkdir(parents=True, exist_ok=True)

with tempfile.TemporaryDirectory(prefix="o2xygen-live-") as temp:
    os.environ["O2YGEN_WORLDS_DIR"] = temp
    sys.path.insert(0, str(root / "server"))
    import app

    server = app.Server(("127.0.0.1", 0), app.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    errors, logs = [], []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                channel="chrome", headless=True,
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
            )
            try:
                page = browser.new_page(viewport={"width": 1600, "height": 960})
                page.set_default_timeout(30000)
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.on("console", lambda m: logs.append(f"[{m.type}] {m.text}"))
                page.goto(url, wait_until="load", timeout=30000)
                page.wait_for_selector("body.resources-ready", timeout=120000)

                def select(name):
                    page.locator("#catalog .bname").get_by_text(name, exact=True).click()
                    page.wait_for_function(
                        "name => document.querySelector('#body-name').textContent === name",
                        arg=name,
                    )

                # Configure a real new-schema atmosphere through the explicit
                # editor action; selection alone intentionally only inspects.
                select("Múspellsheimr")
                page.locator("#btn-edit-body").click()
                page.wait_for_selector("#nonstar-editor:not([hidden])")
                page.locator("#ns-has-atm").check()
                page.wait_for_function(
                    "!document.querySelector('#ns-composition').disabled && "
                    "document.querySelector('#ns-composition').value.length > 0"
                )
                page.locator("#ns-preview").click()
                page.wait_for_function(
                    "document.querySelector('#ns-tau').textContent !== '—' && "
                    "document.querySelector('#ns-status').textContent === ''"
                )
                editor = page.evaluate(
                    "({period:document.querySelector('#ns-period').value,"
                    "phase:document.querySelector('#ns-phase').value,"
                    "atm:document.querySelector('#ns-has-atm').checked})"
                )
                assert editor["atm"] is True
                page.screenshot(path=str(shot_dir / "body-editor.png"))
                page.locator("#ns-save").click()
                page.wait_for_selector("#nonstar-editor", state="hidden")

                # Editor overlays remain mutually hidden in both directions,
                # using the current explicit open/close interaction contract.
                select("Αστραία")
                page.locator("#btn-edit-body").click()
                page.wait_for_selector("#star-editor:not([hidden])")
                assert page.evaluate("document.querySelector('#nonstar-editor').hidden") is True
                page.locator("#star-edit-close").click()
                select("Múspellsheimr")
                page.locator("#btn-edit-body").click()
                page.wait_for_selector("#nonstar-editor:not([hidden])")
                editor_switch = page.evaluate(
                    "({starHidden:document.querySelector('#star-editor').hidden,"
                    "bodyHidden:document.querySelector('#nonstar-editor').hidden})"
                )
                assert editor_switch == {"starHidden": True, "bodyHidden": False}
                page.locator("#ns-close").click()

                # A fresh world has no observation points. Create one through
                # the real live UI before waiting for observation/sky data.
                page.locator('[data-app-mode="live"]').click()
                page.wait_for_selector(".live-panel")
                page.wait_for_function("!document.querySelector('#btn-add-body').disabled")
                page.locator("#btn-add-body").click()
                page.wait_for_selector(".live-editor-mask:not([hidden])")
                page.locator(".live-editor-form input").nth(0).fill("验收观察点")
                page.locator(".live-editor-form select").select_option("Múspellsheimr")
                page.locator(".live-editor-form input").nth(1).fill("12.5")
                page.locator(".live-editor-form input").nth(2).fill("0")
                page.locator('button[form="live-editor-form"]').click()
                page.wait_for_selector(".live-editor-mask", state="hidden")
                page.wait_for_function(
                    "window.__surface?.active && window.__surface?.data?.point?.name === '验收观察点'",
                    timeout=90000,
                )
                page.wait_for_timeout(1000)
                atmosphere_status = page.evaluate(
                    "fetch('/api/atmosphere?body=M%C3%BAspellsheimr').then(r => r.json())"
                )
                assert atmosphere_status.get("status") != "error", atmosphere_status
                try:
                    page.wait_for_function(
                        "window.__surface?.atmosphere?.multiple?.length > 0", timeout=300000
                    )
                except Exception:
                    diagnostic = page.evaluate(
                        "({title:__surface.title.textContent,hasInput:!!__surface.data.atmosphere,"
                        "status:__surface.data.atmosphere ? 'configured' : 'missing'})"
                    )
                    page.screenshot(path=str(shot_dir / "live-atmosphere-failure.png"))
                    raise AssertionError((diagnostic, atmosphere_status))
                page.wait_for_timeout(1000)
                page.screenshot(path=str(shot_dir / "live-zenith.png"))
                zenith = page.evaluate(
                    "({mode:document.body.className,point:__surface.data.point,"
                    "multi:__surface.atmosphere.multiple.length,"
                    "stars:__surface.stars.geometry.attributes.position.count,"
                    "camera:__surface.camera.position.toArray()})"
                )
                pixels = page.evaluate("""() => {
                  const s=__surface;s.render();const gl=s.renderer.getContext();
                  const a=new Uint8Array(gl.drawingBufferWidth*gl.drawingBufferHeight*4);
                  gl.readPixels(0,0,gl.drawingBufferWidth,gl.drawingBufferHeight,gl.RGBA,gl.UNSIGNED_BYTE,a);
                  let n=0,max=0;for(let i=0;i<a.length;i+=4){const v=a[i]+a[i+1]+a[i+2];if(v>0)n++;max=Math.max(max,v);}
                  return {nonzero:n,max};
                }""")
                assert pixels["nonzero"] > 100, pixels
                page.evaluate("__surface.pitch=-1.30")
                page.wait_for_timeout(500)
                page.screenshot(path=str(shot_dir / "live-horizon.png"))
                page.keyboard.press("Home")
                page.wait_for_timeout(200)
                home = page.evaluate("({yaw:__surface.yaw,pitch:__surface.pitch,time:__surface.data.t_days})")
                assert home == {"yaw": 0, "pitch": 0, "time": 0}, home

                page.locator('[data-app-mode="edit"]').click()
                page.wait_for_selector("body.mode-edit")
                restored = page.evaluate(
                    "({panel:!document.querySelector('#panel-body').hidden,"
                    "title:document.querySelector('#catalog-head-title').textContent,"
                    "evolveDisabled:document.querySelector('#btn-evolve').disabled,"
                    "points:__scene.observations?.length ?? null})"
                )
                assert restored["panel"] and restored["title"] == "天体目录", restored
                bad = [x for x in logs if x.startswith("[error]")]
                assert not errors and not bad, (errors, bad)
                print(json.dumps({"zenith": zenith, "pixels": pixels, "home": home,
                                  "editor": editor, "editor_switch": editor_switch,
                                  "restored": restored, "errors": errors,
                                  "console_errors": bad}, ensure_ascii=False, indent=2))
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
