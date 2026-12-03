#!/usr/bin/env python3
"""Load every Pyodide page in headless Chromium and report whether it works.

A page passes when its #app panel becomes visible and its #plot chart
renders within the timeout, with no uncaught page error and no console
error on the way. Exits 0 when every page passes, 1 otherwise.

Needs Playwright with Chromium: pip install playwright && playwright install chromium
Run: python3 scripts/smoke_test_pyodide.py [page ...]
"""

import functools
import http.server
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

SITE_ROOT = Path(__file__).resolve().parent.parent

PYODIDE_PAGES = [
    "curve-bootstrapping.html",
    "portfolio-pricer.html",
    "numerical-methods-demo/black-scholes.html",
    "numerical-methods-demo/interpolation.html",
]

LOAD_TIMEOUT_MS = 240_000


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    """Serve SITE_ROOT without logging each request."""

    def log_message(self, format, *args):
        pass


def startSiteServer() -> http.server.ThreadingHTTPServer:
    """Return a running server for SITE_ROOT on a free localhost port."""
    handler = functools.partial(QuietHandler, directory=str(SITE_ROOT))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def checkPage(browser, base_url: str, page_path: str) -> list[str]:
    """Return the problems found loading page_path; empty when it passes."""
    page = browser.new_page()
    problems = []
    page.on("pageerror", lambda error: problems.append(f"page error: {error}"))
    page.on(
        "console",
        lambda message: problems.append(f"console error: {message.text}")
        if message.type == "error"
        else None,
    )
    try:
        page.goto(base_url + page_path)
        page.wait_for_selector("#app", state="visible", timeout=LOAD_TIMEOUT_MS)
        page.wait_for_selector("#plot .main-svg", timeout=LOAD_TIMEOUT_MS)
    except PlaywrightTimeoutError:
        loading_text = page.locator("#loading").inner_text().strip()
        problems.append(f"did not load; loading panel reads: {loading_text[:500]}")
    finally:
        page.close()
    return problems


def main(page_paths: list[str]) -> int:
    """Check each page and return the process exit code."""
    server = startSiteServer()
    base_url = f"http://127.0.0.1:{server.server_address[1]}/"
    failed = False
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        for page_path in page_paths:
            started = time.monotonic()
            problems = checkPage(browser, base_url, page_path)
            elapsed = time.monotonic() - started
            status = "FAIL" if problems else "ok"
            print(f"{status:4}  {page_path}  ({elapsed:.0f}s)", flush=True)
            for problem in problems:
                print(f"      {problem}", flush=True)
            failed = failed or bool(problems)
        browser.close()
    server.shutdown()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or PYODIDE_PAGES))
