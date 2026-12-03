"""Browser test of the Streamlit app: load an example, check it, read the result.

Needs Neo4j with the graph loaded and `playwright install chromium`.
The app is started on a spare port for the duration of the test session.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

pytestmark = [pytest.mark.ui, pytest.mark.usefixtures("graph")]
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def app_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(port),
         "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"{url}/_stcore/health", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        else:
            pytest.fail("Streamlit did not start")
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=10)


@pytest.fixture(scope="module")
def page(app_url):
    with playwright_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as exc:
            pytest.skip(f"Chromium is not installed for Playwright: {exc}")
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.goto(app_url)
        page.get_by_role("button", name="Check prescription").wait_for(timeout=60_000)
        yield page
        browser.close()


def run_example(page, name: str) -> str:
    """Pick an example case, press the check button and return the verdict card's text."""
    page.get_by_role("combobox", name="Or load an example case").click()
    page.get_by_role("option", name=name).click()
    page.wait_for_timeout(800)
    page.get_by_role("button", name="Check prescription").click()
    page.get_by_text("The inputs changed").wait_for(state="detached", timeout=30_000)
    verdict = page.get_by_test_id("verdict")
    verdict.wait_for(timeout=30_000)
    page.wait_for_timeout(800)
    return verdict.inner_text()


def test_start_page_asks_for_input(page):
    assert page.get_by_text("PharmaGuard").first.is_visible()
    assert page.get_by_text("load one of the example cases").is_visible()
    assert page.get_by_test_id("verdict").count() == 0


def test_critical_case_explains_itself(page):
    verdict = run_example(page, "Warfarin patient with an ulcer, prescribed ibuprofen")

    assert "CRITICAL CONTRAINDICATION" in verdict.upper()
    assert "Do not dispense" in verdict
    assert page.get_by_text("Interaction with Warfarin").is_visible()
    assert page.get_by_text("Contraindicated in Stomach Ulcer").is_visible()
    # The graph is drawn inside an iframe by vis-network.
    assert page.frame_locator("iframe").locator("canvas").first.is_visible()
    assert page.locator("tr.on", has_text="IR-03").count() == 1
    assert page.locator("tr.off", has_text="DR-05").count() == 1
    assert page.get_by_test_id("stException").count() == 0


def test_changed_inputs_are_flagged_as_stale(page):
    page.get_by_role("combobox", name="Or load an example case").click()
    page.get_by_role("option", name="Acetaminophen for a patient with acne").click()

    page.get_by_text("The inputs changed since this result was produced").wait_for(timeout=10_000)


def test_safe_case(page):
    verdict = run_example(page, "Acetaminophen for a patient with acne")

    assert "No issues found" in verdict
    assert page.locator("tr.on", has_text="DR-05").count() == 1


def test_warning_case(page):
    verdict = run_example(page, "Atorvastatin added to acetaminophen")

    assert "Dispense with monitoring" in verdict
    assert page.get_by_text("Overlapping adverse effects with Acetaminophen").is_visible()
