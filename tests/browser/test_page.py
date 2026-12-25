"""The demo page in a real browser: what a visitor does, and what must never happen.

glassbox demo --out dist/demo
GLASSBOX_SITE=dist/demo pytest tests/browser
"""

import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest
from playwright.sync_api import expect, sync_playwright

SITE = os.environ["GLASSBOX_SITE"]
BROWSER = os.environ.get("GLASSBOX_BROWSER")  # a Chromium of your own, if Playwright has none
SIZES = {"desktop": (1280, 800), "phone": (390, 844)}


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


@pytest.fixture(scope="module")
def address():
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=SITE))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        options = {"executable_path": BROWSER, "args": ["--no-sandbox"]} if BROWSER else {}
        browser = playwright.chromium.launch(**options)
        yield browser
        browser.close()


@pytest.fixture(params=[("desktop", "light"), ("phone", "dark")], ids=lambda p: "-".join(p))
def page(request, browser, address):
    size, scheme = request.param
    width, height = SIZES[size]
    context = browser.new_context(
        viewport={"width": width, "height": height},
        color_scheme=scheme,
        reduced_motion="reduce",  # recorded answers appear at once
    )
    page = context.new_page()
    problems = []
    page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(address)
    yield page
    wide = page.evaluate("document.documentElement.scrollWidth - innerWidth")
    context.close()
    assert problems == []
    assert wide <= 0, "the page scrolls sideways"


def test_a_starter_shows_the_answer_and_every_step(page):
    page.locator("#starters button").first.click()
    reply = page.locator(".reply").first
    expect(reply).to_contain_text("Bram Okafor")
    expect(reply).to_contain_text("Passed the checks")
    inside = page.locator("#inside")
    for step in ("keyword search", "vector search", "rerank", "follow links", "generate"):
        expect(inside.locator(".row").filter(has_text=step)).to_be_visible()
    inside.locator(".row").filter(has_text="generate").click()
    expect(inside.locator(".detail pre:visible")).to_contain_text("Question: Who leads the fire")
    reply.locator(".cite").first.click()
    expect(page.locator(".source.lit")).to_be_focused()


def test_the_words_say_how_sure_the_model_was(page):
    page.locator("#starters button").first.click()
    page.locator(".words button").last.click()
    expect(page.locator("#inside .tip")).to_contain_text("%")


def test_a_question_nobody_recorded_offers_the_closest_ones(page):
    page.fill("#question", "Who runs the fire team these days?")
    page.keyboard.press("Enter")
    reply = page.locator(".reply").first
    expect(reply).to_contain_text("plays back recorded answers")
    reply.get_by_role("button", name="Who leads the fire team, by name?").click()
    expect(page.locator(".reply").nth(1)).to_contain_text("Bram Okafor")


def test_the_tests_can_be_filtered_and_opened(page):
    page.click("nav a[href='#tests']")
    rows = page.locator("#test-list tbody tr")
    expect(page.locator("#tests-count")).to_contain_text("110 questions")
    page.select_option("#tests-grade", "wrong")
    assert 0 < rows.count() < 110
    question = rows.first.locator("button").inner_text()
    rows.first.locator("button").click()
    expect(page.locator(".mine")).to_have_text(question)
    page.click("nav a[href='#runs']")
    expect(page.locator("#run-list tbody tr")).to_have_count(1)


def test_the_small_model_runs_in_the_browser(page):
    page.click("nav a[href='#lab']")
    expect(page.locator("#token-count")).to_have_text("11 for 27 characters")
    expect(page.locator("#next tbody tr").first).to_contain_text("67.9%")
    page.locator("#attention").focus()
    page.keyboard.press("ArrowRight")
    expect(page.locator("#attention-tip")).to_contain_text("draws")
    page.click("#write")
    expect(page.locator("#written")).to_contain_text("ROMEO:")


def test_it_works_from_the_keyboard(page):
    page.locator("#starters button").first.focus()
    page.keyboard.press("Enter")
    page.get_by_role("button", name="Look inside").press("Enter")
    expect(page.locator("#inside-title")).to_be_focused()
    page.keyboard.press("Tab")
    page.keyboard.press("Enter")
    expect(page.locator("#inside .detail pre").first).to_be_visible()
