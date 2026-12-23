"""The web page's scripts load in page order and agree with the server (needs Node)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tileupscale.estimates import parse_print_size, target_size_for_print
from tileupscale.schema import JobSettings

UI = Path(__file__).resolve().parents[1] / "ui"
PAGES = ("index", "simple", "library", "cli")
NODE = shutil.which("node")

HARNESS = """
const fs = require("fs"), vm = require("vm");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const store = {};
const w = {
  console, setTimeout: () => 0, clearTimeout() {}, URL, URLSearchParams, Blob, FormData,
  localStorage: { getItem: (k) => store[k] ?? null, setItem: (k, v) => (store[k] = v), removeItem: (k) => delete store[k] },
  document: { readyState: "loading", addEventListener() {}, querySelectorAll: () => [], getElementById: () => null },
  fetch: () => Promise.reject(new Error("no network")),
  i18n: { t: (k, v) => k + (v ? JSON.stringify(v) : ""), locale: "en" },
};
w.window = w;
vm.createContext(w);
for (const f of input.files) vm.runInContext(fs.readFileSync(f, "utf8"), w, { filename: f });
w.input = input;
console.log(JSON.stringify(vm.runInContext("(() => {" + input.code + "})()", w)));
"""


def scripts(page: str) -> list[Path]:
    html = (UI / f"{page}.html").read_text(encoding="utf-8")
    found = re.findall(r'<script src="/ui/((?:bridge/|backend-)[^"?]+)', html)
    return [UI / name for name in found]


def run_js(code: str, **data):
    if NODE is None:
        pytest.skip("node not installed")
    payload = {"files": [str(p) for p in scripts("index")], "code": code, **data}
    done = subprocess.run(
        [NODE, "-e", HARNESS], input=json.dumps(payload), capture_output=True, text=True,
        encoding="utf-8", timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_every_page_loads_every_part_in_the_same_order():
    want = scripts("index")
    assert want[0].name == "core.js" and want[-1].name == "backend-bridge.js"
    assert {p.name for p in want[:-1]} == {p.name for p in (UI / "bridge").glob("*.js")}
    for page in PAGES:
        assert scripts(page) == want
        assert all(p.is_file() for p in scripts(page))


def test_page_calls_only_methods_that_exist():
    called = set()
    for page in PAGES:
        html = (UI / f"{page}.html").read_text(encoding="utf-8")
        called |= set(re.findall(r"UpscaleBackend\.(\w+)\(", html))
    have = set(run_js("return Object.keys(window.UpscaleBackend)"))
    assert called and called <= have
    # Calls between methods, and helpers shared between the files.
    source = "".join(p.read_text(encoding="utf-8") for p in scripts("index"))
    assert set(re.findall(r"\bthis\.(\w+)\(", source)) <= have
    helpers = set(run_js("return Object.keys(window.__UpscaleBridge)"))
    assert set(re.findall(r"\bB\.(\w+)", source)) <= helpers


def test_settings_from_the_page_are_valid_and_complete():
    state = {"mode": "print", "pw": 60, "ph": "90", "punit": "cm", "dpi": 150, "w": 300, "h": 200,
             "model": "4x-spanx4-ch48", "tilesOut": "dzi", "q": 80, "tile": "auto"}
    code = "return window.__UpscaleBridge.settingsFromAdvanced({state: input.state, curScale: () => 3})"
    sent = run_js(code, state=state)
    js = JobSettings.model_validate(sent)
    assert (js.print_size, js.print_dpi, js.scale, js.export_tiles) == ("60x90cm", 150, None, "dzi")
    # A test crop is enlarged like the whole image and exports no tiles.
    js = JobSettings.model_validate(run_js(code, state={**state, "test": True, "cropSize": 128}))
    assert (js.print_size, js.scale, js.export_tiles) == (None, 3, None)
    assert set(sent) <= set(JobSettings.model_fields)


@pytest.mark.parametrize("unit", ["cm", "in"])
@pytest.mark.parametrize("size", [(300, 200), (200, 300), (500, 500), (1000, 90)])
def test_page_and_server_agree_on_print_size(unit, size):
    html = (UI / "index.html").read_text(encoding="utf-8")
    method = next(line for line in html.splitlines() if line.startswith("  printScale(w,h){"))
    w, h = size
    state = {"pw": 21, "ph": 29.7, "punit": unit, "dpi": 300}
    scale = run_js(
        f"class P {{ {method} }}; const p = new P(); p.state = input.state;"
        "return p.printScale(input.w, input.h)",
        state=state, w=w, h=h,
    )
    want = target_size_for_print(w, h, *parse_print_size(f"21x29.7{unit}", 300))
    assert abs(scale * max(w, h) - want) <= 1


def test_job_line_text():
    line = run_js(
        "return window.__UpscaleBridge.jobLine({state: 'running', active: true, pct: 0.405, seconds_left: 130})"
    )
    assert line == 'jobs.state.running · 40% · jobs.left{"time":"2 min"}'
