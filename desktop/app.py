"""Windows desktop shell: native window around the local Upscale server.

Frozen (PyInstaller) builds use %LOCALAPPDATA%\\Upscale for models and open
the bundled UI with no separate Python install required.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

HOST = "127.0.0.1"
PORT = int(os.environ.get("UPSCALE_PORT", "8787"))


def _prefer_desktop_locale() -> str:
    """Cookie / env / system language → enabled UI locale (default en)."""
    enabled = {"en", "pl", "zh", "ar"}
    env = (os.environ.get("UPSCALE_LANG") or "").strip().lower().replace("_", "-")
    if env.split("-", 1)[0] in enabled:
        return env if env in enabled else env.split("-", 1)[0]
    # Windows: prefer user UI language when available
    try:
        import locale as _locale

        for key in ("LANG", "LC_ALL", "LC_MESSAGES"):
            raw = (os.environ.get(key) or "").strip().lower().replace("_", "-")
            if raw:
                primary = raw.split(".", 1)[0].split("-", 1)[0]
                if primary in enabled:
                    return primary
        loc = (_locale.getdefaultlocale()[0] or "en").lower().replace("_", "-")
        primary = loc.split("-", 1)[0]
        if primary in enabled:
            return primary
    except Exception:  # noqa: BLE001
        pass
    return "en"


def _ui_url() -> str:
    return f"http://{HOST}:{PORT}/{_prefer_desktop_locale()}/"


def _app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def _models_dir() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    if local:
        p = Path(local) / "Upscale" / "models"
    else:
        p = _app_dir() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _prepare_env() -> None:
    root = _app_dir()
    # Prefer bundled package data next to the exe
    os.environ.setdefault("UPSCALE_ROOT", str(root))
    os.environ["UPSCALE_MODELS_DIR"] = str(_models_dir())
    # Frozen desktop ships without Torch — always use ONNX Runtime
    if getattr(sys, "frozen", False):
        os.environ["UPSCALE_BACKEND"] = "onnx"
    else:
        os.environ.setdefault("UPSCALE_BACKEND", os.environ.get("UPSCALE_BACKEND", "auto"))
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        # PyInstaller unpack dir
        meipass = Path(sys._MEIPASS)  # type: ignore[attr-defined]
        os.environ.setdefault("UPSCALE_UI_DIR", str(meipass / "ui"))
        os.environ.setdefault("UPSCALE_DOCS_DIR", str(meipass / "docs"))
        os.environ.setdefault("UPSCALE_LOCALES_DIR", str(meipass / "locales"))


def _pick_port(preferred: int) -> int:
    """``preferred`` when free, else any free port: another program may own it."""
    import socket

    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((HOST, port))
            except OSError:
                continue
            return int(s.getsockname()[1])
    return preferred


def _start_server() -> None:
    from tileupscale.server import run_server

    run_server(host=HOST, port=PORT)


def _menu_texts() -> dict[str, str]:
    """Native-menu texts in the OS language, from the UI catalogues (English fills gaps)."""
    import json
    import locale

    code = ""
    try:
        if sys.platform == "win32":
            import ctypes

            code = locale.windows_locale.get(ctypes.windll.kernel32.GetUserDefaultUILanguage(), "")
        else:
            code = os.environ.get("LC_ALL") or os.environ.get("LANG") or ""
    except (AttributeError, OSError):
        pass
    root = Path(os.environ.get("UPSCALE_LOCALES_DIR") or Path(__file__).resolve().parent.parent / "locales")
    texts: dict[str, str] = {}
    for name in ("en", code[:2].lower()):
        try:
            texts.update(json.loads((root / f"{name}.json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    return texts


def main() -> None:
    global PORT
    _prepare_env()
    PORT = _pick_port(PORT)
    try:
        import webview
    except ImportError as exc:
        raise SystemExit(
            "Desktop extras required: pip install 'tileupscale[desktop,server]'\n"
            f"({exc})"
        ) from exc

    thread = threading.Thread(target=_start_server, name="upscale-uvicorn", daemon=True)
    thread.start()

    url = _ui_url()
    deadline = time.time() + 60.0
    while time.time() < deadline:
        try:
            import urllib.request

            with urllib.request.urlopen(url, timeout=1) as resp:
                if resp.status == 200:
                    break
        except OSError:
            time.sleep(0.25)
    else:
        raise SystemExit(f"Server did not start on {url}")

    win_ref: dict[str, object] = {"w": None}

    def _js(script: str) -> None:
        w = win_ref["w"]
        if w is None:
            return
        try:
            w.evaluate_js(script)  # type: ignore[attr-defined]
        except Exception:
            pass

    def _menu_about() -> None:
        _js("window.UpscaleUI&&window.UpscaleUI.showAbout&&window.UpscaleUI.showAbout()")

    def _menu_license() -> None:
        _js("window.UpscaleUI&&window.UpscaleUI.showLicense&&window.UpscaleUI.showLicense()")

    def _menu_updates() -> None:
        _js("window.UpscaleUI&&window.UpscaleUI.checkUpdates&&window.UpscaleUI.checkUpdates()")

    def _menu_models() -> None:
        _js(
            "(function(){var p=location.pathname||'/';var i=p.lastIndexOf('/');"
            "location.href=(i>=0?p.slice(0,i+1):'/')+'library.html';})()"
        )

    def _menu_open_models() -> None:
        import subprocess

        path = _models_dir()
        try:
            if sys.platform == "win32":
                os.startfile(path)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except OSError:
            pass

    menu = None
    try:
        from webview.menu import Menu, MenuAction

        texts = _menu_texts()

        def _t(key: str, fallback: str) -> str:
            return texts.get(key, fallback)

        menu = [
            Menu(
                _t("desktop.menu.help", "Help"),
                [
                    MenuAction(_t("settings.check_updates", "Check for updates…"), _menu_updates),
                    MenuAction(_t("desktop.menu.license", "License"), _menu_license),
                    MenuAction(_t("desktop.menu.about", "About Upscale"), _menu_about),
                ],
            ),
            Menu(
                _t("nav.models", "Models"),
                [
                    MenuAction(_t("desktop.menu.model_library", "Model library…"), _menu_models),
                    MenuAction(_t("desktop.menu.open_models", "Open models folder"), _menu_open_models),
                ],
            ),
        ]
    except Exception:
        menu = None

    # Off by default in pywebview: every Download button would do nothing.
    webview.settings["ALLOW_DOWNLOADS"] = True
    window = webview.create_window(
        "Upscale",
        url,
        width=1400,
        height=900,
        min_size=(1000, 700),
        menu=menu,
    )
    win_ref["w"] = window

    def _on_loaded() -> None:
        # Expose a tiny desktop notify hook for job completion toasts.
        _js(
            "window.UpscaleDesktop=window.UpscaleDesktop||{};"
            "window.UpscaleDesktop.notifyDone=function(name){"
            "try{if(window.external&&window.external.invoke)"
            "window.external.invoke('done:'+name);}catch(e){}"
            "document.title='Upscale — done: '+(name||'');"
            "setTimeout(function(){document.title='Upscale';},4000);"
            "};"
        )

    def _on_closed() -> None:
        # Process exit ends the daemon uvicorn thread
        pass

    try:
        window.events.loaded += _on_loaded  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        window.events.closed += _on_closed  # type: ignore[attr-defined]
    except Exception:
        pass

    webview.start()


if __name__ == "__main__":
    main()
