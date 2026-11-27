"""Capture a real screenshot of the running Gradio app with a sample question.

Requires Chrome/Edge and the `websocket-client` package. Start the app first
with `python app.py`, then run: python scripts/capture_screenshot.py
"""

from __future__ import annotations

import base64
import json
import subprocess
import time
import urllib.request
from pathlib import Path

import websocket

ROOT = Path(__file__).resolve().parent.parent
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
if not CHROME.exists():
    CHROME = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
PROFILE = Path(r"C:\Users\Uzair\AppData\Local\Temp\opencode\chrome-cdp")
URL = "http://127.0.0.1:7860"
DEBUG_PORT = 9333
QUESTION = "How many days of annual leave does an employee get?"


def js_eval(socket, expression: str):
    message_id = int(time.time() * 1000) % 1_000_000
    socket.send(
        json.dumps(
            {
                "id": message_id,
                "method": "Runtime.evaluate",
                "params": {"expression": expression, "returnByValue": True, "awaitPromise": True},
            }
        )
    )
    while True:
        reply = json.loads(socket.recv())
        if reply.get("id") == message_id:
            return reply.get("result", {}).get("result", {}).get("value")


def wait_until(socket, expression: str, description: str, timeout: int = 90) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if js_eval(socket, expression):
            print("ready:", description)
            return
        time.sleep(1)
    raise RuntimeError(f"Timed out waiting for {description}")


def main() -> None:
    process = subprocess.Popen(
        [
            str(CHROME),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--hide-scrollbars",
            f"--user-data-dir={PROFILE}",
            f"--remote-debugging-port={DEBUG_PORT}",
            "--window-size=1600,1200",
            URL,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    socket = None
    try:
        target = None
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{DEBUG_PORT}/json", timeout=3
                ) as response:
                    pages = json.loads(response.read().decode("utf-8"))
                target = next(
                    (page for page in pages if page.get("type") == "page" and URL.split("//")[1] in page.get("url", "")),
                    None,
                )
                if target:
                    break
            except Exception:
                pass
            time.sleep(1)
        if not target:
            raise RuntimeError("Could not connect to the headless browser.")

        socket = websocket.create_connection(
            target["webSocketDebuggerUrl"], timeout=120, suppress_origin=True
        )
        wait_until(
            socket,
            "document.body.innerText.includes('Total chunks')",
            "knowledge-base table",
        )
        wait_until(
            socket,
            "!!(document.querySelector('textarea') || document.querySelector('input[type=text]'))",
            "question textbox",
        )

        # Fill the question box with a native setter so the framework sees it.
        fill = """
        (() => {
          const el = document.querySelector('textarea') || document.querySelector('input[type=text]');
          const setter = Object.getOwnPropertyDescriptor(el.constructor.prototype, 'value').set;
          setter.call(el, %s);
          el.dispatchEvent(new Event('input', { bubbles: true }));
          el.dispatchEvent(new Event('change', { bubbles: true }));
          return el.value;
        })()
        """ % json.dumps(QUESTION)
        print("typed:", js_eval(socket, fill))

        clicked = js_eval(
            socket,
            """
            (() => {
              const button = Array.from(document.querySelectorAll('button'))
                .find(b => b.textContent.trim() === 'Send');
              if (button) { button.click(); return true; }
              return false;
            })()
            """,
        )
        print("send clicked:", clicked)

        wait_until(
            socket,
            "document.body.innerText.includes('Based on the documents') || document.body.innerText.includes('don\\'t know')",
            "assistant answer",
        )
        time.sleep(2)

        message_id = 4242
        socket.send(
            json.dumps(
                {
                    "id": message_id,
                    "method": "Page.captureScreenshot",
                    "params": {"format": "png", "captureBeyondViewport": False},
                }
            )
        )
        while True:
            reply = json.loads(socket.recv())
            if reply.get("id") == message_id:
                data = reply["result"]["data"]
                break
        output = ROOT / "screenshot.png"
        output.write_bytes(base64.b64decode(data))
        print("saved", output, output.stat().st_size, "bytes")
    finally:
        if socket:
            socket.close()
        process.terminate()


if __name__ == "__main__":
    main()
