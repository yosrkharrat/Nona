# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright==1.64.1", "pillow==13.0.0"]
# ///
"""Record the README's GIF (FR-18, S8 spec §5.9) from the split-screen page.

Start Nona first, with the model, and nothing else heavy running (one headless Chromium):

    uv run nona serve                       # http://127.0.0.1:8787, NER on
    uv run docs/media/record_demo.py        # writes docs/media/demo.gif
    # then stop nona serve

The browser types a synthetic message in two bursts, pausing so the page masks each part, and screenshots the
page as it goes; Pillow assembles the frames into an optimized GIF. Frames stay in memory, nothing else is
written. Playwright's Chromium is fetched once if missing (`uv run --with playwright==1.64.1 playwright install
chromium`).
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright

URL = "http://127.0.0.1:8787/demo"
OUT = Path(__file__).resolve().parent / "demo.gif"
VIEWPORT = {"width": 1000, "height": 470}
# Arabizi with a name and a phone, then French with an email: synthetic values only.
BURSTS = (
    "3andi rendez-vous m3a Sami Trabelsi ghodwa, a3tih 22 123 456",
    " w ab3athli mail 3la sami.t@example.com",
)
TYPE_MS = 55  # per character, while typing
FRAME_EVERY = 2  # characters between frames while typing
HOLD_MS = 1600  # after each burst: the page masks it (300 ms debounce + detection)
END_HOLD_MS = 2600


def _shot(page: Page) -> Image.Image:
    return Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")


def record(url: str) -> tuple[list[Image.Image], list[int]]:
    frames: list[Image.Image] = []
    durations: list[int] = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            page = browser.new_page(viewport=VIEWPORT, color_scheme="light")
            page.goto(url)
            page.wait_for_selector("#input")
            page.click("#input")
            frames.append(_shot(page))
            durations.append(700)
            for burst in BURSTS:
                for i, char in enumerate(burst, 1):
                    page.keyboard.type(char, delay=TYPE_MS)
                    if i % FRAME_EVERY == 0:
                        frames.append(_shot(page))
                        durations.append(TYPE_MS * FRAME_EVERY)
                # Let the page mask what was typed, filming the change.
                waited = 0
                while waited < HOLD_MS:
                    page.wait_for_timeout(200)
                    waited += 200
                    frames.append(_shot(page))
                    durations.append(200)
            durations[-1] += END_HOLD_MS
        finally:
            browser.close()
    return frames, durations


def save_gif(frames: list[Image.Image], durations: list[int], out: Path) -> None:
    palette = frames[-1].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    quantized = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    quantized[0].save(
        out, save_all=True, append_images=quantized[1:], duration=durations, loop=0, optimize=True, disposal=1
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    frames, durations = record(args.url)
    save_gif(frames, durations, args.out)
    print(f"{args.out}: {len(frames)} frames, {sum(durations) / 1000:.1f} s, {args.out.stat().st_size // 1000} kB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
