"""Render the README figures directly from the offline companion's data layers.

Optional dependencies: playwright with Chromium, and ffmpeg on PATH.
Run from the repository root with python tools/render_readme.py.
"""
import argparse
import base64
from pathlib import Path
import subprocess
import tempfile

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs" / "assets"


def draw(page, name, phase=0):
    raw = page.evaluate(
        "async ([name, phase]) => (await window[name](phase)).toDataURL().split(',')[1]",
        [name, phase],
    )
    return base64.b64decode(raw)


def animation(page, name, frames, output):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for i in range(frames):
            (folder / f"{i:03d}.png").write_bytes(draw(page, name, i / frames))
        subprocess.run([
            "ffmpeg", "-loglevel", "error", "-y", "-framerate", "14",
            "-i", str(folder / "%03d.png"), "-filter_complex",
            "split[a][b];[a]palettegen=max_colors=240[p];"
            "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
            "-loop", "0", str(output),
        ], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--still", action="store_true", help="Only generate static graphics")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(reduced_motion="reduce")
        page.goto((ROOT / "docs/explorer/index.html").as_uri())
        page.wait_for_function("window.loaded")
        page.add_script_tag(path=str(ROOT / "tools/illustrations.js"))
        for name in ("cover", "swipe", "relief", "disagreement"):
            (DEST / (name + ".png")).write_bytes(draw(page, name))
            if name == "swipe" and not args.still:
                animation(page, name, 56, DEST / (name + ".gif"))
            print("Rendered", name, flush=True)
        for key in ("target16", "matched25", "gain", "loss"):
            (DEST / (key + ".png")).write_bytes(draw(page, "portfolio", key))
            print("Rendered", key, flush=True)
        browser.close()


if __name__ == "__main__":
    main()
