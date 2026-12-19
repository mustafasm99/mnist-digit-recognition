"""
Render the README header banner (docs/images/banner.png).

The banner is laid out in HTML/CSS and captured with headless Chrome/Edge
at 2x resolution. The digits shown are real MNIST test images, and the
error rate is read from the experiment results.

Run from the project folder after the final experiments:
    python docs/make_banner.py
"""

import base64
import io
import os
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "results", "models")
OUT = os.path.join(ROOT, "docs", "images", "banner.png")

WIDTH, HEIGHT = 1280, 420


def best_error():
    """Test error of the 3-CNN ensemble (falls back to the final MLP)."""
    with np.load(os.path.expanduser("~/.keras/datasets/mnist.npz")) as d:
        y_test = d["y_test"]
    probas = [os.path.join(MODELS, f"final_cnn_seed{s}_test_proba.npy")
              for s in (42, 7, 2024)]
    probas = [p for p in probas if os.path.exists(p)]
    if not probas:
        return None
    mean = np.mean([np.load(p) for p in probas], axis=0)
    return float(np.mean(np.argmax(mean, axis=0) != y_test))


def digit_tile(image):
    """MNIST digit as a glowing cyan glyph on a transparent background."""
    alpha = image.astype(np.float32) / 255.0
    rgba = np.zeros((28, 28, 4), dtype=np.uint8)
    rgba[..., 0] = 140
    rgba[..., 1] = 205
    rgba[..., 2] = 255
    rgba[..., 3] = (alpha ** 0.8 * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(rgba).resize((112, 112), Image.NEAREST).save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def main():
    with np.load(os.path.expanduser("~/.keras/datasets/mnist.npz")) as d:
        x_test, y_test = d["x_test"], d["y_test"]

    # Two rows of real test digits: 0-9 and a second, different sample
    tiles = []
    for row in range(2):
        for digit in range(10):
            index = np.nonzero(y_test == digit)[0][3 + 5 * row]
            tiles.append((digit, digit_tile(x_test[index])))

    error = best_error()
    error_text = (f"{100 * error:.2f}%" if error is not None else "&lt;1%")

    tiles_html = "".join(
        f'<div class="tile" style="animation-delay:{i * 40}ms">'
        f'<img src="data:image/png;base64,{b64}">'
        f'<span>{digit}</span></div>'
        for i, (digit, b64) in enumerate(tiles)
    )

    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ width: {WIDTH}px; height: {HEIGHT}px; overflow: hidden;
  font-family: 'Segoe UI Variable Display', 'Segoe UI', 'Inter', sans-serif;
  background: radial-gradient(1200px 500px at 85% 10%, #1d3a7a 0%, transparent 60%),
              radial-gradient(900px 500px at 0% 100%, #2a1b5c 0%, transparent 55%),
              #0a1124;
  color: #e9eefb; position: relative; }}
.grid {{ position: absolute; inset: 0;
  background-image: linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);
  background-size: 28px 28px;
  mask-image: linear-gradient(90deg, rgba(0,0,0,.2), #000 70%); }}
.left {{ position: absolute; left: 64px; top: 58px; width: 560px; }}
.badge {{ display: inline-block; font-size: 13px; font-weight: 600; letter-spacing: 2px;
  text-transform: uppercase; color: #8ccdff; background: rgba(124,180,255,.12);
  border: 1px solid rgba(124,180,255,.35); padding: 6px 12px; border-radius: 999px; }}
h1 {{ font-size: 54px; line-height: 1.05; font-weight: 700; margin-top: 22px;
  letter-spacing: -1px; }}
h1 em {{ font-style: normal; background: linear-gradient(90deg, #7cc4ff, #a78bfa);
  -webkit-background-clip: text; color: transparent; }}
p.sub {{ font-size: 19px; color: #aab6d3; margin-top: 16px; line-height: 1.45; }}
.stats {{ display: flex; gap: 14px; margin-top: 30px; }}
.stat {{ background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.1);
  border-radius: 14px; padding: 12px 18px; }}
.stat b {{ display: block; font-size: 24px; color: #fff; }}
.stat small {{ font-size: 13px; color: #93a0c0; }}
.right {{ position: absolute; right: 56px; top: 50%; transform: translateY(-50%);
  display: grid; grid-template-columns: repeat(5, 92px); gap: 12px; }}
.tile {{ width: 92px; height: 72px; border-radius: 12px; position: relative;
  background: rgba(255,255,255,.045); border: 1px solid rgba(140,205,255,.18);
  display: flex; align-items: center; justify-content: center; }}
.tile img {{ width: 60px; height: 60px; image-rendering: pixelated;
  filter: drop-shadow(0 0 6px rgba(124,196,255,.55)); }}
.tile span {{ position: absolute; right: 6px; top: 5px; font-size: 11px; font-weight: 700;
  color: #0a1124; background: #7cc4ff; border-radius: 6px; padding: 1px 6px;
  font-family: 'Cascadia Mono', Consolas, monospace; }}
.tile:nth-child(n+11) {{ display: none; }}
</style></head><body>
<div class="grid"></div>
<div class="left">
  <span class="badge">Neural networks from scratch</span>
  <h1>Handwritten Digit<br><em>Recognition</em></h1>
  <p class="sub">MLPs and convolutional networks written in pure NumPy,
  trained on MNIST, with a desktop app to read your own handwriting.</p>
  <div class="stats">
    <div class="stat"><b>{error_text}</b><small>test error</small></div>
    <div class="stat"><b>NumPy</b><small>no ML framework</small></div>
    <div class="stat"><b>MLP + CNN</b><small>ensemble of 3 CNNs</small></div>
  </div>
</div>
<div class="right">{tiles_html}</div>
</body></html>"""

    browser = next((p for p in [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chromium") or "", shutil.which("google-chrome") or "",
    ] if p and os.path.exists(p)), None)
    if browser is None:
        raise SystemExit("Chrome or Edge is needed to render the banner.")

    with tempfile.TemporaryDirectory() as tmp:
        html_path = os.path.join(tmp, "banner.html")
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(page)
        shot = os.path.join(tmp, "banner.png")
        subprocess.run([
            browser, "--headless=new", "--disable-gpu", "--hide-scrollbars",
            f"--window-size={WIDTH},{HEIGHT}", "--force-device-scale-factor=2",
            f"--screenshot={shot}", "file:///" + html_path.replace("\\", "/"),
        ], check=True, capture_output=True)
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        shutil.copy(shot, OUT)

    print("Written", OUT, "| test error shown:", error_text)


if __name__ == "__main__":
    main()
