"""
build_architecture_figure.py
============================
Compiles figures/architecture.tex and exports it as output/14_architecture.png.

The diagram is drawn in TikZ at the width it is actually printed at, 6.5 inches,
so its type is set at true size. The earlier matplotlib version was drawn 13.5
inches wide and then scaled to fit the column, which shrank every label with it
and is why the labels were hard to read.

Export is via PDF, so the intermediate is vector and the only rasterisation
happens once, at the requested resolution.
"""

import os
import shutil
import subprocess
import sys

TEX_DIR = "figures"
TEX = "architecture.tex"
PDF = "architecture.pdf"
TARGET = "output/14_architecture.png"

# The figure is placed 6.5 in wide in the manuscript. 600 dpi at that width is
# 3900 px, comfortably past the 300 dpi a print submission asks for.
PLACED_WIDTH_IN = 6.5
DPI = 600

TEXBIN = "/Library/TeX/texbin"


def _env():
    env = dict(os.environ)
    if os.path.isdir(TEXBIN) and TEXBIN not in env.get("PATH", ""):
        env["PATH"] = TEXBIN + os.pathsep + env.get("PATH", "")
    return env


def _run(cmd, cwd=None):
    r = subprocess.run(cmd, cwd=cwd, env=_env(), capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-3000:] + "\n" + r.stderr[-2000:] + "\n")
        raise SystemExit(f"command failed: {' '.join(cmd)}")
    return r


def main():
    if shutil.which("pdflatex", path=_env()["PATH"]) is None:
        raise SystemExit(
            "pdflatex not found. Install MacTeX or TeX Live, or keep the "
            "existing output/14_architecture.png, which is already built."
        )

    print("Building the architecture figure")
    print("-" * 62)
    _run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", TEX],
         cwd=TEX_DIR)
    print(f"  compiled {TEX_DIR}/{PDF}")

    _run(["pdftoppm", "-r", str(DPI), "-png", "-singlefile",
          PDF, "architecture"], cwd=TEX_DIR)
    src = os.path.join(TEX_DIR, "architecture.png")
    os.makedirs("output", exist_ok=True)
    shutil.copyfile(src, TARGET)

    from PIL import Image
    w, h = Image.open(TARGET).size
    print(f"  rasterised at {DPI} dpi -> {w} x {h} px")
    print(f"  placed {PLACED_WIDTH_IN} in wide in the manuscript, "
          f"which is {round(w / PLACED_WIDTH_IN)} dpi on the page")
    print(f"  wrote {TARGET}")

    for junk in ("architecture.aux", "architecture.log", "architecture.png"):
        f = os.path.join(TEX_DIR, junk)
        if os.path.exists(f):
            os.remove(f)
    print("-" * 62)


if __name__ == "__main__":
    main()
