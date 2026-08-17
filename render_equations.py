"""
render_equations.py
===================
Re-renders the equations that used decorative letterforms, using plain Latin
capitals instead.

The manuscript's equations are flat images, not Word math objects, so the only
way to change a symbol inside one is to render the equation again. These are
redrawn in Computer Modern, the same typeface the originals use, so the
replacements sit beside the untouched equations without a visible seam.

What changes, and nothing else:

    script S     -> S     the probability simplex
    blackboard S -> S     the unit sphere, still told apart from the simplex by
                          carrying a superscript where the simplex carries a
                          subscript
    blackboard R -> R     Euclidean space
    blackboard E -> E     expectation
    script C     -> C     the danger region
    script M     -> M     the geodesic risk
    script L     -> L     the governance loss

Equations 3, 4, 5 and 8 already used plain letters and are left alone.

Sizing
------
Equations 9 and 10 exist in the original with exactly the content used here, so
the font size that reproduces their original width is the font size the
original LaTeX used. Calibrating on width rather than height matters: the tight
bounding box carries a fixed padding, which is a large fraction of a short
equation's height but a small fraction of its width. Calibrating on height
instead produced a font a quarter too small. The two independent width
calibrations agree to 0.02 pt, which is what makes the figure trustworthy.

Display equations are then placed at their true physical size. Inline fragments
are placed at the height the original used for each one, so they keep sitting
correctly on the text baseline; those heights were read out of the backup and
are listed below.
"""

import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

OUT = "output/equations"
os.makedirs(OUT, exist_ok=True)

# Computer Modern, the typeface the original equations use. The default
# mathtext mode is left alone: it italicises variables but keeps digits
# upright, which is what LaTeX does and what the untouched equations show.
plt.rcParams["mathtext.fontset"] = "cm"

DPI = 1200
PAD_IN = 0.01
FONTSIZE_DISPLAY = 10.85      # calibrated against equations 9 and 10

# Height in inches that the original used for each inline fragment, read from
# POSResearch_BACKUP_original.docx. Each replacement is rendered at whatever
# font size reproduces its own height, so it sits on the line as before.
INLINE_TARGET_HEIGHT_IN = {
    5: 0.1300,
    6: 0.1683,
    7: 0.1683,
    8: 0.1683,
    9: 0.1317,
    10: 0.1350,
    11: 0.1186,
    12: 0.1186,
}

# mathtext spaces a binary operator inside a subscript as though it were on the
# main line, so "N-1" comes out as "N - 1". The negative thin spaces below
# close that gap back to normal LaTeX subscript spacing.
NM1 = r"N\!-\!1"
TP1 = r"t\!+\!1"
SUM = r"\sum_{i\!=\!1}^{N}"

# ---------------------------------------------------------------------------
# The six numbered equations that carried decorative letterforms.
# Keys match the equation number printed in the manuscript.
# ---------------------------------------------------------------------------

DISPLAY = {
    1: (r"$S_{" + NM1 + r"} = \left\{\,\boldsymbol{\theta} \in R^N \;"
        r"\middle|\; \theta_i > 0,\ " + SUM + r"\, \theta_i = 1 \,\right\}.$"),

    2: (r"$g_{ij}(\boldsymbol{\theta}) = E\left[\, "
        r"\frac{\partial\, \log p(x;\boldsymbol{\theta})}{\partial \theta_i}\, "
        r"\frac{\partial\, \log p(x;\boldsymbol{\theta})}{\partial \theta_j} "
        r"\,\right].$"),

    6: (r"$C_\tau = \left\{\,\phi \in S_{" + NM1 + r"} \;"
        r"\middle|\; \max_i\, \phi_i > \tau \,\right\}.$"),

    7: (r"$M_{\mathrm{risk}}(\boldsymbol{\theta};\tau) = "
        r"\min_{\phi \in \partial C_\tau}\, D_R(\boldsymbol{\theta},\phi),$"),

    9: (r"$\boldsymbol{\theta}_{" + TP1 + r"} = \boldsymbol{\theta}_t - "
        r"\eta\, \nabla L(\boldsymbol{\theta}_t).$"),

    10: (r"$\boldsymbol{\theta}_{" + TP1 + r"} = \boldsymbol{\theta}_t - "
         r"\eta\, G^{-1}(\boldsymbol{\theta}_t)\, "
         r"\nabla L(\boldsymbol{\theta}_t).$"),
}

# ---------------------------------------------------------------------------
# The inline fragments that sit inside running text. Keys are the order in
# which apply_paper_edits.py meets them walking the document top to bottom.
# ---------------------------------------------------------------------------

INLINE = {
    5:  r"$S_{" + NM1 + r"}$",
    6:  r"$S^{" + NM1 + r"}(r\!=\!2)$",
    7:  r"$(S_{" + NM1 + r"},\, g^{\mathrm{FIM}})$",
    8:  r"$S^{" + NM1 + r"}(2) \subset R^N$",
    9:  r"$C_\tau$",
    10: r"$\partial C_\tau$",
    11: r"$C_{50\%}$",
    12: r"$C_{67\%}$",
}


def _size_px(tex, fontsize):
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=fontsize)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=DPI, bbox_inches="tight", pad_inches=PAD_IN,
                transparent=True)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).size


def fontsize_for_height(tex, target_in, lo=3.0, hi=40.0):
    """Font size whose rendered height matches a target, by bisection."""
    target_px = target_in * DPI
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if _size_px(tex, mid)[1] < target_px:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def render(tex, path, fontsize):
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=fontsize)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=PAD_IN,
                transparent=True)
    plt.close(fig)
    return path


def main():
    print("Rendering replacement equations")
    print("-" * 72)
    for n, tex in sorted(DISPLAY.items()):
        p = render(tex, f"{OUT}/eq{n}.png", FONTSIZE_DISPLAY)
        w, h = Image.open(p).size
        print(f"  equation ({n:>2})  {w:>5} x {h:<4} px = "
              f"{w/DPI:.3f} x {h/DPI:.3f} in   at {FONTSIZE_DISPLAY} pt")
    for n, tex in sorted(INLINE.items()):
        fs = fontsize_for_height(tex, INLINE_TARGET_HEIGHT_IN[n])
        p = render(tex, f"{OUT}/inline{n:02d}.png", fs)
        w, h = Image.open(p).size
        print(f"  inline   {n:>3}   {w:>5} x {h:<4} px = "
              f"{w/DPI:.3f} x {h/DPI:.3f} in   at {fs:.2f} pt "
              f"(target height {INLINE_TARGET_HEIGHT_IN[n]:.3f} in)")
    print("-" * 72)
    print(f"  {len(DISPLAY)} display equations and {len(INLINE)} inline "
          f"fragments written to {OUT}/")


if __name__ == "__main__":
    main()
