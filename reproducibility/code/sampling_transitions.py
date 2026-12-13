"""Draw the schematic for fixed dimension and balanced visit counts (Figure 1).

The chart uses the orders in Section 3.4. Its horizontal positions separate
asymptotic regimes, without imposing a numerical scale on m or h.
"""
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Rectangle


def draw(output: Path) -> None:
    """Write the two sampling thresholds as a vector PDF."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with rc_context({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "text.usetex": False}):
        fig = Figure(figsize=(10.8, 3.8))
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, .81))
        ax.set_axis_off()
        left, gaussian, width, right = .225, .45, .725, .965

        def label(x, y, text, size, *, bold=False, align="center"):
            ax.text(x, y, text, fontsize=size, ha=align, va="baseline",
                    fontweight="bold" if bold else "normal")

        for x in (gaussian, width):
            ax.plot([x, x], [.10, .67], color="black", linewidth=.85,
                    dashes=(3.1, 3.1), zorder=0)

        # The two rows change order at different sampling frequencies.
        for split, y in ((gaussian, .53), (width, .28)):
            for x0, x1 in ((left, split), (split, right)):
                ax.add_patch(Rectangle((x0, y - .105), x1 - x0, .21,
                                       edgecolor="black", facecolor="white", lw=1))

        regimes = [
            (left, gaussian, "Region I", r"$mh \lesssim 1$"),
            (gaussian, width, "Region II: intermediate", r"$1 \ll mh \ll \log(1/h)$"),
            (width, right, "Region III", r"$mh \gtrsim \log(1/h)$"),
        ]
        for x0, x1, heading, condition in regimes:
            label((x0 + x1) / 2, .748, heading, 11.8, bold=True)
            label((x0 + x1) / 2, .694, condition, 13)

        label(.027, .542, "Gaussian", 12, bold=True, align="left")
        label(.027, .501, "approximation bound", 12, bold=True, align="left")
        for x, size in (((left + gaussian) / 2, "nmh"), ((gaussian + right) / 2, "n")):
            bound = r"$\left\{\dfrac{(\log n)^7}{" + size + r"}\right\}^{1/4}$"
            label(x, .525, bound, 12.5)
            label(x, .451, r"Effective sample size $\asymp " + size + "$", 10.6)

        label(.027, .292, "Band half-width", 12, bold=True, align="left")
        label(.027, .252, "order", 12, bold=True, align="left")
        x1, x2 = (left + width) / 2, (width + right) / 2
        label(x1, .275, r"$\sqrt{\dfrac{\log(1/h)}{nmh}}$", 12.5)
        label(x1, .201, r"Narrows as $m$ increases", 10.6)
        label(x2, .284, r"$n^{-1/2}$", 12.5)
        label(x2, .201, r"Order determined by $n$", 10.6)

        ax.add_patch(FancyArrowPatch((.215, .10), (.973, .10), arrowstyle="-|>",
                                     mutation_scale=12, color="black", lw=1, zorder=4))
        for x, text in ((gaussian, "$1$"), (width, r"$\log(1/h)$")):
            ax.plot(x, .10, "ko", markersize=4.6, zorder=5)
            label(x, .037, text, 14)
        label(.985, .090, "$mh$", 15)
        label(.027, .109, "Increasing sampling", 10.8, align="left")
        label(.027, .0755, "frequency", 10.8, align="left")
        fig.savefig(output, format="pdf", metadata={
            "Title": "Sampling transitions for Gaussian approximation and simultaneous band width",
            "Subject": "Schematic asymptotic orders for fixed p and balanced counts in Section 3.4",
            "Keywords": "functional data, simultaneous confidence bands, sampling frequency",
            "Creator": "Matplotlib",
            "CreationDate": None,
        })
