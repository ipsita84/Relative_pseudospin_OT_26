"""Common plotting scheme of all figures of exact_spinstructure.tex (the scheme of the figures of kwn_noncollinear.tex).

Line width 1.8, tick labels and legends 14 pt, bold axis labels of 19 pt, inward ticks, no grid, no titles, legends in rows below the panels.
Side-by-side panels are separated by a wide horizontal gap (GAP), so that the legends below neighbouring panels never touch.
Dark colours first, light colours second.  A curve whose response vanishes identically is never drawn (curve asserts this).
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from scipy.interpolate import PchipInterpolator

LW, FS_LABEL, FS_TICK, FS_LEG = 1.8, 19, 14, 14
SIZE2, SIZE1 = (10.2, 4.4), (6.2, 4.8)                      # two-panel and one-panel figures; a grid of panels uses 5.1 x 4.8 per panel
GAP = 4.5                                                   # horizontal gap between side-by-side panels (legends included), in units of FS_TICK; the figure is widened by it
NAVY, CRIM, GOLD, TEAL, PURP, BROWN, SKY = '#1b3a8a', '#d1342c', '#e0a21a', '#2a9d8f', '#7b3fa0', '#8c5a2b', '#4fb3e8'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'cm', 'font.size': FS_TICK,
                     'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK, 'legend.fontsize': FS_LEG,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.major.size': 5, 'ytick.major.size': 5,
                     'axes.linewidth': 0.8, 'lines.linewidth': LW, 'figure.dpi': 200})
BOLD = [pe.withStroke(linewidth=0.8, foreground='k')]       # makes the mathtext axis labels bold


def new_fig(rows=1, cols=2, size=None, gap=GAP):
    """Figure with rows x cols panels; returns (fig, list of axes in row-major order)."""
    size = size or ((SIZE2 if cols == 2 else SIZE1) if rows == 1 else (5.1 * cols, 4.8 * rows))
    size = (size[0] + (cols - 1) * gap * FS_TICK / 72, size[1])      # keeps the panel width while leaving room for the gap
    fig, ax = plt.subplots(rows, cols, figsize=size)
    return fig, list(np.atleast_1d(ax).ravel())


def labels(ax, xl, yl):
    for lab, fn in ((xl, ax.set_xlabel), (yl, ax.set_ylabel)):
        fn(lab, fontsize=FS_LABEL).set_path_effects(BOLD)


def curve(ax, x, y, col, ls='-', label=None, fac=1.0):
    """Smooth (monotone interpolation of the computed points) curve; vanishing responses must not be drawn."""
    x = np.asarray(x, float); y = fac * np.asarray(y, float)
    assert np.max(np.abs(y)) > 1e-3, 'vanishing response must not be drawn'
    xf = np.linspace(x[0], x[-1], 240)
    ax.plot(xf, PchipInterpolator(x, y)(xf), color=col, ls=ls, label=label)
    ax.margins(x=0)                                          # curves span the full x range of the frame


def points(ax, x, y, col, ls='-', label=None):
    """Curve through the computed points with markers (critical ratios)."""
    ax.plot(x, y, color=col, ls=ls, marker='o', ms=4.5, label=label)


def psi_axis(ax):
    ax.set_xlim(0, np.pi / 2)
    ax.set_xticks([0, np.pi / 8, np.pi / 4, 3 * np.pi / 8, np.pi / 2])
    ax.set_xticklabels([r'$0$', r'$\pi/8$', r'$\pi/4$', r'$3\pi/8$', r'$\pi/2$'])


def ups_axis(ax):
    ax.set_xlim(0, np.pi / 2)
    ax.set_xticks([0, np.pi / 6, np.pi / 3, np.pi / 2])
    ax.set_xticklabels([r'$0$', r'$\pi/6$', r'$\pi/3$', r'$\pi/2$'])


def legend(ax, ncol=None, size=None):
    """Legend below the panel, entries filled row by row (one row up to three entries, two rows for four or five, unless ncol is given)."""
    h, l = ax.get_legend_handles_labels()
    n = len(h)
    ncol = ncol or (n if n <= 3 else -(-n // 2))
    nrow = -(-n // ncol)
    order = [r * ncol + c for c in range(ncol) for r in range(nrow) if r * ncol + c < n]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc='upper center', bbox_to_anchor=(0.5, -0.25),
              ncol=ncol, frameon=False, columnspacing=1.0, handlelength=1.6, handletextpad=0.5, **({'fontsize': size} if size else {}))


def save(fig, path, gap=GAP):
    for ax in fig.axes:                                      # every axis label must carry the bold effect
        for lab in (ax.xaxis.label, ax.yaxis.label):
            assert lab.get_text() and lab.get_path_effects(), 'axis label not bold in %s' % path
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.tight_layout(w_pad=gap)                               # pads the gap between the extents of neighbouring panels, legends included
    fig.savefig(path, bbox_inches='tight', dpi=600)          # 600 dpi line art at the printed size (and above)
    plt.close(fig)
