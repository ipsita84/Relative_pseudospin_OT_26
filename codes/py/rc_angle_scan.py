"""Critical ratio r_c versus the angle ups of the field to the node axis (fig_mw_rcangle), computed with the Galerkin solver.
E || B = B (sin ups, 0, cos ups), Xi = I - 2 n n^T with n = (sin psi, 0, cos psi), mu tau_0 = 15, alpha = B/2, Richardson steps A and 2A.
The root is bracketed around a start value (previous ups or the stored figure value) and refined by brentq (xtol 1e-3); roots below 0.2 are
recomputed with the step halved (field 'root_half').  Output in the format read by make_figs_mwsm.fig_rcangle:
crit_mwangle_J{J}.json (untilted) and crit_mwangle_{cfg}_J{J}.json (cfg = opp, eq).
Usage: python rc_angle_scan.py J cfg [L]"""
from paths import datafile, FIGDIR
import sys, os, json, time
import numpy as np
from scipy.optimize import brentq
import wsm_tilt_exact as tl
from mwsm_spin_exact import solve_mw_spin, Xi_n

MT, A = 15.0, 0.0025
TILTS = {'un': (0.0, 0.0), 'opp': (0.4, -0.4), 'eq': (0.4, 0.4)}
PSIS, UPS = [0, 45, 90], [0, 30, 60, 90]


def make_c2(J, psi, ups, g, tilt, step):
    Xi = Xi_n(psi); u = np.radians(ups); b = np.array([np.sin(u), 0, np.cos(u)])
    lon = lambda al, s, r: b @ solve_mw_spin(s * 2 * max(al, 1e-9), MT, r**2, J, b, Xi, g=g, tilt=tilt) @ b
    def c2(r):
        z0 = lon(0, 1, r); d = lambda a: 0.5 * (lon(a, 1, r) + lon(a, -1, r)) / z0 - 1
        return (16 * d(step) - d(2 * step)) / (12 * step**2)
    return c2


def bracket_root(c2, r0, rmin=0.04, rmax=3.2):
    """Brackets the sign change of c2 around r0 by expanding both ends; None if c2 keeps its sign on [rmin, rmax]."""
    lo, hi = r0 / 1.3, r0 * 1.3; flo, fhi = c2(lo), c2(hi)
    while flo * fhi > 0:
        if lo < rmin and hi > rmax: return None
        if lo >= rmin: lo /= 1.3; flo = c2(lo)
        if hi <= rmax and flo * fhi > 0: hi *= 1.3; fhi = c2(hi)
    return brentq(c2, lo, hi, xtol=1e-3)


if __name__ == '__main__':
    J, cfg = int(sys.argv[1]), sys.argv[2]; L = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    here = os.path.dirname(os.path.abspath(__file__))
    fn = datafile(f'crit_mwangle_J{J}.json') if cfg == 'un' else datafile(f'crit_mwangle_{cfg}_J{J}.json')
    out = json.load(open(fn)) if os.path.exists(fn) else []
    done = {(r['psi'], r['ups']) for r in out}
    start = json.load(open(datafile(f'fallback_rcangle.json')))[f'J{J}_{cfg}']     # start values for the bracketing only
    g = tl.build_grid(L=L); t0 = time.time()
    for psi in PSIS:
        prev = None
        for k, ups in enumerate(UPS):
            if (psi, ups) in done:
                prev = [r for r in out if (r['psi'], r['ups']) == (psi, ups)][0]['roots']; prev = prev[0] if prev else None; continue
            r0 = prev or start[str(psi)][k] or 1.0
            c2 = make_c2(J, psi, ups, g, TILTS[cfg], A)
            rt = bracket_root(c2, r0)
            rec = dict(J=J, cfg=cfg, psi=psi, ups=ups, L=L, step=A, roots=[rt] if rt else [])
            if rt and rt < 0.2:
                rec['root_half'] = bracket_root(make_c2(J, psi, ups, g, TILTS[cfg], A / 2), rt)
            out.append(rec); prev = rt
            json.dump(out, open(fn, 'w'))
            print(json.dumps(rec), round(time.time() - t0), flush=True)
