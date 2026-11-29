"""J = 1, E || B || z, n = (sin psi, 0, cos psi): behaviour of the critical ratio r_c near psi = pi/2 (Fig. fig_spin_rc).
c_2(r_beta) is the alpha_B^2 coefficient of delta sigma_par (Richardson step A = 0.0025, as in psi_star_J1.py).
  eqB, opB: c_2 decreases monotonically with r_beta towards its limit, and r_c diverges at psi*, where the limit (r_beta = 200) changes sign.
            psi_win is the angle at which r_c leaves the scanned window (r_c = 12.8).
  un:       c_2 has a minimum at r_beta ~ 4.4.  For psi* < psi < psi**, c_2 < 0 only between two roots (re-entrant sign change);
            the two roots merge at the fold psi**, where r_c is finite.  The lower and upper branches of roots are stored.
Usage: python fold_psi_J1.py   -> fold_psi_J1.json, log/fold_psi_J1.log"""
from paths import datafile
import json
import numpy as np
from scipy.optimize import brentq, minimize_scalar
import wsm_tilt_exact as tl
import psi_star_J1 as P

RINF, RWIN = 200.0, 12.8
out = {}
# tilted configurations: monotonic c_2 and divergence of r_c
for cfg, (lo, hi) in (('eqB', (88.6, 88.7)), ('opB', (87.7, 87.85))):
    g = tl.build_grid(L=14)
    rs = np.geomspace(1, RINF, 16)
    mono = all(np.all(np.diff([P.c2(cfg, p, g, r=r) for r in rs]) < 0) for p in (lo, 0.5 * (lo + hi)))
    pstar = brentq(lambda p: P.c2(cfg, p, g, r=RINF), lo, hi, xtol=2e-4)
    pwin = brentq(lambda p: P.c2(cfg, p, g, r=RWIN), lo, pstar, xtol=2e-4)
    out[cfg] = dict(monotonic=bool(mono), psi_star=pstar, psi_win=pwin)
    print(cfg, out[cfg], flush=True)
# untilted: fold
g = tl.build_grid(L=12)
cmin = lambda p: minimize_scalar(lambda lr: P.c2('un', p, g, r=np.exp(lr)), bounds=(np.log(3), np.log(6.5)), method='bounded', options={'xatol': 1e-3})
pstar = brentq(lambda p: P.c2('un', p, g, r=RINF), 88.30, 88.36, xtol=2e-4)
pfold = brentq(lambda p: cmin(p).fun, 88.355, 88.36, xtol=2e-4); rfold = float(np.exp(cmin(pfold).x))
low, up = [], []
for p in (88.3, 88.33, 88.347, 88.35, 88.352, 88.354, 88.355):
    rm = float(np.exp(cmin(p).x))
    low.append([p, brentq(lambda r: P.c2('un', p, g, r=r), 1.0, rm, xtol=1e-3)])
    if p > pstar: up.append([p, brentq(lambda r: P.c2('un', p, g, r=r), rm, RINF, xtol=1e-3)])
out['un'] = dict(psi_star=pstar, psi_fold=pfold, r_fold=rfold, lower=low, upper=up)
print('un', out['un'], flush=True)
json.dump(out, open(datafile('fold_psi_J1.json'), 'w'))
