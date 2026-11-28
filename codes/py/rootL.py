"""Critical ratio from the Galerkin solver versus the cutoff L (Richardson steps 0.0025, 0.005), bracketed around a start value.
Usage: python rootL.py J psi cfg r_start L1 [L2 ...]   (cfg = un, opB, eqB; field and tilts along z)"""
import sys, json, time, numpy as np
from scipy.optimize import brentq
import wsm_tilt_exact as tl
from mwsm_spin_exact import solve_mw_spin, Xi_n
from wsm_spin_exact import solve_spin, Xi_model
A = 0.0025; TL = {'un': (0.0, 0.0), 'opB': (0.4, -0.4), 'eqB': (0.4, 0.4)}
J, psi, cfg, r0 = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], float(sys.argv[4])
for L in map(int, sys.argv[5:]):
    g = tl.build_grid(L=L, Nth=max(64, 3 * L), Nph=max(128, 6 * L)); t = TL[cfg]; t0 = time.time()
    if J == 1:
        Xi = Xi_model('b', [np.sin(np.radians(psi)), 0, np.cos(np.radians(psi))])
        def lon(al, s, r):
            Vi, Vn = tl.Vscat(15., r**2)
            return solve_spin(s * 2 * max(al, 1e-9), 15., [[Vi, Vn], [Vn, Vi]], [1, -1], [np.array([0, 0, t[0]]), np.array([0, 0, t[1]])], [np.eye(3), Xi], [0, 0, 1.], g=g)[2, 2]
    else:
        def lon(al, s, r):
            return solve_mw_spin(s * 2 * max(al, 1e-9), 15., r**2, J, [0, 0, 1.], Xi_n(psi), g=g, tilt=t)[2, 2]
    def c2(r):
        z0 = lon(0, 1, r); d = lambda a: 0.5 * (lon(a, 1, r) + lon(a, -1, r)) / z0 - 1 if cfg != 'un' else lon(a, 1, r) / z0 - 1
        return (16 * d(A) - d(2 * A)) / (12 * A**2)
    lo, hi = r0 / 1.25, r0 * 1.25
    while c2(lo) * c2(hi) > 0: lo, hi = lo / 1.25, hi * 1.25
    rt = brentq(c2, lo, hi, xtol=1e-3)
    print(json.dumps(dict(J=J, psi=psi, cfg=cfg, L=L, root=rt, sec=round(time.time() - t0))), flush=True)
