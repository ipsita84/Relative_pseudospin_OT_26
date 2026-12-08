"""J = 1, E || B || z, n = (sin psi, 0, cos psi): critical angle psi* at which the critical ratio r_c diverges.
Beyond psi*, the alpha_B^2 coefficient c_2 of delta sigma_par is positive for every ratio of the amplitudes.  psi* is the root of c_2 at
large r_beta (r = 40, varpi = 0.99938, where c_2 has saturated), found by bisection.  Settings as in make_figs_wsm.py.
Usage: python psi_star_J1.py   -> psi_star_J1.json"""
from paths import datafile, FIGDIR
import json
import numpy as np
import wsm_tilt_exact as tl
from wsm_spin_exact import solve_spin, Xi_model
MT, A, TILT, R = 15.0, 0.0025, 0.4, 40.0
Bz, z, I3 = np.array([0, 0, 1.]), np.zeros(3), np.eye(3)


def c2(cfg, psi, g, r=R):
    p = np.radians(psi); Xi = Xi_model('b', [np.sin(p), 0, np.cos(p)])
    t = {'un': (z, z), 'opB': (TILT * Bz, -TILT * Bz), 'eqB': (TILT * Bz, TILT * Bz)}[cfg]
    Vi, Vn = tl.Vscat(MT, r**2)
    lon = lambda al, s: solve_spin(s * 2 * max(al, 1e-9), MT, [[Vi, Vn], [Vn, Vi]], [1, -1], list(t), [I3, Xi], Bz, g=g)[2, 2]
    z0 = lon(0, 1); d = lambda a: 0.5 * (lon(a, 1) + lon(a, -1)) / z0 - 1
    return (16 * d(A) - d(2 * A)) / (12 * A**2)


if __name__ == '__main__':
    out = {}
    for cfg, (lo, hi) in (('un', (88.0, 88.5)), ('eqB', (88.5, 88.75)), ('opB', (87.75, 88.0))):
        g = tl.build_grid(L=12 if cfg == 'un' else 14); flo = c2(cfg, lo, g)
        for _ in range(10):
            mid = 0.5 * (lo + hi); fm = c2(cfg, mid, g)
            if fm * flo > 0: lo, flo = mid, fm
            else: hi = mid
        out[cfg] = 0.5 * (lo + hi); print(cfg, 'psi* =', round(out[cfg], 3), 'deg', flush=True)
    json.dump(out, open(datafile('psi_star_J1.json'), 'w'))
