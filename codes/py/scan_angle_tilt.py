"""Weak-field law of sigma(model b, psi = 0) - sigma(model a) for a tilted field and tilts t_+ = t, t_- = rel t along the node axis (t = 0.4).
Usage: python scan_angle_tilt.py -> prints v=0 coincidence, local B-exponents at ups = 60 deg, and the collapse ratio of scan_angle.py for ups = 40, 60, 80 deg."""
import numpy as np
import wsm_tilt_exact as tl
from mwsm_spin_exact import solve_mw_spin, Xi_n
T, Vr, TT = 15., 0.25, 0.4; g = tl.build_grid(L=16)
def D(J, B, ups, tilt):
    u = np.radians(ups); Bd = [np.sin(u), 0, np.cos(u)]
    return solve_mw_spin(B, T, Vr, J, Bd, Xi_n(0), g=g, tilt=tilt) - solve_mw_spin(B, T, Vr, J, Bd, -np.eye(3), g=g, tilt=tilt)
EL = ((0, 0, 'xx', 0), (1, 1, 'yy', 0), (2, 2, 'zz', 0), (0, 1, 'xy', 1), (1, 2, 'yz', 0), (0, 2, 'xz', 1))
for rel, nm_t in ((-1, 't_+=-t_-'), (+1, 't_+=t_-')):
    tilt = (TT, rel * TT)
    for J, Bs in ((2, np.array([0.001, 0.002, 0.004])), (3, np.array([0.0005, 0.001, 0.002]))):
        q = {0: J - 1, 1: J - 1, 2: J}
        d0 = abs(D(J, 0.1, 0., tilt)).max()
        Db = np.array([D(J, b, 60., tilt) for b in Bs]); Du = {u: D(J, Bs[0], u, tilt) for u in (40., 60., 80.)}
        print(nm_t, 'J =', J, ' max|diff| at ups = 0, B = 0.1:', '%.1e' % d0)
        for i, k, nm, e in EL:
            sb = np.diff(np.log(np.abs(Db[:, i, k]) + 1e-300)) / np.diff(np.log(Bs))
            c = [Du[u][i, k] / ((Bs[0] * np.sin(np.radians(u)))**(q[i] + q[k]) * (Bs[0] * np.cos(np.radians(u)))**e) for u in Du]
            print(f'  {nm}: B-exponent {np.round(sb, 2)} (untilted: {q[i] + q[k] + e}), ratio {["%+.3e" % x for x in c]}', flush=True)
