"""Weak-field exponents of sigma^(model b, psi = 0) - sigma^(model a) for a field B = B (sin ups, 0, cos ups) at the angle ups to the node axis
(untilted nodes, mu tau_0 = 15, r_beta^2 = 0.25, L = 16).  Expected: (B sin ups)^(q_i + q_k), q_x = q_y = J - 1, q_z = J, times an extra factor B cos ups for xy, yx, xz, zx.
The weak-field window is B <~ 5e-3 for J = 2 and B <~ 1e-3 for J = 3 (alpha = B/2); the differences stay above the numerical floor (~1e-13) in these windows.
Prints the local B-exponents at ups = 60 deg and the ratio diff / [(B sin ups)^(q_i + q_k) (B cos ups)^e] at the smallest field for ups = 40, 60, 80 deg (constant if the law holds).
Usage: python scan_angle.py"""
import numpy as np
import wsm_tilt_exact as tl
from mwsm_spin_exact import solve_mw_spin, Xi_n
T, Vr = 15., 0.25; g = tl.build_grid(L=16)
def D(J, B, ups):
    u = np.radians(ups); Bd = [np.sin(u), 0, np.cos(u)]
    return solve_mw_spin(B, T, Vr, J, Bd, Xi_n(0), g=g) - solve_mw_spin(B, T, Vr, J, Bd, -np.eye(3), g=g)
EL = ((0, 0, 'xx', 0), (1, 1, 'yy', 0), (2, 2, 'zz', 0), (0, 1, 'xy', 1), (1, 2, 'yz', 0), (0, 2, 'xz', 1))
for J, Bs in ((2, np.array([0.001, 0.002, 0.004])), (3, np.array([0.0005, 0.001, 0.002]))):
    q = {0: J - 1, 1: J - 1, 2: J}
    Db = np.array([D(J, b, 60.) for b in Bs]); Du = {u: D(J, Bs[0], u) for u in (40., 60., 80.)}
    print('J =', J)
    for i, k, nm, e in EL:
        sb = np.diff(np.log(np.abs(Db[:, i, k]) + 1e-300)) / np.diff(np.log(Bs))
        c = [Du[u][i, k] / ((Bs[0] * np.sin(np.radians(u)))**(q[i] + q[k]) * (Bs[0] * np.cos(np.radians(u)))**e) for u in Du]
        print(f'  {nm}: B-exponent {np.round(sb, 2)} (expected {q[i] + q[k] + e}), collapse ratio at B = {Bs[0]:g}: {["%+.3e" % x for x in c]}')
