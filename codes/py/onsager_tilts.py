"""J = 2, psi = 45 deg, phi_n = 30 deg, ups = 40 deg, B = 0.1, L = 16: tests of the identity sigma(B; n) = sigma(B; P n), P = diag(1, 1, -1),
and of the Onsager relation sigma_ij(B; t) = sigma_ji(-B; -t), for untilted nodes, opposite tilts and equal tilts (eta_B = eta_O = 1).
The identity follows from time reversal x C_2y (k -> M_y k) combined with time reversal x C_2y with node exchange ((chi, k) -> (-chi, C_2y k)),
the latter requiring t_- = -t_+.  Usage: python onsager_tilts.py"""
import numpy as np
import wsm_tilt_exact as tl
from mwsm_spin_exact import solve_mw_spin
g = tl.build_grid(L=16); T, Vr, B = 15.0, 0.25, 0.1; u = np.radians(40); b = np.array([np.sin(u), 0, np.cos(u)])
p, q = np.radians(45), np.radians(30); n = np.array([np.sin(p) * np.cos(q), np.sin(p) * np.sin(q), np.cos(p)]); Pn = n * np.array([1, 1, -1.])
Xi = lambda v: np.eye(3) - 2 * np.outer(v, v); nr = lambda x, y: np.abs(x - y).max() / np.abs(x).max()
for name, t in (('untilted', (0., 0.)), ('opposite', (0.4, -0.4)), ('equal', (0.4, 0.4))):
    s = solve_mw_spin(B, T, Vr, 2, b, Xi(n), g=g, tilt=t); sP = solve_mw_spin(B, T, Vr, 2, b, Xi(Pn), g=g, tilt=t)
    sTR = solve_mw_spin(-B, T, Vr, 2, b, Xi(n), g=g, tilt=(-t[0], -t[1]))
    s0 = solve_mw_spin(B, T, Vr, 2, b, Xi(np.array([0, 0, 1.])), g=g, tilt=t); s0TR = solve_mw_spin(-B, T, Vr, 2, b, Xi(np.array([0, 0, 1.])), g=g, tilt=(-t[0], -t[1]))
    print(f'{name:9s}: |s(n) - s(Pn)| = {nr(s, sP):.2e},  Onsager |s(B,t) - s^T(-B,-t)| = {nr(s, sTR.T):.2e}  (floor, psi = 0: {nr(s0, s0TR.T):.2e})', flush=True)
