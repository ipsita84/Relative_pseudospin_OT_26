"""Size of the violation of the Onsager relation sigma_ij(B; t) = sigma_ji(-B; -t) and of sigma_ij = e_i e_j sigma_ji (e = (1,-1,1))
for J = 2, ups = 40 deg, psi = 45 deg, phi_n = 30 deg, versus B and the cutoff L; eta_B = eta_O = 1 and 0.
Also B || z: sigma_xx - sigma_yy for opposite and equal tilts (exchange symmetry M_z R_z(pi/2) requires t_- = -t_+).
Usage: python onsager_scan.py"""
import numpy as np
import wsm_tilt_exact as tl
from mwsm_spin_exact import solve_mw_spin, Xi_n
T, Vr = 15.0, 0.25; E = np.array([1, -1, 1.]); u = np.radians(40); b = np.array([np.sin(u), 0, np.cos(u)])
for L in (12, 16):
    g = tl.build_grid(L=L)
    for eta in ((1, 1), (0, 0)):
        for B in (0.1, 0.2, 0.4):
            s = solve_mw_spin(B, T, Vr, 2, b, Xi_n(45, 30), etaB=eta[0], etaO=eta[1], g=g)
            sm = solve_mw_spin(-B, T, Vr, 2, b, Xi_n(45, 30), etaB=eta[0], etaO=eta[1], g=g)
            s0 = solve_mw_spin(B, T, Vr, 2, b, Xi_n(0), etaB=eta[0], etaO=eta[1], g=g)       # psi = 0: both relations exact -> numerical floor
            s0m = solve_mw_spin(-B, T, Vr, 2, b, Xi_n(0), etaB=eta[0], etaO=eta[1], g=g)
            nr = lambda x, y: np.abs(x - y).max() / np.abs(x).max()
            print(f'L={L} eta={eta} B={B}: Onsager {nr(s, sm.T):.2e} (floor {nr(s0, s0m.T):.2e}),  e_i e_j relation {nr(s, np.outer(E, E) * s.T):.2e} (floor {nr(s0, np.outer(E, E) * s0.T):.2e})', flush=True)
g = tl.build_grid(L=12)
for name, t in (('opposite', (0.4, -0.4)), ('equal', (0.4, 0.4))):
    s = solve_mw_spin(0.1, T, Vr, 2, [0, 0, 1.], Xi_n(45), g=g, tilt=t)
    print(f'B || z, {name} tilts: (sigma_xx - sigma_yy)/sigma_xx = {(s[0, 0] - s[1, 1]) / s[0, 0]:.2e}, (sigma_xy + sigma_yx)/sigma_xy = {(s[0, 1] + s[1, 0]) / s[0, 1]:.2e}', flush=True)
