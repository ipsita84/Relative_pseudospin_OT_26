"""Numerical checks of the symmetry relations of the conductivity tensor for J = 2 (and J = 3), field B = B (sin ups, 0, cos ups),
reflection Xi = I - 2 n n^T with n = (sin psi cos phi_n, sin psi sin phi_n, cos psi), tilts along z.
(i)  Relation sigma_ij(B) = e_i e_j sigma_ji(B), e = (1, -1, 1)  [sigma_xz = sigma_zx, sigma_xy = -sigma_yx, sigma_yz = -sigma_zy]
     derived from time reversal combined with C_2y (map k -> M_y k, no node exchange): requires P_y Xi P_y = Xi (phi_n = 0, pi), any tilts along z.
     From time reversal combined with C_2y and the node exchange (map (chi, k) -> (-chi, C_2y k)): requires P' Xi P' = Xi with
     P' = diag(1, -1, -1) for J = 2 (phi_n = +-pi/2), and t_- = -t_+.
(ii) Onsager relation sigma_ij(B; t_+, t_-) = sigma_ji(-B; -t_+, -t_-) (time reversal) and, for eta_B = eta_O = 0,
     sigma_ij(B) = sigma_ji(-B) for any symmetric kernel (adjoint identity).
(iii) B || z, J = 2, 0 < psi < pi/2: sigma_xy = -sigma_yx from (i).
Usage: python symmetry_checks.py"""
import numpy as np
import wsm_tilt_exact as tl
from mwsm_spin_exact import solve_mw_spin, Xi_n
g = tl.build_grid(L=12); T, Vr, B = 15.0, 0.25, 0.1
E = np.array([1, -1, 1.])
TL = {'untilted': (0.0, 0.0), 'opposite': (0.4, -0.4), 'equal': (0.4, 0.4)}


def sig(J, ups, psi, phn, t, sgn=1, eta=(1, 1)):
    u = np.radians(ups); b = np.array([np.sin(u), 0, np.cos(u)])
    return solve_mw_spin(sgn * B, T, Vr, J, b, Xi_n(psi, phn), etaB=eta[0], etaO=eta[1], g=g, tilt=t)


def rel(s):          # deviation from sigma_ij = e_i e_j sigma_ji
    return np.abs(s - np.outer(E, E) * s.T).max() / np.abs(s).max()


if __name__ == '__main__':
    print('(i) deviation from sigma_ij = e_i e_j sigma_ji, J = 2, ups = 40 deg, psi = 45 deg')
    for name, t in TL.items():
        print(f'  {name:9s}', '  '.join(f'phi_n={ph:3d}: {rel(sig(2, 40, 45, ph, t)):.1e}' for ph in (0, 90, 30)), flush=True)
    print('  J = 3, untilted   ', '  '.join(f'phi_n={ph:3d}: {rel(sig(3, 40, 45, ph, (0., 0.))):.1e}' for ph in (0, 90, 30)), flush=True)
    print('(ii) Onsager, J = 2, ups = 40 deg, psi = 45 deg, phi_n = 30 deg')
    for eta in ((1, 1), (0, 0)):
        for name, t in (('untilted', (0., 0.)), ('opposite', (0.4, -0.4))):
            s1 = sig(2, 40, 45, 30, t, 1, eta)
            tr = sig(2, 40, 45, 30, (-t[0], -t[1]), -1, eta)       # time reversal: B -> -B, t -> -t
            ad = sig(2, 40, 45, 30, t, -1, eta)                    # adjoint identity: B -> -B only
            print(f'  eta_B = eta_O = {eta[0]}, {name:9s}: |s(B,t) - s^T(-B,-t)| = {np.abs(s1 - tr.T).max() / np.abs(s1).max():.1e},'
                  f'  |s(B,t) - s^T(-B,t)| = {np.abs(s1 - ad.T).max() / np.abs(s1).max():.1e}', flush=True)
    print('(iii) B || z, J = 2, psi = 45 deg, untilted')
    s = sig(2, 0, 45, 0, (0., 0.))
    print('  sigma =\n', np.array2string(s, precision=6), '\n  sigma_xy + sigma_yx =', s[0, 1] + s[1, 0], ' sigma_xx - sigma_yy =', s[0, 0] - s[1, 1])
    s = sig(2, 0, 45, 0, (0.4, 0.4))
    print('  equal tilts: sigma_xy + sigma_yx =', s[0, 1] + s[1, 0], ' sigma_xx - sigma_yy =', s[0, 0] - s[1, 1], ' |sigma_xx| =', s[0, 0])
