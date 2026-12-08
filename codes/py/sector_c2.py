"""Closed m = 0 sector (E || B || node axis z) for a conjugate pair of Weyl (J = 1) or multi-Weyl (J = 2, 3) nodes,
solved independently of the Galerkin solvers, and the alpha^2 coefficient of delta sigma_par without a finite step in alpha.

The sector closes for psi = 0 (kappa_par = -1, also model a) and psi = pi/2 (kappa_par = +1), for untilted nodes and tilts along z.
Variables (u, Theta): u = |d_k|, cos Theta = d_z/u, with k_0 = eps_0 = v_z = mu = 1 and hbar = c = k_B = 1; e is retained, B stands for e B (alpha = e B/2, as in the Galerkin codes).
Fermi-surface measure: d^3k delta(xi - mu) D_chi = (1/J) u_F^(2/J) sin^a Theta D_chi / (d xi/du) dTheta dphi, a = 2/J - 1.
Energy xi = u (1 + eta_O vs + t cos Theta), vs = chi B (J^2/2) sin^(2-2/J) Theta cos Theta u^(-2/J),  D = 1 - eta_B vs.
In-scattering: V_{chi chi'} [M0_chi' + kappa_{chi chi'} cos Theta M1_chi'],  V_intra = 1 - varpi, V_inter = varpi.
delta sigma_par = sigma_zz(B)/sigma_zz(0) - 1 does not depend on the overall scale of V (mu tau_0 drops out of the sector).
The Taylor coefficient of alpha^2 follows from a contour integral over complex B (radius RAD, NC points), i.e. without a finite-difference step.
Usage: python sector_c2.py   (prints the comparison with the crit_*.json files and writes the step-free critical ratios to sector_roots.json)"""
from paths import datafile, FIGDIR
import numpy as np
from scipy.optimize import brentq

# tanh-sinh quadrature on (0, pi): exact up to round-off for the algebraic endpoint behaviour sin^a Theta
_h = 1.0 / 32; _s = np.arange(-6.0 * 32, 6.0 * 32 + 1) * _h
_x = np.tanh(0.5 * np.pi * np.sinh(_s)); _wq = 0.5 * np.pi * _h * np.cosh(_s) / np.cosh(0.5 * np.pi * np.sinh(_s))**2
_keep = (np.abs(_x) < 1.0 - 1e-15) & (_wq > 1e-300)
TH = 0.5 * np.pi * (_x[_keep] + 1.0); WQ = 0.5 * np.pi * _wq[_keep]
ST, CT = np.sin(TH), np.cos(TH)


def node(J, chi, B, t, etaB=1.0, etaO=1.0):
    a = 2.0 / J - 1.0
    s = 0.5 * J**2 * ST**(2.0 - 2.0 / J) * CT                      # vs = chi B s u^(-2/J)
    ds = 0.5 * J**2 * ((2.0 - 2.0 / J) * ST**(1.0 - 2.0 / J) * CT**2 - ST**(3.0 - 2.0 / J))   # d s / d Theta
    c = chi * B * etaO
    u = np.ones_like(TH, dtype=complex) / (1.0 + t * CT)            # Newton for u + c s u^(1-2/J) + t u cos Theta = 1
    for _ in range(60):
        f = u + c * s * u**(1.0 - 2.0 / J) + t * u * CT - 1.0
        fp = 1.0 + c * s * (1.0 - 2.0 / J) * u**(-2.0 / J) + t * CT
        u = u - f / fp
    vs = chi * B * s * u**(-2.0 / J)
    D = 1.0 - etaB * vs
    Gu = 1.0 + c * s * (1.0 - 2.0 / J) * u**(-2.0 / J)              # d/du of u (1 + eta_O vs)
    Gth = c * ds * u**(1.0 - 2.0 / J)                                # d/dTheta of u (1 + eta_O vs)
    kp = (u * ST)**(1.0 / J)                                         # k_perp
    wz = Gu * CT - Gth * ST / u + t
    wp = J * kp**(J - 1) * (Gu * ST + Gth * CT / u)
    Omz = -chi * 0.5 * J**2 * ST**2 * CT / kp**2
    Omp = -chi * J * ST**2 / (2.0 * u * kp)
    hz = (wz + etaB * B * (Omz * wz + Omp * wp)) / D
    mu = WQ * u**(2.0 / J) * ST**a * D / (Gu + t * CT) / J           # Fermi-surface measure (per unit phi)
    return dict(mu=mu, hz=hz, wz=wz, wp=wp, D=D)


def sigma_zz(J, B, varpi, kappa, tilts, etaB=1.0, etaO=1.0):
    nd = [node(J, chi, B, t, etaB, etaO) for chi, t in zip((1, -1), tilts)]
    V = np.array([[1 - varpi, varpi], [varpi, 1 - varpi]])
    K = np.array([[1.0, kappa], [kappa, 1.0]])
    N0 = [np.sum(d['mu']) for d in nd]; N1 = [np.sum(d['mu'] * CT) for d in nd]
    tau = [1.0 / sum(V[i, j] * (N0[j] + K[i, j] * CT * N1[j]) for j in range(2)) for i in range(2)]
    # Lambda_i = tau_i [h_i + sum_j V_ij (M0_j + K_ij cos M1_j)];  unknowns x = (M0+, M1+, M0-, M1-)
    A = np.zeros((5, 4), complex); r = np.zeros(5, complex)
    for i in range(2):
        for p, g in enumerate((1.0, CT)):
            row = 2 * i + p; wgt = nd[i]['mu'] * g * tau[i]
            A[row, 2 * i + p] += 1.0
            r[row] = np.sum(wgt * nd[i]['hz'])
            for j in range(2):
                A[row, 2 * j] -= V[i, j] * np.sum(wgt)
                A[row, 2 * j + 1] -= V[i, j] * K[i, j] * np.sum(wgt * CT)
    A[4, 0] = A[4, 2] = 1.0
    x = np.linalg.solve(A[[0, 1, 3, 4]], r[[0, 1, 3, 4]])      # the M0_- row is dependent (number conservation); square solve keeps B holomorphic
    s = 0.0
    for i in range(2):
        Lam = tau[i] * (nd[i]['hz'] + sum(V[i, j] * (x[2 * j] + K[i, j] * CT * x[2 * j + 1]) for j in range(2)))
        s += np.sum(nd[i]['mu'] * nd[i]['hz'] * Lam)
    return s


RAD, NC = 0.02, 24


def c2(J, r, kappa, tilts=(0.0, 0.0), etaB=1.0, etaO=1.0):
    """alpha^2 Taylor coefficient of sigma_zz(B)/sigma_zz(0) - 1, alpha = B/2."""
    varpi = r**2 / (1 + r**2)
    s0 = sigma_zz(J, 0.0, varpi, kappa, tilts, etaB, etaO).real
    ph = 2 * np.pi * np.arange(NC) / NC
    vals = np.array([sigma_zz(J, 2 * RAD * np.exp(1j * p), varpi, kappa, tilts, etaB, etaO) for p in ph])
    return (np.mean(vals * np.exp(-2j * ph)) / RAD**2).real / s0


def roots(J, kappa, tilts, grid):
    v = [c2(J, x, kappa, tilts) for x in grid]
    return v, [brentq(lambda x: c2(J, x, kappa, tilts), grid[i], grid[i + 1], xtol=1e-6) for i in range(len(grid) - 1) if v[i] * v[i + 1] < 0]


if __name__ == '__main__':
    import json, os
    here = os.path.dirname(os.path.abspath(__file__))
    TL = {'un': (0.0, 0.0), 'opB': (0.4, -0.4), 'eqB': (0.4, 0.4)}; res = []
    for J in (1, 2, 3):
        for cfg, t in TL.items():
            for psi, kap in ((0, -1.0), (90, 1.0)):
                fn = datafile(f'crit_spin_{cfg}.json') if J == 1 else datafile(f'crit_mwspin_J{J}_{cfg}.json')
                rec = [x for x in json.load(open(fn)) if x['psi'] == psi][0]
                v, rt = roots(J, kap, t, rec['grid'])
                dev = max(abs(a - b) / max(abs(b), 1e-3) for a, b in zip(v, rec['c2']))
                print(f'J={J} {cfg:3s} psi={psi:2d}: step-free roots {np.round(rt, 4).tolist()}  Galerkin (step 0.0025) {np.round(rec["roots"], 4).tolist()}'
                      f'  max rel. dev. of c2 on the grid {dev:.1e}', flush=True)
                res.append(dict(J=J, cfg=cfg, psi=psi, grid=rec['grid'], c2=v, roots=rt))
    json.dump(res, open(datafile(f'sector_roots.json'), 'w'), indent=1)
