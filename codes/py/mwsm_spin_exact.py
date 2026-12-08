"""Exact beyond-RTA solver for a conjugate pair of multi-Weyl nodes (winding J) with a general relative spin structure Xi.
d^{alpha chi}_k = O^chi d_k, O^+ = I, O^- = Xi (Xi symmetric orthogonal, det = -1).  Only the in-scattering basis functions
f^chi_a = (O^chi dhat_k)_a differ from mwsm_exact.solve_mw (Xi = -I reproduces it).  BC, OMM, FS and weight are those of mwsm_exact.
Natural units hbar = c = k_B = 1, with mu = a = v_z = 1; e is retained: B stands for e B and sigma is in units of e^2.  Tilts: tilt = (t_+, t_-), scalars along the node axis.  rta=True drops the in-scattering term (Lorentz force kept).
Output sigma_ij raw (units of mwsm_exact.solve_mw), Boltzmann part only."""
import numpy as np
try:
    import mwsm_exact as mw                 # sympy version
except ImportError:
    import mwsm_exact_numpy as mw           # numpy version, identical output
from wsm_tilt_exact import build_grid

def solve_mw_spin(B, T, Vr, J, Bdir, Xi, etaB=1, etaO=1, g=None, L=12, tilt=(0.0, 0.0), rta=False):
    if g is None: g = build_grid(L=L)
    chis = (+1, -1); N = 2; Rs = [np.eye(3), np.asarray(Xi, float)]
    Vi, Vx = mw.Vscat(T, Vr, J, g); Vmat = [[Vi, Vx], [Vx, Vi]]
    Bvec = B * np.asarray(Bdir, float) / np.linalg.norm(Bdir)
    W, Y, TH = g['W'], g['Y'], g['TH']
    nd = [mw.node_data(g, chis[a], Bvec, J, etaB, etaO, tilt[a]) for a in range(N)]
    for a in range(N):                                   # f^chi_a = (O^chi dhat^+)_a ; node_data['dh'] = chi dhat^+
        nd[a]['dh'] = (chis[a] * nd[a]['dh']) @ Rs[a]
    N0 = [np.sum(W * d['rho']) for d in nd]
    N1 = [(W * d['rho']) @ d['dh'] for d in nd]
    invtau = []
    for a in range(N):
        s = np.zeros(TH.size)
        for b in range(N): s += Vmat[a][b] / (2 * np.pi) * (N0[b] + nd[a]['dh'] @ N1[b])
        invtau.append(s)
    proj = (np.conj(Y) * W[:, None]).T
    Gs = []
    for a in range(N):
        d = nd[a]
        Lop = d['Vth'][:, None] * g['dY'] + d['Vph'][:, None] * g['dphiY']
        M = proj @ (invtau[a][:, None] * Y - d['Dinv'][:, None] * Lop)
        src = np.column_stack([d['h'][:, 0], d['h'][:, 1], d['h'][:, 2], np.ones(TH.size), d['dh'][:, 0], d['dh'][:, 1], d['dh'][:, 2]]).astype(complex)
        c = np.linalg.solve(M, proj @ src); G = Y @ c
        Gs.append(G.real if np.allclose(G.imag, 0, atol=1e-8) else G)
    sig = np.zeros((3, 3))
    if rta:
        for j in range(3):
            for a in range(N):
                for i in range(3): sig[i, j] += np.sum(W * nd[a]['rho'] * nd[a]['h'][:, i] * Gs[a][:, j]).real / (8 * np.pi**3)
        return sig
    nb = 4 * N; Am = np.eye(nb, dtype=complex); Rhs = np.zeros((nb, 3), complex)
    for a in range(N):
        rho = nd[a]['rho']; bt = np.column_stack([np.ones(TH.size), nd[a]['dh']])
        Gh, G1, Gn = Gs[a][:, 0:3], Gs[a][:, 3], Gs[a][:, 4:7]
        for p in range(4):
            tf = rho * bt[:, p]; Rhs[4 * a + p, :] = (W * tf) @ Gh
            for b in range(N):
                cc = Vmat[a][b] / (2 * np.pi); Am[4 * a + p, 4 * b] -= cc * np.sum(W * tf * G1)
                for q in range(3): Am[4 * a + p, 4 * b + 1 + q] -= cc * np.sum(W * tf * Gn[:, q])
    cons = np.zeros(nb, complex); cons[0::4] = 1.0
    X, *_ = np.linalg.lstsq(np.vstack([Am, cons[None, :]]), np.vstack([Rhs, np.zeros((1, 3))]), rcond=None)
    for j in range(3):
        for a in range(N):
            Lam = Gs[a][:, j].copy()
            for b in range(N):
                cc = Vmat[a][b] / (2 * np.pi)
                Lam = Lam + cc * (X[4 * b, j] * Gs[a][:, 3] + sum(X[4 * b + 1 + q, j] * Gs[a][:, 4 + q] for q in range(3)))
            for i in range(3): sig[i, j] += np.sum(W * nd[a]['rho'] * nd[a]['h'][:, i] * Lam).real / (8 * np.pi**3)
    return sig

def Xi_n(psi_deg, gamma_deg=0.0):
    p, q = np.radians(psi_deg), np.radians(gamma_deg)
    n = np.array([np.sin(p) * np.cos(q), np.sin(p) * np.sin(q), np.cos(p)]); return np.eye(3) - 2 * np.outer(n, n)
