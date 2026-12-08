"""Exact beyond-RTA solver for a conjugate Weyl pair with a general relative spin structure Xi (node +: R=I, node -: R=Xi).
Adapts wsm_tilt_exact.solve_tilt: only the in-scattering basis functions f^a_q = (R_a^T n)_q change.
Units and normalisation as in wsm_tilt_exact (sigma / sigma_0, sigma_0 = e^2 mu^2 tau_0/(3 pi^2 v), T = mu tau_0; B stands for e B)."""
import numpy as np
import wsm_tilt_exact as tl
from wsm_tilt_exact import build_grid, node_data, Vscat

def solve_spin(B, T, Vmat, chis, tvecs, Rs, Bdir, etaB=1, etaO=1, g=None, L=12, rta=False):
    if g is None:
        g = build_grid(L=L)
    N = len(chis)
    Bvec = B * np.asarray(Bdir, float) / np.linalg.norm(Bdir)
    W, Y, TH = g['W'], g['Y'], g['TH']
    nd = [node_data(g, chis[a], Bvec, np.asarray(tvecs[a], float), etaB, etaO) for a in range(N)]
    Rs = [np.asarray(R, float) for R in Rs]
    N0 = [np.sum(W * d['rho']) for d in nd]
    N1 = [Rs[b].T @ ((W * nd[b]['rho']) @ nd[b]['n']) for b in range(N)]       # int rho n^b
    fa = [nd[a]['n'] @ Rs[a] for a in range(N)]                                # f^a_q = (R_a^T n)_q
    invtau = []
    for a in range(N):
        s = np.zeros(TH.size)
        for b in range(N):
            s += Vmat[a][b] / (2 * np.pi) * (N0[b] + fa[a] @ N1[b])
        invtau.append(s)
    proj = (np.conj(Y) * W[:, None]).T
    Gs = []
    for a in range(N):
        d = nd[a]
        Lop = d['Vth'][:, None] * g['dY'] + d['Vph'][:, None] * g['dphiY']
        M = proj @ (invtau[a][:, None] * Y - d['Dinv'][:, None] * Lop)
        src = np.column_stack([d['h'], np.ones(TH.size), d['n']]).astype(complex)
        Gs.append((Y @ np.linalg.solve(M, proj @ src)).real)
    if rta:                                   # relaxation-time approximation: out-scattering only, Lorentz force kept
        sig = np.zeros((3, 3))
        for j in range(3):
            for a in range(N):
                for i in range(3):
                    sig[i, j] += np.sum(W * nd[a]['rho'] * nd[a]['h'][:, i] * Gs[a][:, j]) / (8 * np.pi**3)
        return sig / (T / (3 * np.pi**2))
    nb = 4 * N
    A = np.eye(nb); Rhs = np.zeros((nb, 3))
    for a in range(N):
        Gh, G1, Gn = Gs[a][:, 0:3], Gs[a][:, 3], Gs[a][:, 4:7]
        Gf = Gn @ Rs[a]                       # resolvent of f^a_q = sum_r R_a[r,q] G_{n_r}
        tfs = np.column_stack([nd[a]['rho'], nd[a]['rho'][:, None] * fa[a]])
        for p in range(4):
            tf = tfs[:, p]
            Rhs[4 * a + p] = (W * tf) @ Gh
            for b in range(N):
                c = Vmat[a][b] / (2 * np.pi)
                A[4 * a + p, 4 * b] -= c * np.sum(W * tf * G1)
                for q in range(3):
                    A[4 * a + p, 4 * b + 1 + q] -= c * np.sum(W * tf * Gf[:, q])
    cons = np.zeros(nb); cons[0::4] = 1.0
    X, *_ = np.linalg.lstsq(np.vstack([A, cons]), np.vstack([Rhs, np.zeros((1, 3))]), rcond=None)
    sig = np.zeros((3, 3))
    for j in range(3):
        for a in range(N):
            Gf = Gs[a][:, 4:7] @ Rs[a]
            Lam = Gs[a][:, j].copy()
            for b in range(N):
                c = Vmat[a][b] / (2 * np.pi)
                Lam += c * (X[4 * b, j] * Gs[a][:, 3] + Gf @ X[4 * b + 1:4 * b + 4, j])
            for i in range(3):
                sig[i, j] += np.sum(W * nd[a]['rho'] * nd[a]['h'][:, i] * Lam) / (8 * np.pi**3)
    return sig / (T / (3 * np.pi**2))

def Xi_model(name, nvec=None):
    if name == 'a': return -np.eye(3)
    n = np.asarray(nvec, float); n = n / np.linalg.norm(n)
    return np.eye(3) - 2 * np.outer(n, n)
