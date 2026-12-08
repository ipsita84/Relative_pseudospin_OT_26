"""
Exact semiclassical Boltzmann solution for N Weyl nodes with arbitrary tilt vectors t_chi,
arbitrary directions of B and E, Lorentz force kept.  Natural units hbar = c = k_B = 1, with v = mu = 1;
the elementary charge e is not set to 1: the field argument B stands for the product e B, and sigma is given in units of e^2 (sigma/sigma_0, sigma_0 = e^2 mu^2 tau_0/(3 pi^2 v)).
Method.  Point scatterers give a rank-4 in-scattering kernel per node, spanned by {1, n_x, n_y, n_z}
(n = k-hat).  The remaining operator  [1/tau - e D^{-1} L]  with L = (w x B).grad_k  is inverted by a
spherical-harmonic Galerkin method on the Fermi surface, which is a graph over the unit sphere.
"""
import numpy as np
import scipy.special as sps

def build_grid(Nth=64, Nph=128, L=16):
    zc, wz = np.polynomial.legendre.leggauss(Nth)
    th = np.arccos(zc)
    ph = 2 * np.pi * np.arange(Nph) / Nph
    TH, PH = np.meshgrid(th, ph, indexing='ij')
    W = (wz[:, None] * (2 * np.pi / Nph)) * np.ones((1, Nph))
    TH, PH, W = TH.ravel(), PH.ravel(), W.ravel()
    lm = [(l, m) for l in range(L + 1) for m in range(-l, l + 1)]
    Y = np.empty((TH.size, len(lm)), complex)
    dY = np.empty_like(Y)
    def Yf(l, m):
        return sps.sph_harm_y(l, m, TH, PH) if abs(m) <= l else 0.0 * TH
    for i, (l, m) in enumerate(lm):
        Y[:, i] = Yf(l, m)
        dY[:, i] = 0.5 * (np.sqrt((l - m) * (l + m + 1)) * np.exp(-1j * PH) * Yf(l, m + 1)
                          - np.sqrt((l + m) * (l - m + 1)) * np.exp(1j * PH) * Yf(l, m - 1))
    dphiY = 1j * np.array([m for (l, m) in lm])[None, :] * Y
    return dict(TH=TH, PH=PH, W=W, Y=Y, dY=dY, dphiY=dphiY, lm=lm)


def node_data(g, chi, Bvec, tvec, etaB=1, etaO=1):
    TH, PH = g['TH'], g['PH']
    n = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], 1)
    thh = np.stack([np.cos(TH) * np.cos(PH), np.cos(TH) * np.sin(PH), -np.sin(TH)], 1)
    phh = np.stack([-np.sin(PH), np.cos(PH), 0 * PH], 1)
    a = 1.0 + n @ tvec
    Bn = n @ Bvec
    disc = 1.0 - 2.0 * etaO * chi * a * Bn
    k = (1.0 + np.sqrt(disc)) / (2.0 * a)
    w = n + tvec[None, :] + (etaO * chi / (2 * k**2))[:, None] * (Bvec[None, :] - 2 * Bn[:, None] * n)
    wk = np.sum(w * n, 1)
    Dm = 1.0 - etaB * chi * Bn / (2 * k**2)         # = 1 + e B.Omega
    Dinv = 1.0 / Dm
    Omw = -chi * wk / (2 * k**2)
    ht = w + etaB * Omw[:, None] * Bvec[None, :]
    h = Dinv[:, None] * ht
    rho = k**2 * Dm / wk
    u = np.cross(w, Bvec[None, :])
    V = (u - np.sum(u * n, 1)[:, None] * n) / k[:, None]
    Vth = np.sum(V * thh, 1)
    Vph = np.sum(V * phh, 1) / np.sin(TH)
    return dict(n=n, h=h, rho=rho, Dinv=Dinv, Vth=Vth, Vph=Vph, k=k, wk=wk)


def solve_tilt(B, T, Vmat, chis, tvecs, Bdir, Edir=None, etaB=1, etaO=1, lorentz=True,
               g=None, L=16):
    """Vmat[a][b] = script-V_{ab} (node a <- node b).  Returns sigma_ij/sigma0pair (Boltzmann part)."""
    if g is None:
        g = build_grid(L=L)
    N = len(chis)
    Bvec = B * np.asarray(Bdir, float) / np.linalg.norm(Bdir)
    W, Y, TH = g['W'], g['Y'], g['TH']
    nd = [node_data(g, chis[a], Bvec, np.asarray(tvecs[a], float), etaB, etaO) for a in range(N)]
    N0 = [np.sum(W * d['rho']) for d in nd]
    N1 = [(W * d['rho']) @ d['n'] for d in nd]
    invtau = []
    for a in range(N):
        s = np.zeros(TH.size)
        for b in range(N):
            s += Vmat[a][b] / (2 * np.pi) * (N0[b] + chis[a] * chis[b] * (nd[a]['n'] @ N1[b]))
        invtau.append(s)
    # Galerkin matrices for (1/tau - D^{-1} L) on each node
    proj = (np.conj(Y) * W[:, None]).T          # (nb, ngrid)
    Gs = []
    for a in range(N):
        d = nd[a]
        Lop = d['Vth'][:, None] * g['dY'] + d['Vph'][:, None] * g['dphiY']
        F = invtau[a][:, None] * Y
        if lorentz:
            F = F - d['Dinv'][:, None] * Lop
        M = proj @ F
        sources = np.column_stack([d['h'][:, 0], d['h'][:, 1], d['h'][:, 2],
                                   np.ones(TH.size), d['n'][:, 0], d['n'][:, 1], d['n'][:, 2]]).astype(complex)
        coef = np.linalg.solve(M, proj @ sources)
        Gs.append((Y @ coef).real if np.allclose((Y @ coef).imag, 0, atol=1e-8) else (Y @ coef))
    # unknown vector x = [M0_a, M1x_a, M1y_a, M1z_a]_a ; basis functions per node: 1, n_x,n_y,n_z
    nb = 4 * N
    A = np.eye(nb, dtype=complex)
    Rhs = np.zeros((nb, 3), complex)
    for a in range(N):
        rho = nd[a]['rho']
        basis_t = np.column_stack([np.ones(TH.size), nd[a]['n']])         # test funcs 1,n_x,n_y,n_z
        Gh = Gs[a][:, 0:3]
        G1 = Gs[a][:, 3]
        Gn = Gs[a][:, 4:7]
        for p in range(4):
            row = 4 * a + p
            tf = rho * basis_t[:, p]
            Rhs[row, :] = (W * tf) @ Gh
            for b in range(N):
                c = Vmat[a][b] / (2 * np.pi)
                A[row, 4 * b + 0] -= c * np.sum(W * tf * G1)
                for q in range(3):
                    A[row, 4 * b + 1 + q] -= c * chis[a] * chis[b] * np.sum(W * tf * Gn[:, q])
    cons = np.zeros(nb, complex)
    for a in range(N):
        cons[4 * a] = 1.0
    Aug = np.vstack([A, cons[None, :]])
    Rg = np.vstack([Rhs, np.zeros((1, 3))])
    X, *_ = np.linalg.lstsq(Aug, Rg, rcond=None)
    resid = np.linalg.norm(Aug @ X - Rg)
    # distribution functions and conductivity tensor
    sig = np.zeros((3, 3))
    for j in range(3):
        for a in range(N):
            Lam = Gs[a][:, j].copy()
            for b in range(N):
                c = Vmat[a][b] / (2 * np.pi)
                Lam = Lam + c * (X[4 * b, j] * Gs[a][:, 3]
                                 + chis[a] * chis[b] * sum(X[4 * b + 1 + q, j] * Gs[a][:, 4 + q] for q in range(3)))
            for i in range(3):
                sig[i, j] += (np.sum(W * nd[a]['rho'] * nd[a]['h'][:, i] * Lam)).real / (8 * np.pi**3)
    sig0 = T / (3 * np.pi**2)
    return sig / sig0, resid


def Vscat(T, Vr):
    Vintra = 1.0 / (2 * T * (1 + Vr))
    return Vintra, Vr * Vintra
