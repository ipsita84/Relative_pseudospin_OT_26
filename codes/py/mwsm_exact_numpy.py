"""
numpy version of mwsm_exact.py (no sympy): xi, the group velocity and the Berry curvature are evaluated with numpy, the derivatives by the complex-step method.
Identical output (checked against the stored data to 1e-9).  Used automatically by mwsm_spin_exact.py when sympy is not installed.

Exact semiclassical Boltzmann solution for a pair of conjugate multi-Weyl nodes (winding J), with an optional tilt t_chi (a scalar along the node axis, or a 3-vector in any direction),
arbitrary directions of B and E, Lorentz force kept.  Natural units hbar = c = k_B = 1, with mu = a = v_z = 1;
the elementary charge e is not set to 1: the field argument B stands for the product e B, and sigma is given in units of e^2 (sigma/e^2), where
d_k = (a Re Z^J, a Im Z^J, v_z k_z), Z = k_x + i k_y, and the conjugate node has d^chi = chi d.
Method.  Point scatterers give a rank-4 in-scattering kernel per node, spanned by {1, dhat_x, dhat_y, dhat_z}
(dhat = unit vector of d^chi evaluated on the Fermi surface).  The operator  [1/tau - e D^{-1} L],
L = (w x B).grad_k, is inverted by a spherical-harmonic Galerkin method on the Fermi surface, which is a graph
over the unit sphere.  For J = 1 the solver reduces to wsm_tilt_exact.py with zero tilts.
"""
import numpy as np
from wsm_tilt_exact import build_grid

A_, V_ = 1.0, 1.0
_cache = {}

def _funcs(J):
    """numpy version (no sympy): xi, gradient of xi by complex-step differentiation, Berry curvature, eps."""
    if J in _cache:
        return _cache[J]
    def eps(kx, ky, kz, Bx=0, By=0, Bz=0, chi=1, eB=0, eO=0):
        rho2 = kx**2 + ky**2
        return np.sqrt(A_**2 * rho2**J + V_**2 * kz**2)
    def Om(kx, ky, kz, Bx=0, By=0, Bz=0, chi=1, eB=0, eO=0):
        rho2 = kx**2 + ky**2
        e = np.sqrt(A_**2 * rho2**J + V_**2 * kz**2)
        pref = A_**2 * V_ * J * rho2**(J - 1)
        return [-chi * pref * kx / (2 * e**3), -chi * pref * ky / (2 * e**3), -chi * pref * J * kz / (2 * e**3)]
    def xi(kx, ky, kz, Bx, By, Bz, chi, eB, eO):
        o = Om(kx, ky, kz, chi=chi)
        return eps(kx, ky, kz) * (1 - eO * (Bx * o[0] + By * o[1] + Bz * o[2]))
    def w(kx, ky, kz, Bx, By, Bz, chi, eB, eO):
        h = 1e-30
        kx = np.asarray(kx, float); ky = np.asarray(ky, float); kz = np.asarray(kz, float)
        return [np.imag(xi(kx + 1j*h, ky, kz, Bx, By, Bz, chi, eB, eO)) / h,
                np.imag(xi(kx, ky + 1j*h, kz, Bx, By, Bz, chi, eB, eO)) / h,
                np.imag(xi(kx, ky, kz + 1j*h, Bx, By, Bz, chi, eB, eO)) / h]
    f = dict(xi=xi, w=w, Om=Om, eps=eps)
    _cache[J] = f
    return f


def node_data(g, chi, Bvec, J, etaB=1, etaO=1, tz=0.0):
    f = _funcs(J)
    tvec = np.array([0.0, 0.0, tz]) if np.ndim(tz) == 0 else np.asarray(tz, float)   # tilt: scalar (along z) or 3-vector
    TH, PH = g['TH'], g['PH']
    n = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], 1)
    thh = np.stack([np.cos(TH) * np.cos(PH), np.cos(TH) * np.sin(PH), -np.sin(TH)], 1)
    phh = np.stack([-np.sin(PH), np.cos(PH), 0 * PH], 1)
    Bx, By, Bz = Bvec
    # radius from xi(k n) = 1 by Newton iteration started from the B = 0 root
    k = np.ones(TH.size)
    for _ in range(40):                                  # B = 0 root: eps(k n) = 1
        kv = k[:, None] * n
        e = f['eps'](kv[:, 0], kv[:, 1], kv[:, 2], 0, 0, 0, chi, 0, 0)
        w0 = np.array(f['w'](kv[:, 0], kv[:, 1], kv[:, 2], 0, 0, 0, chi, 0, 0))
        k = k - (e - 1.0) / np.sum(w0.T * n, 1)
    for _ in range(40):
        kv = k[:, None] * n
        xi = f['xi'](kv[:, 0], kv[:, 1], kv[:, 2], Bx, By, Bz, chi, etaB, etaO) + kv @ tvec
        w = np.array(f['w'](kv[:, 0], kv[:, 1], kv[:, 2], Bx, By, Bz, chi, etaB, etaO)).T
        w = w + tvec[None, :]
        k = k - (xi - 1.0) / np.sum(w * n, 1)
    kv = k[:, None] * n
    xi = f['xi'](kv[:, 0], kv[:, 1], kv[:, 2], Bx, By, Bz, chi, etaB, etaO) + kv @ tvec
    assert np.max(np.abs(xi - 1.0)) < 1e-10, np.max(np.abs(xi - 1.0))
    w = np.array(f['w'](kv[:, 0], kv[:, 1], kv[:, 2], Bx, By, Bz, chi, etaB, etaO)).T
    w = w + tvec[None, :]                                  # tilt: xi -> xi + t_chi . k
    Om = np.array(f['Om'](kv[:, 0], kv[:, 1], kv[:, 2], Bx, By, Bz, chi, etaB, etaO)).T
    Bv = np.array([Bx, By, Bz])
    Dm = 1.0 + etaB * (Om @ Bv)
    Dinv = 1.0 / Dm
    wk = np.sum(w * n, 1)
    Omw = np.sum(Om * w, 1)
    ht = w + etaB * Omw[:, None] * Bv[None, :]
    h = Dinv[:, None] * ht
    rho = k**2 * Dm / wk
    u = np.cross(w, Bv[None, :])
    V = (u - np.sum(u * n, 1)[:, None] * n) / k[:, None]
    Vth = np.sum(V * thh, 1)
    Vph = np.sum(V * phh, 1) / np.sin(TH)
    # unit vector of d^chi on the FS
    Z = (kv[:, 0] + 1j * kv[:, 1])**J
    d = np.stack([A_ * Z.real, A_ * Z.imag, V_ * kv[:, 2]], 1) * chi
    dh = d / np.linalg.norm(d, axis=1)[:, None]
    return dict(n=n, h=h, rho=rho, Dinv=Dinv, Vth=Vth, Vph=Vph, k=k, wk=wk, dh=dh, Om=Om, Dm=Dm)


def Vscat(T, Vr, J, g):
    """script-V_intra, script-V_inter such that 1/tau0 = 1/T at B = 0 (mu = 1)."""
    d = node_data(g, +1, np.zeros(3), J, 0, 0)
    N0 = np.sum(g['W'] * d['rho'])
    Vintra = 2 * np.pi / (N0 * T * (1 + Vr))
    return Vintra, Vr * Vintra


def sigma_AH(g, nd, chis, J, Bvec, etaB=1, etaO=1, nk=48):
    """sigma^AH_ij = -etaB/(8 pi^3) eps_ijl A_l,  A_l = sum_chi int dOmega int_0^{k_chi} k^2 Omega_l dk."""
    f = _funcs(J)
    xs, ws = np.polynomial.legendre.leggauss(nk)
    xs, ws = 0.5 * (xs + 1), 0.5 * ws
    A = np.zeros(3)
    Bx, By, Bz = Bvec
    for chi, d in zip(chis, nd):
        for s, wsn in zip(xs, ws):
            kk = d['k'] * s
            kv = kk[:, None] * d['n']
            Om = np.array(f['Om'](kv[:, 0], kv[:, 1], kv[:, 2], Bx, By, Bz, chi, etaB, etaO)).T
            A += wsn * np.sum(g['W'][:, None] * (kk**2 * d['k'])[:, None] * Om, 0)
    eps = np.zeros((3, 3, 3))
    eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
    eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0
    return -etaB / (8 * np.pi**3) * np.einsum('ijl,l->ij', eps, A)


def solve_mw(B, T, Vr, J, Bdir, etaB=1, etaO=1, lorentz=True, g=None, L=16, ah=True, tilt=(0.0, 0.0)):
    """Returns (sigma_ij raw tensor, residual).  Nodes chi = +,-; Bdir = direction of B."""
    if g is None:
        g = build_grid(L=L)
    chis = (+1, -1)
    N = 2
    Vi, Vx = Vscat(T, Vr, J, g)
    Vmat = [[Vi, Vx], [Vx, Vi]]
    Bvec = B * np.asarray(Bdir, float) / np.linalg.norm(Bdir)
    W, Y, TH = g['W'], g['Y'], g['TH']
    nd = [node_data(g, chis[a], Bvec, J, etaB, etaO, tilt[a]) for a in range(N)]
    N0 = [np.sum(W * d['rho']) for d in nd]
    N1 = [(W * d['rho']) @ d['dh'] for d in nd]
    invtau = []
    for a in range(N):
        s = np.zeros(TH.size)
        for b in range(N):
            s += Vmat[a][b] / (2 * np.pi) * (N0[b] + nd[a]['dh'] @ N1[b])
        invtau.append(s)
    proj = (np.conj(Y) * W[:, None]).T
    Gs = []
    for a in range(N):
        d = nd[a]
        Lop = d['Vth'][:, None] * g['dY'] + d['Vph'][:, None] * g['dphiY']
        F = invtau[a][:, None] * Y
        if lorentz:
            F = F - d['Dinv'][:, None] * Lop
        M = proj @ F
        sources = np.column_stack([d['h'][:, 0], d['h'][:, 1], d['h'][:, 2],
                                   np.ones(TH.size), d['dh'][:, 0], d['dh'][:, 1], d['dh'][:, 2]]).astype(complex)
        coef = np.linalg.solve(M, proj @ sources)
        Gs.append((Y @ coef).real if np.allclose((Y @ coef).imag, 0, atol=1e-8) else (Y @ coef))
    nb = 4 * N
    Am = np.eye(nb, dtype=complex)
    Rhs = np.zeros((nb, 3), complex)
    for a in range(N):
        rho = nd[a]['rho']
        basis_t = np.column_stack([np.ones(TH.size), nd[a]['dh']])
        Gh, G1, Gn = Gs[a][:, 0:3], Gs[a][:, 3], Gs[a][:, 4:7]
        for p in range(4):
            row = 4 * a + p
            tf = rho * basis_t[:, p]
            Rhs[row, :] = (W * tf) @ Gh
            for b in range(N):
                c = Vmat[a][b] / (2 * np.pi)
                Am[row, 4 * b + 0] -= c * np.sum(W * tf * G1)
                for q in range(3):
                    Am[row, 4 * b + 1 + q] -= c * np.sum(W * tf * Gn[:, q])
    cons = np.zeros(nb, complex)
    for a in range(N):
        cons[4 * a] = 1.0
    Aug = np.vstack([Am, cons[None, :]])
    Rg = np.vstack([Rhs, np.zeros((1, 3))])
    X, *_ = np.linalg.lstsq(Aug, Rg, rcond=None)
    resid = np.linalg.norm(Aug @ X - Rg)
    sig = np.zeros((3, 3))
    for j in range(3):
        for a in range(N):
            Lam = Gs[a][:, j].copy()
            for b in range(N):
                c = Vmat[a][b] / (2 * np.pi)
                Lam = Lam + c * (X[4 * b, j] * Gs[a][:, 3] + sum(X[4 * b + 1 + q, j] * Gs[a][:, 4 + q] for q in range(3)))
            for i in range(3):
                sig[i, j] += (np.sum(W * nd[a]['rho'] * nd[a]['h'][:, i] * Lam)).real / (8 * np.pi**3)
    if ah:
        sig = sig + sigma_AH(g, nd, chis, J, Bvec, etaB, etaO)
    return sig, resid


def currents_tensor(sig, bhat, ehat):
    """Current components along E, along the in-plane direction perpendicular to E (planar Hall) and along b x E (Hall)."""
    b = np.asarray(bhat, float); b = b / np.linalg.norm(b)
    e = np.asarray(ehat, float); e = e / np.linalg.norm(e)
    cth = float(e @ b)
    sth = np.sqrt(max(0.0, 1.0 - cth**2))
    jE = e @ sig @ e
    if sth < 1e-12:
        return dict(j_E=jE, j_PH=0.0, j_H=0.0)
    nu_ph = (cth * e - b) / sth
    nu_h = np.cross(b, e) / sth
    return dict(j_E=jE, j_PH=nu_ph @ sig @ e, j_H=nu_h @ sig @ e)
