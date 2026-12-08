"""Independent checks of the zero-field and weak-field analytic results of exact_spinstructure.tex
(own quadratures, not the Galerkin solvers).
 1. J = 1: second-order tilt coefficients of Table tabtiltXi (models a and b, opposite and equal tilts), from a direct solution of the
    zero-field SBE on a product Gauss grid with arbitrary Xi, n and tilt directions (random orientations).
 2. J = 1: Eq. eqsigVzero (zero-field tensor of anisotropic nodes) against the direct solution with V != v I (rescaled variables).
 3. J >= 2: F_J(psi) of Eq. eqFJ, <w_perp^2> and <w_z^2> of Eq. eqavgwJ, the coefficients z_J and p_J of Table tabtiltJ.
 4. J >= 2: the moments of Eq. eqMJzero (first order in the tilt).
 5. J = 1, 2, 3: the node imbalance M^(0)_+ to first order in B, Eqs. eqM0 and eqM0J, and the pumping rate P_chi = -chi J eta_B e B.
 6. The axial integral of Appendix secappmwJ, int du [u/(1 - t u) - sgn u] = (2 t / 3) F(t).
Usage: python zero_field_checks.py"""
import numpy as np
from math import gamma, pi, sqrt
import sector_c2 as S

# ----------------------------------------------------------------------------- 1, 2: J = 1 at B = 0 on the sphere
NT, NP = 48, 96
x, wx = np.polynomial.legendre.leggauss(NT); ph = 2 * pi * np.arange(NP) / NP
X, PH = np.meshgrid(x, ph, indexing='ij'); W = (wx[:, None] * 2 * pi / NP * np.ones((1, NP))).ravel()
st = np.sqrt(1 - X**2); KH = np.stack([st * np.cos(PH), st * np.sin(PH), X], -1).reshape(-1, 3)


def sigma_J1(varpi, Xi, tp, tm):
    """Zero-field conductivity of a conjugate Weyl pair (unit velocity, mu = 1) in units of tau_0/(3 pi^2), tau_0^-1 = 2 (beta_intra^2 + beta_inter^2),
    amplitudes fixed.  Node +: R = I, node -: R = Xi;  overlap (1 + khat^T R_chi R_chi'^T khat')/2."""
    R = [np.eye(3), Xi]; tl = [np.asarray(tp, float), np.asarray(tm, float)]
    V = np.array([[1 - varpi, varpi], [varpi, 1 - varpi]]) / (4 * pi)     # beta^2/(2 pi) with 2 (b_i^2 + b_x^2) = 1 -> tau_0 = 1 for t = 0
    rho = [(1 + KH @ t)**-3 for t in tl]; w = [KH + t[None, :] for t in tl]; f = [KH @ R[c] for c in range(2)]   # f^chi = R_chi^T khat
    N0 = [np.sum(W * r) for r in rho]; N1 = [(W * rho[c]) @ f[c] for c in range(2)]
    tau = [1 / sum(V[i, j] * (N0[j] + f[i] @ N1[j]) for j in range(2)) for i in range(2)]
    # unknowns m_{chi,p} = int rho f_p Lambda, p = 0..3 (f_0 = 1); Lambda_i = tau_i [w_i + sum_j V_ij (m_j0 + f_i . m_j)]
    A = np.zeros((9, 8)); rhs = np.zeros((9, 3))
    for i in range(2):
        basis = np.column_stack([np.ones(len(W)), f[i]])
        for p in range(4):
            g = W * rho[i] * basis[:, p] * tau[i]; A[4 * i + p, 4 * i + p] += 1; rhs[4 * i + p] = g @ w[i]
            for j in range(2):
                A[4 * i + p, 4 * j] -= V[i, j] * np.sum(g); A[4 * i + p, 4 * j + 1:4 * j + 4] -= V[i, j] * (g @ f[i])
    A[8, 0] = A[8, 4] = 1
    m = np.linalg.lstsq(A, rhs, rcond=None)[0]
    s = np.zeros((3, 3))
    for i in range(2):
        Lam = tau[i][:, None] * (w[i] + sum(V[i, j] * (m[4 * j][None, :] + f[i] @ m[4 * j + 1:4 * j + 4]) for j in range(2)))
        s += (W * rho[i] * w[i].T) @ Lam
    return s / (8 * pi / 3)          # RTA value of the untilted pair: 2 x (4 pi/3) tau_0


def table1(p, rel):
    if rel == -1:
        a = (-27 / (10 * (1 + p)**2), 3 * (5 * p + 2) / (10 * (1 + p)**2))
        b = [9*(p-1)*(2*p+3)/10, 3*(2*p**2-9*p+2)/10, -9*p*(2*p+1)/10, -3*p*(p-1)*(2*p-5)/(10*(1+p)), -9*p*(p-1)*(p+2)*(2*p+3)/(10*(1+p)**2), 3*p*(4*p+5)*(p**2+2)/(5*(1+p)**2)]
    else:
        a = (9 * (p - 1) * (2 * p + 3) / (10 * (1 + p)**2), 3 * (p**2 - 7 * p + 1) / (5 * (1 + p)**2))
        b = [-27/10, 3/5, 9*p*(2*p+1)/10, -27*p/(10*(1+p)), 27*p*(p+2)/(10*(1+p)**2), -9*p**2*(2*p**2+5*p-4)/(10*(1+p)**2)]
    return a, b


def tensor2(model, p, rel, u, n):
    I = np.eye(3); u2 = u @ u; nu = n @ u; a, b = table1(p, rel)
    if model == 'a': return a[0] * u2 * I + a[1] * np.outer(u, u)
    return (b[0] * u2 * I + b[1] * np.outer(u, u) + b[2] * nu**2 * I + b[3] * nu * (np.outer(n, u) + np.outer(u, n))
            + b[4] * u2 * np.outer(n, n) + b[5] * nu**2 * np.outer(n, n))


rng = np.random.default_rng(7)
print('1. Table tabtiltXi: max |numerical second-order tensor - table| (Richardson, t = 0.01, 0.02), random n and tilt directions')
for p in (0.2, 0.5, 0.9):
    for model in ('a', 'b'):
        for rel in (-1, 1):
            err = 0
            for _ in range(3):
                n = rng.normal(size=3); n /= np.linalg.norm(n); u = rng.normal(size=3); u /= np.linalg.norm(u)
                Xi = -np.eye(3) if model == 'a' else np.eye(3) - 2 * np.outer(n, n)
                s0 = sigma_J1(p, Xi, 0 * u, 0 * u)
                d = [(sigma_J1(p, Xi, e * u, rel * e * u) - s0) / e**2 for e in (0.01, 0.02)]
                err = max(err, np.abs((4 * d[0] - d[1]) / 3 - tensor2(model, p, rel, u, n)).max())
            zero = 1.5 / (1 + p) * np.eye(3) if model == 'a' else 1.5 * (np.eye(3) - p / (1 + p) * np.outer(n, n))
            print(f'   varpi={p} model {model} t_-={rel:+d} t_+: {err:.1e}   (zero-field tensor deviation {np.abs(s0 - zero).max():.1e})')

print('2. Eq. eqsigVzero: anisotropic V (symmetric positive), zero field, model b, generic n')
Vm = np.array([[1.3, 0.2, -0.1], [0.2, 0.8, 0.15], [-0.1, 0.15, 1.1]]); n = np.array([0.3, -0.5, 0.8]); n /= np.linalg.norm(n); p = 0.35
# in kappa = V k the problem is isotropic with Xi acting on khat(kappa); sigma = V sigma_bar V / det V
sb = sigma_J1(p, np.eye(3) - 2 * np.outer(n, n), np.zeros(3), np.zeros(3))
pred = 1.5 * (Vm @ Vm - p / (1 + p) * np.outer(Vm @ n, Vm @ n))          # bracket of eqsigVzero times 3/2 (units of tau_0/(3 pi^2 det V))
print('   |V sigma_bar V - (3/2)[V^2 - varpi/(1+varpi) (V n)(V n)^T]| =', np.abs(Vm @ sb @ Vm - pred).max(),
      '  det ratio', np.linalg.det(Vm @ sb @ Vm) / (np.linalg.det(Vm)**2 * 1.5**3 / (1 + p)))

# ----------------------------------------------------------------------------- 3, 4: J >= 2 at B = 0 (axisymmetric sector, own Theta quadrature)
def zero_sector(J, varpi, kappa, tp, tm):
    """Returns sigma_zz, sigma_perp (both up to a common J-dependent factor) and the moments <Lambda>, <cos Theta Lambda> of node +
    (normalised by the untilted N0 and tau_0 = 1).  Tilts along z."""
    nd = [S.node(J, c, 0.0, t) for c, t in zip((1, -1), (tp, tm))]
    nu = np.sum(S.node(J, 1, 0.0, 0.0)['mu']).real
    V = np.array([[1 - varpi, varpi], [varpi, 1 - varpi]]) / nu            # tau_0 = 1 for t = 0
    K = np.array([[1, kappa], [kappa, 1]]); C = S.CT
    N0 = [np.sum(d['mu']).real for d in nd]; N1 = [np.sum(d['mu'] * C).real for d in nd]
    tau = [1 / sum(V[i, j] * (N0[j] + K[i, j] * C * N1[j]) for j in range(2)) for i in range(2)]
    A = np.zeros((5, 4)); r = np.zeros(5)
    for i in range(2):
        for q, gq in enumerate((1.0, C)):
            g = (nd[i]['mu'] * gq * tau[i]).real; A[2 * i + q, 2 * i + q] += 1; r[2 * i + q] = np.sum(g * nd[i]['wz'].real)
            for j in range(2):
                A[2 * i + q, 2 * j] -= V[i, j] * np.sum(g); A[2 * i + q, 2 * j + 1] -= V[i, j] * K[i, j] * np.sum(g * C)
    A[4, 0] = A[4, 2] = 1; m = np.linalg.solve(A[[0, 1, 3, 4]], r[[0, 1, 3, 4]])
    szz = sum(np.sum((nd[i]['mu'] * nd[i]['wz'] * tau[i] * (nd[i]['wz'] + sum(V[i, j] * (m[2 * j] + K[i, j] * C * m[2 * j + 1]) for j in range(2)))).real) for i in range(2))
    sp = sum(np.sum((nd[i]['mu'] * nd[i]['wp']**2 * tau[i]).real) for i in range(2)) / 2      # <w_x^2> = <w_perp^2>/2, RTA form exact for J >= 2
    return szz, sp, m[0] / nu, m[1] / nu


FJ = lambda J, w, psi: (J + 2) * (J + 1 + 2 * w * np.sin(psi)**2) / (2 * (J + 1 + 2 * w + w * (J + 2) * (J - 1) * np.cos(psi)**2))
def zJ(J, w, k, rel):
    if k == -1:
        return (J+2)*(3*J*J*w+2*J*w-J-6)/(2*(3*J+2)*(1+J*w)**2) if rel == -1 else (J+2)*(8*J*w*w-3*J*J*w-12*J*w+4*w-J-6)/(2*(3*J+2)*(1+J*w)**2)
    return (J+2)*(8*J*w*w-10*J*w+4*w-J-6)/(2*(3*J+2)) if rel == -1 else -(J+2)*(J+6)/(2*(3*J+2))
def pJ(J, w, k, rel):
    A = (4*J*w*w+2*J*w-J-5)/(5*J); B = -(J+5)/(5*J); return B if k * rel == 1 else A


print('3. J >= 2: F_J, <w^2>, z_J, p_J')
for J in (2, 3):
    d0 = S.node(J, 1, 0.0, 0.0); nu = np.sum(d0['mu']).real
    wp2 = np.sum(d0['mu'] * d0['wp']**2).real / nu; wz2 = np.sum(d0['mu'] * d0['wz']**2).real / nu
    print(f'   J={J}: <w_perp^2> = {wp2:.10f} (Eq. {4*J*J/3*gamma(1/J+0.5)/(sqrt(pi)*gamma(1/J)):.10f}),  <w_z^2> = {wz2:.10f} (Eq. {J/(J+2):.10f}),'
          f'  nu_J = {nu:.10f} (Eq. {sqrt(pi)*gamma(1/J)/(J*gamma(1/J+0.5)):.10f})')
    for w in (0.2, 0.5):
        rta_zz = 2 * np.sum(d0['mu'] * d0['wz']**2).real              # tau_0 = 1, two nodes
        for k, psi in ((-1, 0.0), (1, pi / 2)):
            szz, sp, _, _ = zero_sector(J, w, k, 0.0, 0.0)
            line = f'   J={J} varpi={w} kappa={k:+d}: sigma_zz(0)/RTA = {szz / rta_zz:.10f} (F_J {FJ(J, w, psi):.10f});'
            for rel in (-1, 1):
                dz = []; dp = []
                for e in (0.01, 0.02):
                    a, b, _, _ = zero_sector(J, w, k, e, rel * e); dz.append((a / rta_zz - szz / rta_zz) / e**2); dp.append((b / sp - 1) / e**2)
                line += f'  rel {rel:+d}: z = {(4*dz[0]-dz[1])/3:.6f} ({zJ(J, w, k, rel):.6f}), p = {(4*dp[0]-dp[1])/3:.6f} ({pJ(J, w, k, rel):.6f})'
            print(line)
print('4. Eq. eqMJzero: <Lambda_+>/(tau_0 v_z t) and <cos Theta Lambda_+>/(tau_0 v_z) for t_- = -t_+')
for J in (2, 3):
    Y = J / (J + 2)
    for w in (0.2, 0.5):
        for k in (-1, 1):
            Dk = 1 - Y * ((1 - w) + w * k); eps = 1e-4
            _, _, m0, m1 = zero_sector(J, w, k, eps, -eps); _, _, _, m10 = zero_sector(J, w, k, 0.0, 0.0)
            print(f'   J={J} varpi={w} kappa={k:+d}: M0/(nu tau v t) = {m0 / eps:.8f} (Eq. {-k * Y / Dk:.8f}),  M1/(nu tau v) = {m10:.8f} (Eq. {Y / Dk:.8f})')

# ----------------------------------------------------------------------------- 5: node imbalance linear in B (complex-step in B through the sector solver)
def imbalance(J, varpi, kappa, B, etaB, etaO):
    nd = [S.node(J, c, B, 0.0, etaB, etaO) for c in (1, -1)]
    V = np.array([[1 - varpi, varpi], [varpi, 1 - varpi]]); K = np.array([[1, kappa], [kappa, 1]]); C = S.CT
    N0 = [np.sum(d['mu']) for d in nd]; N1 = [np.sum(d['mu'] * C) for d in nd]
    tau = [1 / sum(V[i, j] * (N0[j] + K[i, j] * C * N1[j]) for j in range(2)) for i in range(2)]
    A = np.zeros((5, 4), complex); r = np.zeros(5, complex)
    for i in range(2):
        for q, gq in enumerate((1.0, C)):
            g = nd[i]['mu'] * gq * tau[i]; A[2 * i + q, 2 * i + q] += 1; r[2 * i + q] = np.sum(g * nd[i]['hz'])
            for j in range(2):
                A[2 * i + q, 2 * j] -= V[i, j] * np.sum(g); A[2 * i + q, 2 * j + 1] -= V[i, j] * K[i, j] * np.sum(g * C)
    A[4, 0] = A[4, 2] = 1
    return np.linalg.solve(A[[0, 1, 3, 4]], r[[0, 1, 3, 4]])[0], np.sum(nd[0]['mu'] * nd[0]['hz'])


print('5. Eqs. eqM0, eqM0J: d M^(0)_+/dB at B = 0 (beta_intra^2 + beta_inter^2 = 1), and d P_+/dB')
for J in (1, 2, 3):
    nu = sqrt(pi) * gamma(1 / J) / (J * gamma(1 / J + 0.5)); Y = J / (J + 2)
    for w in (0.2, 0.6):
        for k in (-1, 1):
            for eB, eO in ((1, 1), (1, 0), (0, 1)):
                h = 1e-20; m, P = imbalance(J, w, k, 1j * h, eB, eO); Dk = 1 - Y * ((1 - w) + w * k)
                pred = -(J / nu) * (eB / (2 * w) + J * k * (eO + eB) / (3 * (J + 2) * Dk)) if eB else -(J / nu) * (J * k * eO / (3 * (J + 2) * Dk))
                print(f'   J={J} varpi={w} kappa={k:+d} (eta_B, eta_O)=({eB},{eO}): {m.imag / h:+.10f} (Eq. {pred:+.10f}),  dP_+/dB = {P.imag / h:+.8f} (Eq. {-J * eB:+d})')

# ----------------------------------------------------------------------------- 6
from scipy.integrate import quad
print('6. Axial integral of Appendix secappmwJ')
for t in (0.1, 0.4, 0.8):
    F = 1.5 / t**3 * (np.log((1 + t) / (1 - t)) - 2 * t)
    v = quad(lambda u: u / (1 - t * u) + 1, -1 / (1 - t), 0)[0] + quad(lambda u: u / (1 - t * u) - 1, 0, 1 / (1 + t))[0]
    print(f'   t={t}: {v:.12f}  (2 t/3) F = {2 * t / 3 * F:.12f}')
