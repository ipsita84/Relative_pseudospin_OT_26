# Independent B=0 solver (J=1, unit velocity, mu=1): checks Table tabtiltXi and Eq. eqMtilt1
import numpy as np
xg, wg = np.polynomial.legendre.leggauss(48); nph = 96
ph = 2*np.pi*np.arange(nph)/nph
C, P = np.meshgrid(xg, ph, indexing='ij'); S = np.sqrt(1-C**2)
K = np.stack([S*np.cos(P), S*np.sin(P), C], -1).reshape(-1, 3)
W = (np.outer(wg, np.full(nph, 2*np.pi/nph))).reshape(-1)
def refl(n): n = np.asarray(n, float); n /= np.linalg.norm(n); return np.eye(3)-2*np.outer(n, n)
def solve(Xi, tp, tm, varpi, tau0=1.0):
    bs = 1/(2*tau0); b2 = {(1,1):(1-varpi)*bs, (-1,-1):(1-varpi)*bs, (1,-1):varpi*bs, (-1,1):varpi*bs}
    R = {1: np.eye(3), -1: Xi}; t = {1: np.asarray(tp,float), -1: np.asarray(tm,float)}
    rho = {c: 1/(1+K@t[c])**3 for c in (1,-1)}
    f = {c: np.hstack([np.ones((len(K),1)), K@R[c]]) for c in (1,-1)}   # n^chi = R^T k  -> rows k^T R
    h = {c: K + t[c] for c in (1,-1)}
    Fm = {c: (W*rho[c]) @ f[c] for c in (1,-1)}                          # int rho f_p
    rate = {c: sum(b2[c,cp]/(2*np.pi) * f[c] @ Fm[cp] for cp in (1,-1)) for c in (1,-1)}
    tau = {c: 1/rate[c] for c in (1,-1)}
    # unknown moments M[c,p,j]; Lambda_c = tau(h + sum_cp b2/(2pi) f_c M_cp)
    idx = {(c,p): i for i,(c,p) in enumerate([(c,p) for c in (1,-1) for p in range(4)])}
    A = np.zeros((9, 8)); rhs = np.zeros((9, 3))
    for c in (1,-1):
        for p in range(4):
            r = idx[c,p]; A[r, r] += 1
            g = W*rho[c]*f[c][:,p]*tau[c]
            rhs[r] = g @ h[c]
            for cp in (1,-1):
                for q in range(4):
                    A[r, idx[cp,q]] -= b2[c,cp]/(2*np.pi) * g @ f[c][:,q]
    A[8, idx[1,0]] = A[8, idx[-1,0]] = 1
    M = np.linalg.lstsq(A, rhs, rcond=None)[0]
    sig = np.zeros((3,3))
    for c in (1,-1):
        Lam = tau[c][:,None]*(h[c] + sum(b2[c,cp]/(2*np.pi)*f[c] @ M[[idx[cp,q] for q in range(4)]] for cp in (1,-1)))
        sig += (W*rho[c]*h[c].T) @ Lam
    return sig/(8*np.pi*tau0/3), M, idx
def table(varpi, sgn):
    w = varpi
    if sgn < 0:
        a1 = -27/(10*(1+w)**2); a2 = 3*(5*w+2)/(10*(1+w)**2)
        b = [9*(w-1)*(2*w+3)/10, 3*(2*w**2-9*w+2)/10, -9*w*(2*w+1)/10, -3*w*(w-1)*(2*w-5)/(10*(1+w)),
             -9*w*(w-1)*(w+2)*(2*w+3)/(10*(1+w)**2), 3*w*(4*w+5)*(w**2+2)/(5*(1+w)**2)]
    else:
        a1 = 9*(w-1)*(2*w+3)/(10*(1+w)**2); a2 = 3*(w**2-7*w+1)/(5*(1+w)**2)
        b = [-27/10, 3/5, 9*w*(2*w+1)/10, -27*w/(10*(1+w)), 27*w*(w+2)/(10*(1+w)**2), -9*w**2*(2*w**2+5*w-4)/(10*(1+w)**2)]
    return a1, a2, b
def pred2(model, n, that, varpi, sgn):
    a1, a2, b = table(varpi, sgn); t = that
    if model == 'a': return a1*(t@t)*np.eye(3) + a2*np.outer(t,t)
    nt = n@t; N = np.outer(n,n)
    return (b[0]*(t@t)*np.eye(3) + b[1]*np.outer(t,t) + b[2]*nt**2*np.eye(3) + b[3]*nt*(np.outer(n,t)+np.outer(t,n))
            + b[4]*(t@t)*N + b[5]*nt**2*N)
rng = np.random.default_rng(3); varpi = 0.2; worst = 0
for trial in range(4):
    n = rng.normal(size=3); n /= np.linalg.norm(n); tdir = rng.normal(size=3); tdir /= np.linalg.norm(tdir)
    for model in ('a','b'):
        Xi = -np.eye(3) if model=='a' else refl(n)
        for sgn in (-1, 1):
            s0 = solve(Xi, 0*tdir, 0*tdir, varpi)[0]
            e1, e2 = 0.02, 0.04
            s1 = solve(Xi, e1*tdir, sgn*e1*tdir, varpi)[0]; s2 = solve(Xi, e2*tdir, sgn*e2*tdir, varpi)[0]
            coef = (4*(s1-s0)/e1**2 - (s2-s0)/e2**2)/3        # Richardson, removes t^4
            pr = pred2(model, n, tdir, varpi, sgn)
            err = np.abs(coef-pr).max(); worst = max(worst, err)
            print(trial, model, 'opp' if sgn<0 else 'eq ', 'max|num-table| =', f'{err:.2e}', ' |coef| =', f'{np.abs(pr).max():.3f}')
print('zero-tilt check b:', solve(refl(n), 0*n, 0*n, varpi)[0].round(6), 'expect 1.5(I - w/(1+w) nn)')
print('worst', worst)
# eqMtilt1: M_{+,0} to first order
for model in ('a','b'):
    Xi = -np.eye(3) if model=='a' else refl(n)
    A = np.linalg.inv(np.eye(3) - ((1-varpi)*np.eye(3) + varpi*Xi)/3)
    eps = 1e-3; M = solve(Xi, eps*tdir, -eps*tdir, varpi)
    Mp0 = M[1][M[2][1,0]]/eps
    print(model, 'M+0/t num', Mp0.round(6), ' paper', (-(4*np.pi/3)*A@Xi@tdir).round(6))
    Mpp = np.array([M[1][M[2][1,p]] for p in (1,2,3)])
    print(model, 'M+p num', Mpp.round(5).tolist(), 'paper', ((4*np.pi/3)*A).round(5).tolist())
