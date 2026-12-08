"""Checks the second-order tilt expansion of the zero-field conductivity (coefficient Table, Eqs. eqsigtilta and eqsigtiltb)
against the numerical solver: the deviation divided by t^4 must stay constant when the tilt is doubled.
Run from this folder: python verify_tilt_expansion.py"""
import numpy as np
import wsm_tilt_exact as tl
from wsm_spin_exact import solve_spin
g = tl.build_grid(L=14); T = 1.0
cs = {1: lambda p: [-27/10, 3/5, 9*p*(2*p+1)/10, -27*p/(10*(p+1)), 27*p*(p+2)/(10*(p+1)**2), -9*p**2*(2*p**2+5*p-4)/(10*(p+1)**2)],
      -1: lambda p: [9*(p-1)*(2*p+3)/10, 3*(2*p**2-9*p+2)/10, -9*p*(2*p+1)/10, -3*p*(p-1)*(2*p-5)/(10*(p+1)), -9*p*(p-1)*(p+2)*(2*p+3)/(10*(p+1)**2), 3*p*(4*p+5)*(p**2+2)/(5*(p+1)**2)]}
ca = {1: lambda p: (9*(p-1)*(2*p+3)/(10*(p+1)**2), 3*(p**2-7*p+1)/(5*(p+1)**2)), -1: lambda p: (-27/(10*(p+1)**2), 3*(5*p+2)/(10*(p+1)**2))}
def ana(model, rel, p, u, n):
    I = np.eye(3); u2 = u @ u; nu = n @ u
    if model == 'a':
        a1, a2 = ca[rel](p); return 1.5/(1+p)*I, a1*u2*I + a2*np.outer(u, u)
    c = cs[rel](p)
    return 1.5*(I - p/(1+p)*np.outer(n, n)), c[0]*u2*I + c[1]*np.outer(u, u) + c[2]*nu**2*I + c[3]*nu*(np.outer(n, u)+np.outer(u, n)) + c[4]*u2*np.outer(n, n) + c[5]*nu**2*np.outer(n, n)
rng = np.random.default_rng(3)
for p in (0.3, 0.8, 0.05):
    Vi, Vn = tl.Vscat(T, p/(1-p)); V = [[Vi, Vn], [Vn, Vi]]
    u0 = rng.normal(size=3); u0 /= np.linalg.norm(u0); n = rng.normal(size=3); n /= np.linalg.norm(n)
    for model in ('a', 'b'):
        for rel in (1, -1):
            Xi = -np.eye(3) if model == 'a' else np.eye(3) - 2*np.outer(n, n); errs = []
            for e in (0.1, 0.2):
                num = solve_spin(1e-9, T, V, [1, -1], [e*u0, rel*e*u0], [np.eye(3), Xi], np.array([0, 0, 1.]), g=g)
                z, d = ana(model, rel, p, u0, n); errs.append(np.abs(num - (z + e**2*d)).max()/e**4)
            print(f'p_inter={p} model {model} t_-={rel:+d} t_+ : deviation/t^4 at t=0.1, 0.2 =', np.round(errs, 3))
