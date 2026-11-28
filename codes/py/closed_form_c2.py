"""Closed form of the alpha^2 coefficient c_2 of delta sigma_par (E || B || z) for untilted Weyl nodes (J = 1), eta_B = eta_O = 1,
obtained by exact rational reconstruction from the step-free sector values (sector_c2.py) and checked at independent points:
  kappa_par = -1 (model a, and model b with n || B):  c_2 = (45 - 96 w - 19 w^2 + 8 w^3) / [45 w (1 + w)]
  kappa_par = +1 (model b with n perp B):             c_2 = (45 - 66 w + 8 w^2 + 32 w^3) / (45 w)
with w = varpi = r^2/(1 + r^2).  The first has the single root w_c = 0.43781... (r_c = 0.8825), the second is positive for 0 < w < 1.
Usage: python closed_form_c2.py"""
import numpy as np
from scipy.optimize import brentq
import sector_c2 as S
cf = {-1: lambda w: (45 - 96 * w - 19 * w**2 + 8 * w**3) / (45 * w * (1 + w)), 1: lambda w: (45 - 66 * w + 8 * w**2 + 32 * w**3) / (45 * w)}
if __name__ == '__main__':
    rng = np.random.default_rng(11)
    for k in (-1, 1):
        ws = rng.uniform(0.01, 0.99, 8)
        dev = max(abs(cf[k](w) - S.c2(1, np.sqrt(w / (1 - w)), float(k))) / abs(cf[k](w)) for w in ws)
        print(f'kappa = {k:+d}: max relative deviation from the sector solver at 8 random varpi: {dev:.1e}')
    wc = brentq(cf[-1], 0.1, 0.9); print(f'kappa = -1: varpi_c = {wc:.6f}, r_c = {np.sqrt(wc / (1 - wc)):.5f}')
    w = np.linspace(1e-4, 1, 100001); print(f'kappa = +1: min over (0,1] of 45 w c_2 = {np.min(45 * w * cf[1](w)):.4f} (> 0: no sign change)')
