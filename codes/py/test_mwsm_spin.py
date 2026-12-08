"""Multi-Weyl checks of exact_spinstructure.tex: (i) Xi = -I reproduces mwsm_exact.solve_mw, (ii) the full tensor of model b at psi = 0 equals that of model a,
(iii) the zero-field factor F_J(psi) of Eq. eqFJ and sigma_perp(0) = RTA, (iv) the tilt coefficients z_J, p_J of the coefficient table (psi = 0 and pi/2).
Run from this folder: python test_mwsm_spin.py"""
import numpy as np
try:
    import mwsm_exact as mw                 # sympy version
except ImportError:
    import mwsm_exact_numpy as mw           # numpy version, identical output
from mwsm_spin_exact import solve_mw_spin, Xi_n
from wsm_tilt_exact import build_grid
g = build_grid(L=12); T = 15.; Bz = [0, 0, 1.]; b = 1e-9
F = lambda J, w, psi: (J+2)*(J+1+2*w*np.sin(np.radians(psi))**2)/(2*(J+1+2*w+w*(J+2)*(J-1)*np.cos(np.radians(psi))**2))
def zJ(J, w, xi, rel):
    if xi == -1: return (J+2)*(3*J*J*w+2*J*w-J-6)/(2*(3*J+2)*(1+J*w)**2) if rel == -1 else (J+2)*(8*J*w*w-3*J*J*w-12*J*w+4*w-J-6)/(2*(3*J+2)*(1+J*w)**2)
    return (J+2)*(8*J*w*w-10*J*w+4*w-J-6)/(2*(3*J+2)) if rel == -1 else -(J+2)*(J+6)/(2*(3*J+2))
def pJ(J, w, xi, rel):
    A = (4*J*w*w+2*J*w-J-5)/(5*J); B = -(J+5)/(5*J); return {(-1, -1): B, (-1, 1): A, (1, -1): A, (1, 1): B}[(xi, rel)]
for J in (2, 3):
    for Vr in (0.25, 1.0):
        a, _ = mw.solve_mw(0.1, T, Vr, J, Bz, g=g, ah=False); a2 = solve_mw_spin(0.1, T, Vr, J, Bz, -np.eye(3), g=g); b0 = solve_mw_spin(0.1, T, Vr, J, Bz, Xi_n(0), g=g)
        print(f'J={J} Vr={Vr}: model a vs solve_mw {np.abs(a-a2).max():.1e}, model b (psi=0) vs model a, full tensor {np.abs(b0-a2).max():.1e}')
    Vr = 0.25; w = Vr/(1+Vr); r = solve_mw_spin(b, T, Vr, J, Bz, np.eye(3), g=g, rta=True)
    for psi in (0, 30, 60, 90):
        s = solve_mw_spin(b, T, Vr, J, Bz, Xi_n(psi), g=g)
        print(f'  psi={psi}: sigma_zz(0)/RTA = {s[2,2]/r[2,2]:.5f}, F_J = {F(J,w,psi):.5f}, sigma_xx(0)/RTA = {s[0,0]/r[0,0]:.5f}')
    for psi, xi in ((0, -1), (90, 1)):
        for rel in (-1, 1):
            res = []
            for t in (0.05, 0.1):
                s = solve_mw_spin(b, T, Vr, J, Bz, Xi_n(psi), g=g, tilt=(t, rel*t)); res.append(((s[2,2]/r[2,2]-F(J,w,psi))/t**2, (s[0,0]/r[0,0]-1)/t**2))
            print(f'  xi={xi:+d} tilts {rel:+d}: numerical (z, p) at t=0.05, 0.1: {np.round(res, 3).tolist()}, table: {zJ(J,w,xi,rel):.3f} {pJ(J,w,xi,rel):.3f}')
