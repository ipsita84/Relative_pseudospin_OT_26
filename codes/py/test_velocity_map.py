"""Checks the exact rescaling sigma(B; V, t) = V sigma_bar(B_bar; V^-1 t) V / det V, B_bar = det V V^-1 B, against the independent
anisotropic-velocity solver mwsm_exact (J = 1, v_perp = 2 v_z).  Run from this folder: python test_velocity_map.py"""
import numpy as np
try:
    import mwsm_exact as mw                 # sympy version
except ImportError:
    import mwsm_exact_numpy as mw           # numpy version, identical output
mw.A_ = 2.0; mw.V_ = 1.0; mw._cache.clear()
import wsm_tilt_exact as tl
from wsm_spin_exact import solve_spin
g = tl.build_grid(L=12); T = 15.0; r = 0.5; Vr = r**2; z = np.zeros(3)
Vi, Vn = tl.Vscat(T, Vr); Vm = [[Vi, Vn], [Vn, Vi]]
a, vz = 2.0, 1.0; detV = a*a*vz; V = np.diag([a, a, vz])
for bdir in ([0, 0, 1.], [1., 0, 0], [1, 0, 1.]):
    bd = np.array(bdir)/np.linalg.norm(bdir)
    for B in (0.06, 0.1):
        sa, _ = mw.solve_mw(B, T, Vr, 1, bd, g=g, ah=False); s0, _ = mw.solve_mw(1e-9, T, Vr, 1, bd, g=g, ah=False)
        Bbar = detV*np.linalg.solve(V, B*bd); bb = Bbar/np.linalg.norm(Bbar)
        sb = solve_spin(np.linalg.norm(Bbar), T, Vm, [1, -1], [z, z], [np.eye(3), -np.eye(3)], bb, g=g)
        sb0 = solve_spin(1e-9, T, Vm, [1, -1], [z, z], [np.eye(3), -np.eye(3)], bb, g=g)
        pred = (V@sb@V)/detV*(T/(3*np.pi**2)); pred0 = (V@sb0@V)/detV*(T/(3*np.pi**2))
        print(bdir, B, 'relative deviation of the field-dependent part: %.1e' % (np.abs((sa-s0)-(pred-pred0)).max()/np.abs(sa-s0).max()))
