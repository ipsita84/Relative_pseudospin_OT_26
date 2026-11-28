import numpy as np, time
import wsm_tilt_exact as tl
from wsm_spin_exact import solve_spin, Xi_model
g = tl.build_grid(L=12); MT = 15.0; z = np.zeros(3); Bz = np.array([0, 0, 1.])
r = 0.7; Vi, Vn = tl.Vscat(MT, r**2); V = [[Vi, Vn], [Vn, Vi]]
for B in (0.0, 0.2):
    t0 = time.time()
    old, _ = tl.solve_tilt(max(B, 1e-9), MT, V, [1, -1], [z, z], Bz, g=g)
    a = solve_spin(max(B, 1e-9), MT, V, [1, -1], [z, z], [np.eye(3), Xi_model('a')], Bz, g=g)
    b0 = solve_spin(max(B, 1e-9), MT, V, [1, -1], [z, z], [np.eye(3), Xi_model('b', [0, 0, 1])], Bz, g=g)
    b1 = solve_spin(max(B, 1e-9), MT, V, [1, -1], [z, z], [np.eye(3), Xi_model('b', [1, 0, 0])], Bz, g=g)
    print('B', B, 'model a vs old solver max diff', np.abs(a - old).max(), 'time', round(time.time() - t0, 1))
    print(' sig_zz  a, b(n||B), b(n perp B):', a[2, 2], b0[2, 2], b1[2, 2])
    print(' sig_xx  a, b(n||B), b(n perp B):', a[0, 0], b0[0, 0], b1[0, 0])
