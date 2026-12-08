"""J = 1 (Weyl pair with the relative spin structure Xi): data and figures of exact_spinstructure.tex in one code.

Usage:  python make_figs_wsm.py [data] [crit [un opB eqB opn]] [plot] [outdir]       (default: plot, outdir = figures)
  data   magnetoconductivity and tilt dependence                  -> spin_mag.npz, spin_tilt.npz
  crit   critical ratio r_c versus psi for the configurations      -> crit_spin_{cfg}.json (resumes an interrupted scan)
  plot   fig_spin_mag.png, fig_spin_tilt.png, fig_spin_rc.png      (reads the data files of this folder)
Settings: mu tau_0 = 15, alpha = B/2, |alpha| <= 0.05, r_beta = 1/2 (1 in the right panel of fig_spin_mag), tilt magnitude 0.4 v in crit, L = 12 (untilted) and 14 (tilted).
Critical ratio: sign change of the alpha^2 coefficient of the B-even delta sigma_par (E || B || z), Richardson steps alpha = 0.0025 and 0.005.
Configurations: un untilted, opB and eqB opposite and equal tilts along B, opn opposite tilts along n = (sin psi, 0, cos psi).
Natural units: hbar = c = k_B = 1, with the elementary charge e retained; the response is in units of sigma_0 = e^2 mu^2 tau_0 / (3 pi^2 v).
"""
from paths import datafile, FIGDIR
import sys, os, json
import numpy as np
from scipy.optimize import brentq
import figstyle as fs
import wsm_tilt_exact as tl
from wsm_spin_exact import solve_spin, Xi_model

MT, A, TILT = 15.0, 0.0025, 0.4
Bz, z, I3 = np.array([0, 0, 1.]), np.zeros(3), np.eye(3)
PSIS = [0, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 85, 88, 90]
PSIS_EXTRA = {'un': [88.2, 88.3, 88.33, 88.34, 88.345, 88.347, 88.5, 88.75, 89, 89.5], 'eqB': [88.5, 88.6, 88.63, 88.75, 89, 89.5], 'opB': [86, 87, 87.5, 87.75]}   # approach to psi*
GRID = [0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8]
CFGS = ('un', 'opB', 'eqB', 'opn')


def Vm(r):
    Vi, Vn = tl.Vscat(MT, r**2)
    return [[Vi, Vn], [Vn, Vi]]


# ---------------------------------------------------------------- data
def data():
    pass
    # magnetoconductivity, untilted, signed alpha = B/2
    g = tl.build_grid(L=12); AL = np.linspace(-0.05, 0.05, 41)

    def sweep(r, Xi, comp, rta=False):
        s0 = solve_spin(1e-9, MT, Vm(r), [1, -1], [z, z], [I3, Xi], Bz, g=g, rta=rta)[comp]
        return np.array([solve_spin(2 * abs(a) + 1e-12, MT, Vm(r), [1, -1], [z, z], [I3, Xi], np.sign(a) * Bz if a != 0 else Bz, g=g, rta=rta)[comp] / s0 - 1 for a in AL])
    Xa = -I3; Xb = {psi: Xi_model('b', [np.sin(np.radians(psi)), 0, np.cos(np.radians(psi))]) for psi in (0, 45, 90)}
    out = dict(alpha=AL)
    out['long_a'] = sweep(0.5, Xa, (2, 2))
    for psi in (0, 45, 90): out[f'long_b{psi}'] = sweep(0.5, Xb[psi], (2, 2))
    out['perp_a'] = sweep(1.0, Xa, (0, 0)); out['perp_rta'] = sweep(1.0, Xa, (0, 0), rta=True); out['perp_b'] = sweep(1.0, Xb[0], (0, 0))
    np.savez(datafile('spin_mag.npz'), **out)
    # zero-field anisotropy versus tilt: sigma_nn / sigma_yy, n = z, tilts along n or along x, opposite or equal
    g14 = tl.build_grid(L=14); r = 0.5; p = r**2 / (1 + r**2); Xi = Xi_model('b', [0, 0, 1]); T = np.linspace(0, 0.6, 13)
    res = dict(t=T, p=p)
    for rel, tag in ((-1, 'op'), (1, 'eq')):
        for ax, tv in (('n', np.array([0, 0, 1.])), ('x', np.array([1., 0, 0]))):
            R = []
            for t in T:
                s = solve_spin(1e-9, MT, Vm(r), [1, -1], [t * tv, rel * t * tv], [I3, Xi], Bz, g=g14)
                R.append(s[2, 2] / s[1, 1])
            res[f'{tag}_{ax}'] = np.array(R)
    np.savez(datafile('spin_tilt.npz'), **res)
    print('data done')


def crit_record(cfg, psi_deg, g):
    p = np.radians(psi_deg); n = np.array([np.sin(p), 0, np.cos(p)]); Xi = Xi_model('b', n)
    t = {'un': (z, z), 'opB': (TILT * Bz, -TILT * Bz), 'eqB': (TILT * Bz, TILT * Bz), 'opn': (TILT * n, -TILT * n)}[cfg]

    def lon(al, sgn, r):
        return solve_spin(sgn * 2 * max(al, 1e-9), MT, Vm(r), [1, -1], list(t), [I3, Xi], Bz, g=g)[2, 2]

    def c2(r):
        z0 = lon(0, 1, r); d = lambda a: 0.5 * (lon(a, 1, r) + lon(a, -1, r)) / z0 - 1
        return (16 * d(A) - d(2 * A)) / (12 * A**2)
    vals = [c2(r) for r in GRID]; roots = []
    for i in range(len(GRID) - 1):
        if vals[i] * vals[i + 1] < 0: roots.append(brentq(c2, GRID[i], GRID[i + 1], xtol=1e-3))
    return dict(cfg=cfg, psi=psi_deg, grid=GRID, c2=vals, roots=roots)


def crit(cfgs):
    for cfg in cfgs:
        g = tl.build_grid(L=12 if cfg == 'un' else 14); fn = datafile(f'crit_spin_{cfg}.json')
        out = json.load(open(fn)) if os.path.exists(fn) else []
        done = {r['psi'] for r in out}
        for psi in PSIS + PSIS_EXTRA.get(cfg, []):
            if psi in done: continue
            rec = crit_record(cfg, psi, g); out.append(rec); print(cfg, psi, rec['roots'], flush=True)
            json.dump(sorted(out, key=lambda r: r['psi']), open(fn, 'w'))


# ---------------------------------------------------------------- figures
def fig_mag(out):
    d = np.load(datafile('spin_mag.npz')); al = d['alpha']
    fig, ax = fs.new_fig()
    fs.curve(ax[0], al, d['long_a'], fs.NAVY, label=r'model $a$')
    fs.curve(ax[0], al, d['long_b0'], fs.GOLD, '--', label=r'model $b$, $\psi=0$')
    fs.curve(ax[0], al, d['long_b45'], fs.CRIM, label=r'model $b$, $\psi=\pi/4$')
    fs.curve(ax[0], al, d['long_b90'], fs.TEAL, label=r'model $b$, $\psi=\pi/2$')
    fs.curve(ax[1], al, d['perp_a'], fs.NAVY, label=r'model $a$')
    fs.curve(ax[1], al, d['perp_rta'], fs.GOLD, '--', label='RTA')
    fs.curve(ax[1], al, d['perp_b'], fs.CRIM, label=r'model $b$')
    fs.labels(ax[0], r'$\alpha_B$', r'$\delta\sigma_\parallel$'); fs.labels(ax[1], r'$\alpha_B$', r'$\delta\sigma_\perp$')
    fs.legend(ax[0]); fs.legend(ax[1])
    fs.save(fig, f'{out}/fig_spin_mag.png')


def tensor(tt, rel, ax, p):
    """Second-order result of the tilt expansion for the zero-field conductivity tensor (coefficient table of the tex)."""
    tv = np.array([0, 0, 1.]) if ax == 'n' else np.array([1., 0, 0]); n = np.array([0, 0, 1.]); u2 = tt * tt; u = tt * tv; nu = n @ u
    c = {-1: [9*(p-1)*(2*p+3)/10, 3*(2*p**2-9*p+2)/10, -9*p*(2*p+1)/10, -3*p*(p-1)*(2*p-5)/(10*(p+1)), -9*p*(p-1)*(p+2)*(2*p+3)/(10*(p+1)**2), 3*p*(4*p+5)*(p**2+2)/(5*(p+1)**2)],
         1: [-27/10, 3/5, 9*p*(2*p+1)/10, -27*p/(10*(p+1)), 27*p*(p+2)/(10*(p+1)**2), -9*p**2*(2*p**2+5*p-4)/(10*(p+1)**2)]}[rel]
    s = 1.5 * (I3 - p / (1 + p) * np.outer(n, n))
    return s + c[0]*u2*I3 + c[1]*np.outer(u, u) + c[2]*nu**2*I3 + c[3]*nu*(np.outer(n, u)+np.outer(u, n)) + c[4]*u2*np.outer(n, n) + c[5]*nu**2*np.outer(n, n)


def fig_tilt(out):
    d = np.load(datafile('spin_tilt.npz')); m = d['t'] <= 0.4 + 1e-9; t = d['t'][m]; p = float(d['p'])
    fig, ax = fs.new_fig()
    for k, (rel, tag) in enumerate(((-1, 'op'), (1, 'eq'))):
        ratio = lambda a: [tensor(x, rel, a, p)[2, 2] / tensor(x, rel, a, p)[1, 1] for x in t]
        fs.curve(ax[k], t, d[f'{tag}_n'][m], fs.NAVY, label=r'numerical, $\boldsymbol{t}\parallel\hat{\boldsymbol{n}}$')
        fs.curve(ax[k], t, ratio('n'), fs.GOLD, '--', label=r'second order, $\boldsymbol{t}\parallel\hat{\boldsymbol{n}}$')
        fs.curve(ax[k], t, d[f'{tag}_x'][m], fs.CRIM, label=r'numerical, $\boldsymbol{t}\parallel\hat{\boldsymbol{x}}$')
        fs.curve(ax[k], t, ratio('x'), fs.SKY, '--', label=r'second order, $\boldsymbol{t}\parallel\hat{\boldsymbol{x}}$')
        fs.labels(ax[k], r'$t/v$', r'$\sigma_{nn}/\sigma_{yy}$'); ax[k].set_xlim(0, t[-1]); fs.legend(ax[k])
    fs.save(fig, f'{out}/fig_spin_tilt.png')


def fig_rc(out):
    cols = {'un': (fs.NAVY, '-', 'untilted'), 'opB': (fs.CRIM, '-', r'$\boldsymbol{t}_+=-\boldsymbol{t}_-\parallel\boldsymbol{B}$'),
            'eqB': (fs.TEAL, '--', r'$\boldsymbol{t}_\pm=\boldsymbol{t}\parallel\boldsymbol{B}$'), 'opn': (fs.PURP, '-', r'$\boldsymbol{t}_+=-\boldsymbol{t}_-\parallel\hat{\boldsymbol{n}}$')}
    fig, ax = fs.new_fig(1, 1)
    SEC = {(r['cfg'], r['psi']): r['roots'] for r in json.load(open(datafile('sector_roots.json'))) if r['J'] == 1 and r['roots']}
    FOLD = json.load(open(datafile('fold_psi_J1.json')))     # fold_psi_J1.py: behaviour of r_c near pi/2
    if ('opB', 0) in SEC: SEC[('opn', 0)] = SEC[('opB', 0)]            # at psi = 0, n || B and the opn configuration is that of opB
    for cfg, (c, ls, lab) in cols.items():
        f = datafile(f'crit_spin_{cfg}.json')
        if not os.path.exists(f): continue
        D = [r for r in json.load(open(f)) if r['roots']]
        D = [dict(r, roots=SEC.get((cfg, r['psi']), r['roots'])) for r in D]     # step-free sector values at psi = 0 (and 90 when present)
        if len(D) < 2: continue
        x = [np.radians(float(r['psi'])) for r in D]; y = [r['roots'][0] for r in D]
        if cfg in ('eqB', 'opB'):                          # r_c diverges at psi*: the curve leaves the frame there
            ax[0].plot([x[-1], np.radians(FOLD[cfg]['psi_star'])], [y[-1], 1e3], color=c, ls=ls)
        if cfg == 'un':                                    # no divergence: the lower branch of roots ends at the fold psi**, where it
            F = FOLD['un']                                 # joins the upper branch, which leaves the frame at psi*
            lo = [p for p in F['lower'] if p[0] > D[-1]['psi']]; up = sorted(F['upper'], key=lambda p: -p[0])
            bx = [x[-1]] + [np.radians(p[0]) for p in lo] + [np.radians(F['psi_fold'])] + [np.radians(p[0]) for p in up] + [np.radians(F['psi_star'])]
            by = [y[-1]] + [p[1] for p in lo] + [F['r_fold']] + [p[1] for p in up] + [1e3]
            ax[0].plot(bx, by, color=c, ls=ls)
        fs.points(ax[0], x, y, c, ls, lab)                 # eqB overlaps the untilted curve
    top = max(r['roots'][0] for r in json.load(open(datafile('sector_roots.json'))) if r['J'] == 1 and r['roots'])      # largest finite r_c (psi = 0)
    fs.labels(ax[0], r'$\psi$', r'$r_c$'); ax[0].set_ylim(0, 1.07 * top); fs.psi_axis(ax[0]); fs.legend(ax[0])
    fs.save(fig, f'{out}/fig_spin_rc.png')


def plot(out):
    fig_mag(out); fig_tilt(out); fig_rc(out); print('figures written to', out)


if __name__ == '__main__':
    a = sys.argv[1:]; out = next((x for x in a if os.path.isdir(x) or x.endswith('/')), FIGDIR)
    cfgs = [x for x in a if x in CFGS] or list(CFGS)
    cmds = [x for x in a if x in ('data', 'crit', 'plot')] or ['plot']
    if 'data' in cmds: data()
    if 'crit' in cmds: crit(cfgs)
    if 'plot' in cmds: plot(out)
