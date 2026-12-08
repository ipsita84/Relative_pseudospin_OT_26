"""J = 2, 3 (multi-Weyl pair with the relative spin structure Xi): data and figures of exact_spinstructure.tex in one code.

Usage:
  python make_figs_mwsm.py plot [outdir]           fig_mw_mag, fig_mw_rc, fig_mw_zero, fig_mw_angle, fig_mw_rcangle   (reads ; default outdir = figures)
  python make_figs_mwsm.py data                    -> mwspin.npz (magnetoconductivity, zero-field factor, tilt dependence) and mwangle.npz (field at an angle)
  python make_figs_mwsm.py crit J cfg [seconds]    r_c versus psi, cfg = un, opB, eqB   -> crit_mwspin_J{J}_{cfg}.json     (resumes, stops after the time budget)
  python make_figs_mwsm.py psi0 J cfg              recomputes the psi = 0 point with L = 14 and root tolerance 1e-3, so that it coincides with the companion table
  python make_figs_mwsm.py angle J cfg [seconds]   r_c versus the angle ups, cfg = un, opp, eq -> crit_mwangle_J{J}.json or crit_mwangle_{cfg}_J{J}.json (resumes)
  python make_figs_mwsm.py step J cfg              recomputes the roots below 0.2 of the angle scan with the alpha step halved -> crit_mwangle_step_{cfg}_J{J}.json (resumes)
fig_mw_rcangle uses the angle scans of "angle" (and "step") when crit_mwangle*.json exist, and otherwise the stored values of fallback_rcangle.json (read off the earlier figure).
Settings: mu tau_0 = 15, alpha = B/2, L = 12, r_beta^2 = 0.25 (r_beta = 1 in the right panel of fig_mw_mag), tilts +-0.4 v_z along the node axis, Richardson steps 0.0025 and 0.005.
Critical ratio r_c = beta_inter / beta_intra: sign change of the alpha^2 coefficient of the B-even delta sigma_par (E || B).
Xi = I - 2 n n^T with n = (sin psi, 0, cos psi) (model b), Xi = -I (model a); B = B (sin ups, 0, cos ups) for the angle runs, B = B z otherwise.
Natural units: hbar = c = k_B = 1, with the elementary charge e retained (B in the codes stands for e B).
"""
from paths import datafile, FIGDIR
import sys, os, json, time
import numpy as np
from scipy.optimize import brentq
import figstyle as fs
import wsm_tilt_exact as tl
from mwsm_spin_exact import solve_mw_spin, Xi_n

MT, A, TILT = 15.0, 0.0025, 0.4
Bz, I3 = np.array([0, 0, 1.]), np.eye(3)
PSIS_SPIN = [0, 10, 20, 35, 50, 70, 90]          # J = 2 with t_+ = -t_-: also 75, 80, 85, 88, 89 (no sign change at 90); GRID = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2]
PSIS_ANG, UPS_ANG = [0, 45, 90], [0, 30, 60, 90]
TILTS_SPIN = {'un': (0.0, 0.0), 'opB': (TILT, -TILT), 'eqB': (TILT, TILT)}
TILTS_ANG = {'un': (0.0, 0.0), 'opp': (0.4, -0.4), 'eq': (0.4, 0.4)}


# ---------------------------------------------------------------- data: magnetoconductivity, zero field, tilt, angle
def data_spin():
    g = tl.build_grid(L=12); AL = np.linspace(0, 0.05, 21); out = dict(alpha=AL)

    def mag(J, Vr, Xi, rta=False):                       # untilted: delta sigma_par is even in B, only alpha >= 0 is computed
        s0 = solve_mw_spin(1e-9, MT, Vr, J, Bz, Xi, g=g, rta=rta)[2, 2]
        return np.array([solve_mw_spin(2 * a + 1e-12, MT, Vr, J, Bz, Xi, g=g, rta=rta)[2, 2] / s0 - 1 for a in AL])
    for J in (2, 3):
        out[f'a_J{J}'] = mag(J, 0.25, -I3)
        for psi in (0, 45, 90): out[f'b{psi}_J{J}'] = mag(J, 0.25, Xi_n(psi))
    out['eq_a'] = mag(2, 1.0, -I3); out['eq_rta'] = mag(2, 1.0, -I3, rta=True); out['eq_b90'] = mag(2, 1.0, Xi_n(90))
    PS = np.linspace(0, 90, 10); out['psi'] = PS                         # zero-field sigma_zz / sigma_zz^RTA versus psi
    for J in (2, 3):
        r = solve_mw_spin(1e-9, MT, 0.25, J, Bz, I3, g=g, rta=True)[2, 2]
        out[f'zero_J{J}'] = np.array([solve_mw_spin(1e-9, MT, 0.25, J, Bz, Xi_n(p), g=g)[2, 2] / r for p in PS])
    TT = np.linspace(0, 0.4, 9); out['t'] = TT                           # tilt dependence, J = 2, psi = pi/2
    r = solve_mw_spin(1e-9, MT, 0.25, 2, Bz, I3, g=g, rta=True)[2, 2]
    for rel, tag in ((-1, 'op'), (1, 'eq')):
        out[f'tilt_{tag}'] = np.array([solve_mw_spin(1e-9, MT, 0.25, 2, Bz, Xi_n(90), g=g, tilt=(t, rel * t))[2, 2] / r for t in TT])
    np.savez(datafile('mwspin.npz'), **out)


def data_angle():
    g = tl.build_grid(L=12)

    def par(J, alpha, ups, Xi, sgn=1):
        u = np.radians(ups); b = np.array([np.sin(u), 0, np.cos(u)])
        return b @ solve_mw_spin(sgn * 2 * max(alpha, 1e-9), MT, 0.25, J, b, Xi, g=g) @ b

    def dpar(J, alpha, ups, Xi):                         # B-even part, normalised to the zero-field value
        return 0.5 * (par(J, alpha, ups, Xi, 1) + par(J, alpha, ups, Xi, -1)) / par(J, 0, ups, Xi) - 1
    out = {}; AL = np.linspace(0, 0.05, 11); out['alpha'] = AL
    for ups in (0, 30, 60, 90): out[f'mag_u{ups}'] = np.array([dpar(2, a, ups, Xi_n(90)) for a in AL])
    US = np.array([0., 15, 30, 45, 60, 75, 90]); out['ups'] = US
    models = {'a': -I3, 'b0': Xi_n(0), 'b45': Xi_n(45), 'b90': Xi_n(90)}
    for J in (2, 3):
        for k, Xi in models.items(): out[f'ang_{k}_J{J}'] = np.array([dpar(J, 0.05, u, Xi) for u in US])
    np.savez(datafile('mwangle.npz'), **out)


def data():
    pass; data_spin(); data_angle(); print('data done')


# ---------------------------------------------------------------- critical ratios
def c2_root(lon, step, xtol):
    """Roots of the alpha^2 coefficient (Richardson with steps step and 2 step) over GRID; lon(alpha, sign, r) is the longitudinal response."""
    def c2(r):
        z0 = lon(0, 1, r); d = lambda a: 0.5 * (lon(a, 1, r) + lon(a, -1, r)) / z0 - 1
        return (16 * d(step) - d(2 * step)) / (12 * step**2)
    vals = [c2(r) for r in GRID]; roots = []
    for i in range(len(GRID) - 1):
        if vals[i] * vals[i + 1] < 0: roots.append(brentq(c2, GRID[i], GRID[i + 1], xtol=xtol))
    return vals, roots, c2


def crit_spin_record(J, cfg, psi, g, xtol=3e-3):
    Xi = Xi_n(psi); t = TILTS_SPIN[cfg]

    def lon(al, sgn, r):
        return solve_mw_spin(sgn * 2 * max(al, 1e-9), MT, r**2, J, Bz, Xi, g=g, tilt=t)[2, 2]
    if cfg == 'un':                                       # untilted: B-even exactly, one sign suffices
        def c2(r):
            z0 = lon(0, 1, r); d = lambda a: lon(a, 1, r) / z0 - 1
            return (16 * d(A) - d(2 * A)) / (12 * A**2)
        vals = [c2(r) for r in GRID]; roots = []
        for i in range(len(GRID) - 1):
            if vals[i] * vals[i + 1] < 0: roots.append(brentq(c2, GRID[i], GRID[i + 1], xtol=xtol))
    else:
        vals, roots, _ = c2_root(lon, A, xtol)
    return dict(J=J, cfg=cfg, psi=psi, grid=GRID, c2=vals, roots=roots)


def crit(J, cfg, budget=250.0):
    fn = datafile(f'crit_mwspin_J{J}_{cfg}.json'); out = json.load(open(fn)) if os.path.exists(fn) else []
    done = {r['psi'] for r in out}; g = tl.build_grid(L=12); t0 = time.time()
    for psi in PSIS_SPIN + ([75, 80, 85, 88, 89] if (J, cfg) == (2, 'opB') else []):     # extra angles: steep rise of r_c before pi/2
        if psi in done: continue
        if time.time() - t0 > budget: print('budget reached'); break
        rec = crit_spin_record(J, cfg, psi, g); out.append(rec); print(J, cfg, psi, rec['roots'], round(time.time() - t0), flush=True)
        json.dump(sorted(out, key=lambda r: r['psi']), open(fn, 'w'))


def psi0(J, cfg):
    rec = crit_spin_record(J, cfg, 0, tl.build_grid(L=14), xtol=1e-3); fn = datafile(f'crit_mwspin_J{J}_{cfg}.json')
    out = [r for r in json.load(open(fn)) if r['psi'] != 0] + [rec]; json.dump(sorted(out, key=lambda r: r['psi']), open(fn, 'w')); print(J, cfg, rec['roots'])


def angle_lon(J, psi, ups, g, tilt):
    Xi = Xi_n(psi); u = np.radians(ups); b = np.array([np.sin(u), 0, np.cos(u)])
    return lambda al, sgn, r: b @ solve_mw_spin(sgn * 2 * max(al, 1e-9), MT, r**2, J, b, Xi, g=g, tilt=tilt) @ b


def angle_file(J, cfg):
    return datafile(f'crit_mwangle_J{J}.json') if cfg == 'un' else datafile(f'crit_mwangle_{cfg}_J{J}.json')


def angle(J, cfg, budget=1e9):
    fn = angle_file(J, cfg); out = json.load(open(fn)) if os.path.exists(fn) else []
    done = {(r['psi'], r['ups']) for r in out}; g = tl.build_grid(L=12); t0 = time.time()
    for ups in UPS_ANG:
        for psi in PSIS_ANG:
            if (psi, ups) in done: continue
            if time.time() - t0 > budget: print('budget reached'); return
            vals, roots, _ = c2_root(angle_lon(J, psi, ups, g, TILTS_ANG[cfg]), A, 3e-3)
            rec = dict(J=J, psi=psi, ups=ups, grid=GRID, c2=vals, roots=roots, cfg=cfg); out.append(rec)
            print(J, psi, ups, roots, round(time.time() - t0), flush=True); json.dump(out, open(fn, 'w'))


def step(J, cfg):
    fn = datafile(f'crit_mwangle_step_{cfg}_J{J}.json'); res = json.load(open(fn)) if os.path.exists(fn) else []
    done = {(r['psi'], r['ups']) for r in res}; g = tl.build_grid(L=12); A2 = A / 2
    for rec in json.load(open(angle_file(J, cfg))):
        if not rec['roots'] or rec['roots'][0] >= 0.2 or (rec['psi'], rec['ups']) in done: continue
        lon = angle_lon(J, rec['psi'], rec['ups'], g, TILTS_ANG[cfg])

        def c2(r):
            z0 = lon(0, 1, r); d = lambda a: 0.5 * (lon(a, 1, r) + lon(a, -1, r)) / z0 - 1
            return (16 * d(A2) - d(2 * A2)) / (12 * A2**2)
        r0 = rec['roots'][0]; root = None
        for f in (2.0, 3.0):
            lo, hi = r0 / f, r0 * f
            if c2(lo) * c2(hi) < 0: root = brentq(c2, lo, hi, xtol=5e-4); break
        res.append(dict(J=J, cfg=cfg, psi=rec['psi'], ups=rec['ups'], root_scan=r0, root_refined=root)); print(res[-1], flush=True)
        json.dump(res, open(fn, 'w'))


# ---------------------------------------------------------------- figures
def fig_mag(out):
    d = np.load(datafile('mwspin.npz')); al = np.concatenate([-d['alpha'][:0:-1], d['alpha']]); sym = lambda y: np.concatenate([y[:0:-1], y])
    fig, ax = fs.new_fig()
    fs.curve(ax[0], al, sym(d['a_J2']), fs.NAVY, label=r'model $a$')
    fs.curve(ax[0], al, sym(d['b0_J2']), fs.GOLD, '--', label=r'model $b$, $\psi=0$')
    fs.curve(ax[0], al, sym(d['b45_J2']), fs.CRIM, label=r'model $b$, $\psi=\pi/4$')
    fs.curve(ax[0], al, sym(d['b90_J2']), fs.TEAL, label=r'model $b$, $\psi=\pi/2$')
    fs.curve(ax[1], al, sym(d['eq_a']), fs.NAVY, label=r'model $a$')
    fs.curve(ax[1], al, sym(d['eq_rta']), fs.GOLD, '--', label=r'RTA, model $a$')
    fs.curve(ax[1], al, sym(d['eq_b90']), fs.CRIM, label=r'model $b$, $\psi=\pi/2$')
    fs.curve(ax[1], al, sym(d['eq_rta_b90']), fs.SKY, '--', label=r'RTA, $\psi=\pi/2$')
    for k in range(2): fs.labels(ax[k], r'$\alpha_B$', r'$\delta\sigma_\parallel$'); fs.legend(ax[k])
    fs.save(fig, f'{out}/fig_mw_mag.png')


def fig_rc(out):
    cols = {'un': (fs.NAVY, '-', 'untilted'), 'opB': (fs.CRIM, '-', r'$\boldsymbol{t}_+=-\boldsymbol{t}_-$'), 'eqB': (fs.TEAL, '--', r'$\boldsymbol{t}_\pm=\boldsymbol{t}$')}
    fig, ax = fs.new_fig()
    SEC = {(r['J'], r['cfg'], r['psi']): r['roots'] for r in json.load(open(datafile('sector_roots.json')))}
    for k, J in enumerate((2, 3)):
        top = 0.0
        for cfg, (c, ls, lab) in cols.items():
            D = [dict(r, roots=SEC.get((J, cfg, r['psi']), r['roots'])) for r in json.load(open(datafile(f'crit_mwspin_J{J}_{cfg}.json')))]   # step-free at psi = 0, 90
            D = [r for r in D if r['roots']]
            fs.points(ax[k], np.radians([r['psi'] for r in D]), [r['roots'][0] for r in D], c, ls, lab)
            if D[-1]['psi'] == 90: top = max(top, D[-1]['roots'][0])
        # the axis ends just above the curves that reach psi = pi/2; a curve without a sign change at pi/2 rises steeply and leaves the frame at the top
        fs.labels(ax[k], r'$\psi$', r'$r_c$'); ax[k].set_ylim(0, 1.07 * top); fs.psi_axis(ax[k]); fs.legend(ax[k])
    fs.save(fig, f'{out}/fig_mw_rc.png')


def fig_zero(out):
    d = np.load(datafile('mwspin.npz')); w = 0.2                              # w = varpi of the tex
    F = lambda J, psi: (J+2)*(J+1+2*w*np.sin(psi)**2)/(2*(J+1+2*w+w*(J+2)*(J-1)*np.cos(psi)**2))
    zJ = lambda J, rel: (J+2)*(8*J*w*w-10*J*w+4*w-J-6)/(2*(3*J+2)) if rel == -1 else -(J+2)*(J+6)/(2*(3*J+2))
    ps = np.radians(d['psi']); pf = np.linspace(0, np.pi / 2, 100); t = d['t']
    fig, ax = fs.new_fig()
    fs.curve(ax[0], ps, d['zero_J2'], fs.NAVY, label=r'numerical, $J=2$'); fs.curve(ax[0], pf, F(2, pf), fs.GOLD, '--', label=r'analytic, $J=2$')
    fs.curve(ax[0], ps, d['zero_J3'], fs.CRIM, label=r'numerical, $J=3$'); fs.curve(ax[0], pf, F(3, pf), fs.SKY, '--', label=r'analytic, $J=3$')
    fs.labels(ax[0], r'$\psi$', r'$\sigma_{zz}/\sigma_{zz}^{\rm RTA}$'); fs.psi_axis(ax[0])
    fs.curve(ax[1], t, d['tilt_op'], fs.NAVY, label=r'numerical, $\boldsymbol{t}_+=-\boldsymbol{t}_-$'); fs.curve(ax[1], t, F(2, np.pi/2) + zJ(2, -1) * t**2, fs.GOLD, '--', label=r'second order, $\boldsymbol{t}_+=-\boldsymbol{t}_-$')
    fs.curve(ax[1], t, d['tilt_eq'], fs.CRIM, label=r'numerical, $\boldsymbol{t}_\pm=\boldsymbol{t}$'); fs.curve(ax[1], t, F(2, np.pi/2) + zJ(2, 1) * t**2, fs.SKY, '--', label=r'second order, $\boldsymbol{t}_\pm=\boldsymbol{t}$')
    fs.labels(ax[1], r'$\bar t$', r'$\sigma_{zz}/\sigma_{zz}^{\rm RTA}$'); ax[1].set_xlim(0, t[-1])
    fs.legend(ax[0]); fs.legend(ax[1])
    fs.save(fig, f'{out}/fig_mw_zero.png')


def fig_angle(out):
    d = np.load(datafile('mwangle.npz')); al = np.concatenate([-d['alpha'][:0:-1], d['alpha']]); sym = lambda y: np.concatenate([y[:0:-1], y]); us = np.radians(d['ups'])
    fig, ax = fs.new_fig()
    for u, c, lab in ((0, fs.NAVY, r'$\upsilon=0$'), (30, fs.CRIM, r'$\upsilon=\pi/6$'), (60, fs.TEAL, r'$\upsilon=\pi/3$'), (90, fs.PURP, r'$\upsilon=\pi/2$')):
        fs.curve(ax[0], al, sym(d[f'mag_u{u}']), c, label=lab)
    fs.curve(ax[1], us, d['ang_a_J2'], fs.NAVY, label=r'model $a$'); fs.curve(ax[1], us, d['ang_b0_J2'], fs.GOLD, '--', label=r'$\psi=0$')
    fs.curve(ax[1], us, d['ang_b45_J2'], fs.CRIM, label=r'$\psi=\pi/4$'); fs.curve(ax[1], us, d['ang_b90_J2'], fs.TEAL, label=r'$\psi=\pi/2$')
    fs.labels(ax[0], r'$\alpha_B$', r'$\delta\sigma_\parallel$'); fs.labels(ax[1], r'$\upsilon$', r'$\delta\sigma_\parallel$'); fs.ups_axis(ax[1])
    fs.legend(ax[0]); fs.legend(ax[1])
    fs.save(fig, f'{out}/fig_mw_angle.png')


def rc_angle_roots(J, cfg):
    """r_c versus ups for each psi; the roots refined with the halved step replace the scan roots where available."""
    if not os.path.exists(angle_file(J, cfg)):            # scan not run here: values read off the earlier figure (fallback_rcangle.json, accuracy about 1 per cent)
        F = json.load(open(datafile('fallback_rcangle.json')))[f'J{J}_{cfg}']
        return [dict(psi=int(p), ups=u, roots=[v]) for p, vv in F.items() for u, v in zip(UPS_ANG, vv) if v is not None]
    R = json.load(open(angle_file(J, cfg)))
    for x in R:                                            # rc_angle_scan.py: roots below 0.2 recomputed with the halved step
        if x.get('root_half'): x['roots'] = [x['root_half']]
    SEC = {(r['psi'], 0): r['roots'] for r in json.load(open(datafile('sector_roots.json'))) if r['J'] == J and r['cfg'] == {'un': 'un', 'opp': 'opB', 'eq': 'eqB'}[cfg]}
    for x in R:                                            # ups = 0, psi = 0 and 90: step-free values of the closed sectors
        if (x['psi'], x['ups']) in SEC: x['roots'] = SEC[(x['psi'], x['ups'])]
    try: ST = {(x['psi'], x['ups']): x['root_refined'] for x in json.load(open(datafile(f'crit_mwangle_step_{cfg}_J{J}.json'))) if x['root_refined']}
    except FileNotFoundError: ST = {}
    for x in R:
        if x['roots'] and (x['psi'], x['ups']) in ST: x['roots'] = [ST[(x['psi'], x['ups'])]]
    return R


GAPRC, LEGRC = 2.5, 18                                                  # fig_mw_rcangle: narrower gap between panels, larger legend text


def fig_rcangle(out):
    cols = {0: (fs.GOLD, '--', r'$\psi=0$'), 45: (fs.CRIM, '-', r'$\psi=\pi/4$'), 90: (fs.TEAL, '-', r'$\psi=\pi/2$')}
    fig, ax = fs.new_fig(2, 3, gap=GAPRC)                                           # rows J = 2, 3; columns untilted, t_+ = -t_-, t_+ = t_-
    for r, J in enumerate((2, 3)):
        for c, cfg in enumerate(('un', 'opp', 'eq')):
            a = ax[3 * r + c]; R = rc_angle_roots(J, cfg)
            for psi, (col, ls, lab) in cols.items():
                D = sorted([x for x in R if x['psi'] == psi and x['roots']], key=lambda x: x['ups'])
                fs.points(a, np.radians([x['ups'] for x in D]), [x['roots'][0] for x in D], col, ls, lab)
            a.set_yscale('log'); a.set_ylim(0.06, 2.0); a.set_yticks([0.1, 0.2, 0.5, 1.0, 2.0]); a.set_yticklabels(['0.1', '0.2', '0.5', '1', '2']); a.minorticks_off()
            fs.labels(a, r'$\upsilon$', r'$r_c$'); fs.ups_axis(a)
    fs.legend(ax[4], size=LEGRC)                                                    # one shared legend, centred below the bottom row
    fs.save(fig, f'{out}/fig_mw_rcangle.png', gap=GAPRC)


def plot(out):
    fig_mag(out); fig_rc(out); fig_zero(out); fig_angle(out); fig_rcangle(out); print('figures written to', out)


if __name__ == '__main__':
    a = sys.argv[1:]
    cmd = a[0] if a else 'plot'
    if cmd == 'plot': plot(a[1] if len(a) > 1 else FIGDIR)
    elif cmd == 'data': data()
    elif cmd == 'crit': crit(int(a[1]), a[2], float(a[3]) if len(a) > 3 else 250.0)
    elif cmd == 'psi0': psi0(int(a[1]), a[2])
    elif cmd == 'angle': angle(int(a[1]), a[2], float(a[3]) if len(a) > 3 else 1e9)
    elif cmd == 'step': step(int(a[1]), a[2])
    else: sys.exit(__doc__)
