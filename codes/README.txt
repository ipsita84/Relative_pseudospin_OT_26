Codes and data for exact_spinstructure.tex (revised version)
==============================================================
Layout: py/ scripts, json/ and npz/ computed data, log/ run logs, png/ figures (pkl/ is created by fit.py).
The scripts locate the data through py/paths.py (datafile(name) -> folder of its extension), so they can be run from any directory,
e.g. python py/make_figs_wsm.py plot   (figures go to png/ unless another output folder is given).
Python 3 with numpy, scipy, matplotlib.  sympy is needed only by pert.py, fit.py, fit2.py, fit3.py.
Two versions of the multi-Weyl solver are kept: mwsm_exact.py (sympy, original) and mwsm_exact_numpy.py (numpy, complex-step derivatives,
identical output, checked against the stored data to 1e-9).  mwsm_spin_exact.py imports the sympy version and falls back to the numpy version
when sympy is not installed.

Solvers (Galerkin, numerical)
  wsm_tilt_exact.py     beyond-RTA solver for Weyl nodes with tilts, any directions of E and B (from the companion paper)
  wsm_spin_exact.py     conjugate Weyl pair with a general relative pseudospin structure Xi (node +: R = I, node -: R = Xi, any orthogonal Xi);
                        rta=True: relaxation-time approximation with the full rate of Eq. eqtauXi (dipole term included), Lorentz force kept
  mwsm_exact.py         multi-Weyl solver (J = 2, 3) of the companion paper (sympy)
  mwsm_exact_numpy.py   the same solver without sympy
  mwsm_spin_exact.py    multi-Weyl pair with Xi;  Xi_n(psi, phi_n) = I - 2 n n^T

Independent analytical / semi-analytical codes (new in the revision; they do not use the Galerkin solvers)
  sector_c2.py          closed m = 0 sector (E || B || z, psi = 0 or pi/2) in the variables (|d|, Theta), tanh-sinh quadrature;
                        step-free alpha^2 coefficient c_2 by a contour integral over complex B; compares with crit_*.json
                        -> sector_roots.json, sector_c2.log      (Table tabrcsector, endpoints of fig_spin_rc and fig_mw_rc, Table tabrc at 0 and 90 deg)
  closed_form_c2.py     closed form of c_2 for untilted Weyl nodes (Eq. eqc2closed), checked against sector_c2.py -> closed_form_c2.log
  zero_field_checks.py  checks of Table tabtiltXi (random n and tilt directions), Eq. eqsigVzero, F_J, <w^2>, nu_J, Table tabtiltJ,
                        Eq. eqMJzero, Eqs. eqM0 and eqM0J (all J, all eta_B, eta_O), axial integral of Appendix B -> zero_field_checks.log

Symmetry and convergence checks (new in the revision)
  symmetry_checks.py    relations sigma_ij = e_i e_j sigma_ji (Eq. eqTC2y) for phi_n = 0, 90, 30 deg and untilted / opposite / equal tilts;
                        Onsager relation with eta = 1 and 0; B || z, J = 2 -> symmetry_checks.log
  onsager_scan.py       size of the violations versus B and the cutoff L, eta = 1 and 0 -> onsager_scan.log
  onsager_tilts.py      sigma(n) = sigma(P n) and the Onsager relation for J = 2 with untilted, opposite and equal tilts -> onsager_tilts.log
  rootL.py              critical ratio versus the cutoff L (J = 1, 2, 3) -> rootL_*.log, j3L.log
  psi_star_J1.py        J = 1: angle psi* at which r_c diverges (sign change of c_2 at large r_beta) -> psi_star_J1.json, psi_star_J1.log
  fold_psi_J1.py        J = 1: behaviour of r_c near pi/2 (supersedes psi_star_J1.py for fig_spin_rc).  Tilts along B: c_2 decreases
                        monotonically with r_beta, r_c diverges at psi* (limit at r_beta = 200) and leaves the window r_beta <= 12.8 at psi_win.
                        Untilted: c_2 has a minimum near r_beta = 4.4, r_c does not diverge but ends at the fold psi** (r_c = 4.45), where it
                        joins a second root that enters from large r_beta at psi* -> fold_psi_J1.json, fold_psi_J1.log

Figures and scans
  figstyle.py           common plotting scheme (600 dpi output)
  make_figs_wsm.py      J = 1: fig_spin_mag, fig_spin_tilt, fig_spin_rc      (python make_figs_wsm.py [data] [crit ...] [plot] [outdir])
                        fig_spin_rc: tilted curves leave the frame at psi*; the untilted curve follows the fold (fold_psi_J1.json)
  make_figs_mwsm.py     J = 2, 3: fig_mw_mag, fig_mw_rc, fig_mw_zero, fig_mw_angle, fig_mw_rcangle   (python make_figs_mwsm.py plot [outdir])
  rc_angle_scan.py      critical ratio versus the field angle ups (fig_mw_rcangle): python rc_angle_scan.py J cfg [L], cfg = un, opp, eq
                        -> crit_mwangle_J{J}.json, crit_mwangle_{opp,eq}_J{J}.json, rcangle_J{J}.log  (roots below 0.2 also with the halved step: root_half)
  scan_angle.py, scan_angle_tilt.py   weak-field exponents of Eq. eqmwdiff (printed)
  The settings, conventions and the definition of the critical ratio are in the docstrings and in Appendix secappnum of the tex.

Data in json/ and npz/ (read by the plotting codes; reuse them for replots and cross-checks)
  spin_mag.npz, spin_tilt.npz            J = 1 magnetoconductivity and zero-field anisotropy versus tilt
  mwspin.npz                             J = 2, 3 magnetoconductivity (incl. eq_rta_b90: RTA with the rate of psi = pi/2), zero-field factor, tilt dependence
  mwangle.npz                            J = 2, 3 field at an angle (fig_mw_angle)
  crit_spin_{un,opB,eqB,opn}.json        J = 1 critical ratios versus psi (Galerkin, step 0.0025)
  crit_mwspin_J{2,3}_{un,opB,eqB}.json   J = 2, 3 critical ratios versus psi
  crit_mwangle*.json                     critical ratios versus ups (computed in the revision; they replace the earlier read-off values);
                                         J = 2, t_+ = -t_-, psi = 90: extra angles ups = 5, 6.5, 7.5, 10, 15, 20 deg (r_c diverges below about 6 deg)
  psi_star_J1.json                       J = 1 sign-change angles of c_2 at r_beta = 40 (superseded by fold_psi_J1.json)
  fold_psi_J1.json                       J = 1 psi*, psi_win, and the fold of the untilted curve (both branches of roots)
  sector_roots.json                      step-free critical ratios of the closed sectors
  fallback_rcangle.json                  values read off the figure of the first submission; used only as start values of the bracketing in rc_angle_scan.py

Independent re-checks (Dec 2026; own solvers, not the Galerkin or sector codes above) -> log/check_dec2026.log
  c2_num.py             closed form of c_2 (Eq. eqc2closed) and node imbalance (Eq. eqM0), J = 1 untilted, own m = 0 sector
  zero_tilt_check.py    Table tabtiltXi and Eq. eqMtilt1 from an own B = 0 solver (random n and tilt directions)
  tilt_coeffs_J.py      Table tabtiltJ and Eq. eqFJ (sympy expansion of the m = 0 sector in tbar)

Checks inherited from the first submission
  test_spin.py, verify_tilt_expansion.py, test_velocity_map.py, test_mwsm_spin.py  (-> log/*.log)
  pert.py, fit.py, fit2.py, fit3.py      sympy perturbation theory of the moment system (Table tabtiltXi)
