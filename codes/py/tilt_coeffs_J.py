import sympy as sp
J, w, t, c, psi = sp.symbols('J varpi tbar c psi', positive=True)
a = 2/J - 1
def mom(n):   # <cos^n>_a
    if n % 2: return 0
    return sp.prod([sp.Integer(2*l+1)/(a+2+2*l) for l in range(n//2)])
def avg(poly):  # poly in c
    p = sp.Poly(sp.expand(poly), c); return sum(coef*mom(m[0]) for m, coef in zip(p.monoms(), p.coeffs()))
def tavg(g, tc):  # <(1+tc c)^{-(a+2)} g>_a to O(t^2)
    wt = 1 - (a+2)*tc*c + (a+2)*(a+3)/2*tc**2*c**2
    return sp.expand(sp.series(avg(sp.expand(wt*g)), t, 0, 3).removeO())
res = {}
for kap in (-1, 1):
    for sgn in (-1, 1):
        tt = {1: t, -1: sgn*t}
        p = {(1,1): 1-w, (-1,-1): 1-w, (1,-1): w, (-1,1): w}
        kp = {(1,1): 1, (-1,-1): 1, (1,-1): kap, (-1,1): kap}
        N0 = {x: tavg(1, tt[x]) for x in (1,-1)}; N1 = {x: tavg(c, tt[x]) for x in (1,-1)}
        m = {(x,n): sp.Symbol(f'm{n}{x}') for x in (1,-1) for n in (0,1)}
        lam = {}
        for x in (1,-1):
            rate = sum(p[x,y]*(N0[y] + kp[x,y]*c*N1[y]) for y in (1,-1))
            tau = sp.expand(sp.series(1/rate, t, 0, 3).removeO())
            lam[x] = sp.expand(tau*(c + tt[x] + sum(p[x,y]*(m[y,0] + kp[x,y]*c*m[y,1]) for y in (1,-1))))
        eqs = [sp.Eq(m[1,0], tavg(lam[1], tt[1])), sp.Eq(m[1,1], tavg(c*lam[1], tt[1])),
               sp.Eq(m[-1,1], tavg(c*lam[-1], tt[-1])), sp.Eq(m[1,0]+m[-1,0], 0)]
        sol = sp.solve(eqs, list(m.values()), dict=True)[0]
        sig = (J+2)/(2*J)*sum(tavg((c+tt[x])*lam[x].subs(sol), tt[x]) for x in (1,-1))
        sig = sp.series(sp.simplify(sig), t, 0, 3).removeO()
        F = sp.simplify(sig.coeff(t, 0)); z = sp.factor(sp.simplify(sig.coeff(t, 2)))
        res[kap, sgn] = z
        print('kappa', kap, 'opp' if sgn < 0 else 'eq', ' F =', sp.factor(F), '  z =', z)
paper = {(-1,-1): (J+2)*(3*J**2*w+2*J*w-J-6)/(2*(3*J+2)*(1+J*w)**2),
         (-1, 1): (J+2)*(8*J*w**2-3*J**2*w-12*J*w+4*w-J-6)/(2*(3*J+2)*(1+J*w)**2),
         ( 1,-1): (J+2)*(8*J*w**2-10*J*w+4*w-J-6)/(2*(3*J+2)),
         ( 1, 1): -(J+2)*(J+6)/(2*(3*J+2))}
for k in paper: print(k, 'diff =', sp.simplify(res[k]-paper[k]))
# F_J(psi) from the general formula
Y = sp.diag(1/(J+2), 1/(J+2), J/(J+2)); n = sp.Matrix([sp.sin(psi), 0, sp.cos(psi)])
R = sp.eye(3) - 2*w*n*n.T; z = sp.Matrix([0,0,1])
Fgen = 1 + J/(J+2)*(z.T*R*(sp.eye(3)-Y*R).inv()*z)[0]
Fp = (J+2)*(J+1+2*w*sp.sin(psi)**2)/(2*(J+1+2*w+w*(J+2)*(J-1)*sp.cos(psi)**2))
print('F_J(psi) diff:', sp.simplify(sp.trigsimp(Fgen - Fp)))
