# Independent numeric m=0 sector, J=1 untilted, exact kF etc., c2 from complex-B contour
import numpy as np
x, wq = np.polynomial.legendre.leggauss(80)
def sigma(b, varpi, kap):
    rho, h = {}, {}
    for chi in (1, -1):
        a = chi*b*x/2
        k = (1+np.sqrt(1-4*a+0j))/2
        D = 1 - chi*b*x/(2*k**2); wr = 1 - chi*b*x/(2*k**2)
        wth = -chi*b*np.sqrt(1-x**2)/(2*k**2)
        rho[chi] = k**2*D/wr; wz = wr*x - wth*np.sqrt(1-x**2)
        h[chi] = (wz + b*(-chi*wr/(2*k**2)))/D
    I = lambda f: np.sum(wq*f)
    b2 = {(1,1):1-varpi, (-1,-1):1-varpi, (1,-1):varpi, (-1,1):varpi}
    kp = {(1,1):1, (-1,-1):1, (1,-1):kap, (-1,1):kap}
    N = {(c,n): I(rho[c]*x**n) for c in (1,-1) for n in (0,1)}
    tau = {c: 1/sum(b2[c,cp]*(N[cp,0]+kp[c,cp]*x*N[cp,1]) for cp in (1,-1)) for c in (1,-1)}
    keys = [(1,0),(1,1),(-1,0),(-1,1)]
    A = np.zeros((5,4),complex); r = np.zeros(5,complex)
    for i,(c,n) in enumerate(keys):
        A[i,i] += 1; g = rho[c]*x**n*tau[c]; r[i] = I(g*h[c])
        for cp in (1,-1):
            A[i, keys.index((cp,0))] -= b2[c,cp]*I(g)
            A[i, keys.index((cp,1))] -= b2[c,cp]*kp[c,cp]*I(g*x)
    A[4,0] = A[4,2] = 1
    M = np.linalg.lstsq(A, r, rcond=None)[0]; Md = dict(zip(keys, M))
    s = 0
    for c in (1,-1):
        Lam = tau[c]*(h[c] + sum(b2[c,cp]*(Md[cp,0]+kp[c,cp]*x*Md[cp,1]) for cp in (1,-1)))
        s += I(rho[c]*h[c]*Lam)
    return s
def c2(varpi, kap, rad=0.02, n=24):
    th = 2*np.pi*np.arange(n)/n; al = rad*np.exp(1j*th)
    s0 = sigma(0.0, varpi, kap)
    vals = np.array([sigma(2*a, varpi, kap)/s0 - 1 for a in al])
    return np.real(np.mean(vals/al**2))
for w in (0.1, 0.3, 0.4378, 0.6, 0.9):
    cm = c2(w,-1); cp = c2(w,1)
    pm = (45-96*w-19*w**2+8*w**3)/(45*w*(1+w)); pp = (45-66*w+8*w**2+32*w**3)/(45*w)
    print(f'varpi={w}: k=-1 num {cm:.10f} paper {pm:.10f} | k=+1 num {cp:.10f} paper {pp:.10f}')
r = np.roots([8,-19,-96,45]); r = r[(r>0)&(r<1)].real; print('root', r, 'r_c', np.sqrt(r/(1-r)))
