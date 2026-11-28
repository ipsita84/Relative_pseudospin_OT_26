import sympy as sp, itertools
from sympy import Rational as Rt, pi
qx,qy,qz,eps,p=sp.symbols('qx qy qz eps p')
Q=sp.Matrix([qx,qy,qz])
def dfact(n): return 1 if n<=0 else n*dfact(n-2)
def sphint(expr):
    expr=sp.expand(expr); P=sp.Poly(expr,qx,qy,qz); tot=0
    for (a,b,c),co in P.terms():
        if a%2 or b%2 or c%2: continue
        tot+=co*4*pi*dfact(a-1)*dfact(b-1)*dfact(c-1)/dfact(a+b+c+1)
    return sp.simplify(tot)
def trunc(e,o=2):
    e=sp.expand(e); return sum(e.coeff(eps,k)*eps**k for k in range(o+1))
def ser(e,o=2): return trunc(sp.series(e,eps,0,o+1).removeO(),o)
def solve(u_p,u_m,Xi,S=Rt(1,2)):
    I3=sp.eye(3); Rs=[I3,Xi]; us=[sp.Matrix(u_p),sp.Matrix(u_m)]
    beta=[[(1-p)*S,p*S],[p*S,(1-p)*S]]
    rho=[ser((1+eps*(us[a].dot(Q)))**-3) for a in range(2)]
    N0=[ser(4*pi/(1-eps**2*us[a].dot(us[a]))**2) for a in range(2)]
    tau=[]
    for a in range(2):
        D=sum(beta[a][b]*N0[b]*(1-eps*Q.dot(Rs[a]*Rs[b].T*us[b])) for b in range(2))/(2*pi)
        tau.append(ser(1/D))
    f=[[1]+[ (Rs[a].T*Q)[r] for r in range(3)] for a in range(2)]
    res=sp.zeros(3,3)
    M_all=[]
    # matrix K and sources per j
    A=sp.zeros(8,8)
    for a in range(2):
        for pp in range(4):
            for b in range(2):
                for qq in range(4):
                    c=beta[a][b]/(2*pi)
                    K=sphint(trunc(rho[a]*f[a][pp]*tau[a]*f[a][qq]))
                    A[4*a+pp,4*b+qq]-=c*K
    for i in range(8): A[i,i]+=1
    A=A.applyfunc(lambda e: trunc(sp.expand(e)))
    sig=sp.zeros(3,3)
    for j in range(3):
        h=[Q[j]+eps*us[a][j] for a in range(2)]
        rhs=sp.Matrix([sphint(trunc(rho[a]*f[a][pp]*tau[a]*h[a])) for a in range(2) for pp in range(4)])
        A2=A.copy(); r2=rhs.copy()
        A2[0,:]=sp.Matrix([[1,0,0,0,1,0,0,0]]); r2[0]=0
        # series solve
        x=A2.LUsolve(r2) if False else None
        # perturbative: A2 = A0 + eps A1 + eps^2 A2c
        A0=A2.applyfunc(lambda e: sp.expand(e).coeff(eps,0)); A1=A2.applyfunc(lambda e: sp.expand(e).coeff(eps,1)); A2c=A2.applyfunc(lambda e: sp.expand(e).coeff(eps,2))
        R0=r2.applyfunc(lambda e: sp.expand(e).coeff(eps,0)); R1=r2.applyfunc(lambda e: sp.expand(e).coeff(eps,1)); R2=r2.applyfunc(lambda e: sp.expand(e).coeff(eps,2))
        A0i=A0.inv()
        x0=A0i*R0; x1=A0i*(R1-A1*x0); x2=A0i*(R2-A1*x1-A2c*x0)
        X=(x0+eps*x1+eps**2*x2).applyfunc(sp.simplify)
        for i in range(3):
            tot=0
            for a in range(2):
                h_i=Q[i]+eps*us[a][i]
                Lam=tau[a]*(h[a]+sum(beta[a][b]/(2*pi)*(X[4*b]+sum(f[a][1+r]*X[4*b+1+r] for r in range(3))) for b in range(2)))
                tot+=sphint(trunc(rho[a]*h_i*trunc(Lam)))
            sig[i,j]=trunc(sp.simplify(tot))
    # normalise: sigma_ref = tau0/(3 pi^2) with tau0=1 and prefactor 1/(8 pi^3)
    return (sig*3*pi**2/(8*pi**3)).applyfunc(lambda e: sp.simplify(e))
if __name__=='__main__':
    import pickle
    Xa=-sp.eye(3)
    r=solve((Rt(1,3),Rt(2,7),Rt(1,5)),(-Rt(1,3),-Rt(2,7),-Rt(1,5)),Xa)
    print(r.applyfunc(lambda e: sp.simplify(e)))
