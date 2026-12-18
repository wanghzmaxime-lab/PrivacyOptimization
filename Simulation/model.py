"""Scalar ZGS simulator.
Times of events refer to the start of the numbered step. Edge tail carries +1.
"""
from pathlib import Path
import numpy as np
from scipy.io import loadmat, savemat
from scipy.optimize import brentq

BASE=Path(__file__).resolve().parent
OUT=BASE/'results'
OUT.mkdir(exist_ok=True)
EDGES=[(0,1),(0,2),(0,3),(0,5),(1,4),(1,5),(2,4),(2,5),(3,4)]
B=np.zeros((6,len(EDGES)))
for l,(i,j) in enumerate(EDGES): B[i,l]=1; B[j,l]=-1
L=B@B.T
DT=.01
K=2000
Q=10000
LO=.5
HI=5.
ETA=.01
def instance():
    gen=np.random.RandomState(42)
    a=gen.uniform(1,3,6)
    b=gen.uniform(-10,10,6)
    z=gen.uniform(-5,5,6)
    z[0]+=(b-z)@a/a[0]
    return a,b,z,gen

def archival_replay():
    """Compare with the supplied .mat, without using its data as simulator input."""
    a,b,x,gen=instance()
    z=x.copy(); w=gen.uniform(LO,HI,6)
    t=np.arange(K)*DT
    events=[]; xs=[]; ps=[]
    for k,tk in enumerate(t):
        ids=np.flatnonzero(abs(z-x)>=2*np.exp(-.8*tk))
        w[ids]=gen.uniform(LO,HI,len(ids)); z[ids]=x[ids]
        events.extend((tk,j) for j in ids)
        X=np.floor(z*Q);R=np.floor(w*Q)
        u=np.zeros(6)
        for l,(i,j) in enumerate(EDGES):
            v=R[i]*R[j]*(X[i]-X[j])/Q**3
            if l==0: ps.append(v)
            u[i]+=v;u[j]-=v
        x=x-ETA*u/a
        xs.append(x.copy())
    star=a@b/a.sum()
    predicted=dict(time=t,x_traj=np.array(xs),triggers=np.array(events),N=6,
                   error=np.linalg.norm(np.array(xs)-star,axis=1),traj_Psi_12=np.array(ps),x_star=star)
    savemat(OUT/'legacy_replay.mat',predicted)
    raw=loadmat(BASE/'archive'/'simulation_data_final.mat',squeeze_me=True)
    summary={}
    for key,value in predicted.items():
        assert np.shape(value)==np.shape(raw[key])
        err=float(np.max(np.abs(value-raw[key])))
        assert err<1e-10,(key,err)
        summary['max_abs_'+key]=err
    assert np.array_equal(raw['triggers'],predicted['triggers'])
    tt=predicted['triggers']; tm=raw['trace_M_21']
    assert np.array_equal(tt[tt[:,1]==1,0],tm[:,0])
    summary.update(trigger_count=len(events),reply_times_only=len(tm),max_gradient_sum=float(np.max(abs((predicted['x_traj']-b)@a))),end_error=float(predicted['error'][-1]))
    return predicted,summary

def certificate(a,U,d=0.,Qx=Q,init_B=B):
    """Public no-wrap bound, quadratic or phi=a*x^2/2+d*logcosh(x)."""
    M=a+d; C=10*a; deg=abs(init_B).sum(1)
    def eig(h):return np.linalg.eigvalsh(L/np.sqrt(np.outer(h,h)))
    beta=HI**2*eig(a)[-1]
    mu=LO**2*eig(M)[1]
    assert ETA*beta<=1
    # using ||e||_inf <= kappa+1/Qx, L <= lambda_max(L) I
    v0=np.sum((C+deg*U)**2/(2*a))
    forcing=HI**2*np.linalg.eigvalsh(L)[-1]*6*(2+1/Qx)**2/2
    V=max(v0,forcing/mu)
    D=max(np.sqrt(2*V*(1/a[i]+1/a[j])) for i,j in EDGES)+2*(2+1/Qx)
    bound=int(np.ceil(HI*Qx)*np.ceil(Qx*D))
    bits=int(2*bound+1).bit_length()
    p=2**bits-1
    return dict(beta=float(beta),mu=float(mu),eta_beta=float(ETA*beta),Vbar=float(V),
                Ybound=bound,modulus_bits=bits,P=p,asymptotic_euclidean_bound=float(np.sqrt(6*HI**2*np.linalg.eigvalsh(L)[-1]/(mu*min(a)))/Qx))

def singlemod(Xi,Xj,Ri,Rj,P,n):
    # All arithmetic before normalization uses Python integers. n is a test multiplier.
    Xi,Xj,Ri,Rj,P,n=map(int,(Xi,Xj,Ri,Rj,P,n))
    E=Xi+n*P
    M=Rj*(E-Xj)
    Y=(M+P//2)%P-P//2
    direct=Rj*(Xi-Xj)
    if abs(2*direct)>=P or Y!=direct: raise ArithmeticError('inadequate modulus')
    return Ri*Y,E,M,Y

def solve_y(y,a,d):
    if not d:return y/a
    x=y/a
    for _ in range(6):
        th=np.tanh(x)
        x-=(a*x+d*th-y)/(a+d*(1-th*th))
    assert np.max(abs(a*x+d*np.tanh(x)-y))<2e-12
    return x

def simulate(U=8.,seed=42,d=0.,use_sm=True,periodic=False,Qx=Q,
             real_setup=None,record=False,steps=K,setup=None,init_B=B):
    """Only the initialized derivative state is passed to the controller. Private slopes used in setup/scoring."""
    a,b,_,_=instance()
    c=a*b
    # Offline test fixtures.
    flow=np.random.RandomState(seed).uniform(-.8,.8,init_B.shape[1])*U
    if setup is not None:
        # Grid fixture. Add in integer units before a single conversion.
        C,S,scale=setup
        assert np.max(abs(S))<=U*scale and np.all(abs(C)<=10*a*scale)
        c=C/scale; b=c/a; flow=S/scale
        y=(C+init_B.astype(np.int64)@S)/scale
    else:
        if real_setup is not None:
            c,flow=real_setup; b=c/a
            assert np.all(abs(c)<=10*a+1e-10) and np.max(abs(flow))<=U+1e-10
        y=c+init_B@flow
    initial=y.copy()
    star=brentq(lambda x:a.sum()*x+6*d*np.tanh(x)-sum(c),-20,20,xtol=1e-14)
    cert=certificate(a,U,d,Qx,init_B); P=cert['P']
    gen=np.random.RandomState(seed+10000)
    # Fixed weight schedule independent of secret inputs. Only selected entries are used.
    tape=gen.uniform(LO,HI,(steps,6))
    t=np.arange(steps)*DT
    x=solve_y(y,a,d); z=x.copy(); w=np.empty(6)
    xs=[x.copy()]; ys=[y.copy()]
    events=[]; psi=np.zeros(len(EDGES)); hist=[]; log=[]; replies=[]
    transactions=0; maxY=0
    for k,tk in enumerate(t):
        fired=np.ones(6,dtype=bool) if periodic or k==0 else abs(z-x)>=2*np.exp(-.8*tk)
        if np.any(fired):
            if k:events.extend((tk,i) for i in np.flatnonzero(fired))
            z[fired]=x[fired];w[fired]=tape[k,fired]
            X=np.floor(z*Qx).astype(np.int64); R=np.floor(w*Qx).astype(np.int64)
            for l,(i,j) in enumerate(EDGES):
                if not (fired[i] or fired[j]): continue
                transactions+=1
                if use_sm:
                    n=1+((7919*transactions+4242)%65535)
                    prod,E,M,Y=singlemod(X[i],X[j],R[i],R[j],P,n)
                    maxY=max(maxY,abs(Y))
                    if record:
                        log.append([k,l+1,int(X[i]),int(X[j]),int(R[i]),int(R[j]),P,n,E,M,Y,prod])
                        if l==0:replies.append((tk,float(M)))
                else:prod=int(R[i])*int(R[j])*(int(X[i])-int(X[j]))
                psi[l]=prod/Qx**3
        y=y-ETA*(B@psi)
        x=solve_y(y,a,d)
        hist.append(psi[0]);xs.append(x.copy());ys.append(y.copy())
    xs=np.array(xs);ys=np.array(ys);err=np.linalg.norm(xs-star,axis=1)
    drift=float(np.max(abs(ys.sum(1)-sum(c))))
    assert drift<1e-9
    assert maxY<=cert['Ybound']
    metrics=dict(U=float(U),seed=seed,d=d,Q=Qx,periodic=periodic,events=len(events),
                 transactions=transactions,packets_3step=3*transactions,end_error=float(err[-1]),
                 max_tail_error=float(max(err[-501:])),drift=drift,max_abs_Y=int(maxY),
                 P=P,modulus_bits=cert['modulus_bits'],eta_beta=cert['eta_beta'],star=float(star))
    data=dict(time=np.arange(steps+1)*DT,x_traj=xs,y_traj=ys,error=err,
              triggers=np.array(events).reshape((-1,2)),x_star=star,N=6,
              traj_Psi_12=np.r_[hist,hist[-1]],trace_M_21=np.array(replies).reshape((-1,2)),
              a=a,b=b,flow=flow,y0=initial,B=B,init_B=init_B,edges=np.array(EDGES)+1,
              U=U,seed=seed,Q=Qx,eta=ETA,d=d)
    return data,metrics,log
