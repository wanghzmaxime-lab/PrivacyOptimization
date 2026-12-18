"""Exact interval in the augmented view. Cuts evaluated by enumeration for N=6.
Independent LP works directly from y0, public bounds and incident offsets only.
"""
import numpy as np
from itertools import combinations
from scipy.optimize import linprog
from model import B as BASE_B,EDGES as BASE_EDGES

def bounds(a,y0,s,U,observers,j,B=BASE_B,EDGES=BASE_EDGES):
    H=[i for i in range(len(a)) if i not in observers]
    assert j in H
    c=y0-B@s
    lo=-10*a;hi=10*a
    ids=[l for l,(i,k) in enumerate(EDGES) if i in H and k in H]
    arcs=np.zeros((len(a),len(a)))
    for l in ids:
        i,k=EDGES[l]
        arcs[k,i]=U+s[l]; arcs[i,k]=U-s[l]
    rest=[k for k in H if k!=j]
    def gain(arc,local,donor):
        best=local[j]
        for n in range(len(rest)+1):
            for subset in combinations(rest,n):
                T=[j,*subset]
                best=min(best,sum(donor[i] for i in subset)+sum(arc[u,v] for u in H if u not in T for v in T))
        return best
    left=c[j]-gain(arcs.T,c-lo,hi-c)
    right=c[j]+gain(arcs,hi-c,c-lo)
    # LP variables are c'_H and s'_HH. Outside offsets are held fixed.
    known=s.copy();known[ids]=0
    mat=np.hstack([np.eye(len(H)),B[H][:,ids]])
    rhs=(y0-B@known)[H]
    # Direct cuts: no unknown costs or hidden setup values at the input.
    low,high=observable(a,y0,B,known,ids,H,j,U)
    assert max(abs(low-left),abs(high-right))<1e-10
    cut_left,cut_right=public_cuts(a,y0,B,known,ids,H,j,U)
    cut_err=max(abs(cut_left-left),abs(cut_right-right))
    assert cut_err<1e-10
    box=[(lo[i],hi[i]) for i in H]+[(-U,U)]*len(ids)
    obj=np.zeros(len(box));obj[H.index(j)]=1
    sols=[]
    for sign,expected in [(1,left),(-1,right)]:
        sol=linprog(sign*obj,A_eq=mat,b_eq=rhs,bounds=box,method='highs')
        assert sol.success and abs(sol.x[H.index(j)]-expected)<2e-8
        alt=c.copy(); alt[H]=sol.x[:len(H)]
        offsets=known.copy();offsets[ids]=sol.x[len(H):]
        assert np.max(abs(alt+B@offsets-y0))<1e-9
        sols.append((alt,offsets))
    return dict(observer=','.join(str(i+1) for i in observers),target=j+1,U=U,
                b_min=float(left/a[j]),b_true=float(c[j]/a[j]),b_max=float(right/a[j]),
                radius=float((right-left)/(2*a[j])),
                cut_delta=float(cut_err),lp_delta=float(max(abs(left-sols[0][0][j]),abs(right-sols[1][0][j])))),sols

def observable(a,y0,B,known,ids,H,j,U):
    # known has zeros on hidden edges. Compute h from observations.
    h=y0-B@known
    rest=[i for i in H if i!=j]
    lo=-10*a[j];hi=10*a[j]
    for m in range(len(rest)+1):
        for T in combinations(rest,m):
            S=[j,*T]
            capacity=U*np.sum(abs(B[S][:,ids].sum(0)))
            slack=capacity+sum(10*a[i] for i in T)
            lo=max(lo,h[S].sum()-slack)
            hi=min(hi,h[S].sum()+slack)
    return lo,hi

def public_cuts(a,y0,D,known,ids,H,j,U):
    """Two s-t min cuts from visible data. Edmonds-Karp with real capacities."""
    from collections import deque
    xi=y0-D@known
    def endpoint(sign):
        n=len(a)
        cap=np.zeros((n+1,n+1));source=n
        constant=sign*xi[j]
        for e in ids:
            v,w=np.flatnonzero(D[:,e])
            cap[v,w]+=U;cap[w,v]+=U
        for v in H:
            if v==j:continue
            p=sign*xi[v]+10*a[v] # symmetric priors on c
            if p>=0:cap[source,v]=p
            else:cap[v,j]+=-p;constant+=p
        flow=0.
        while True:
            parent={source:source}
            work=deque([source])
            while work and j not in parent:
                v=work.popleft()
                for w in np.flatnonzero(cap[v]>1.e-12):
                    if w not in parent:
                        parent[w]=v;work.append(w)
            if j not in parent:break
            path=[];v=j
            while v!=source:
                path.append((parent[v],v));v=parent[v]
            delta=min(cap[u,v] for u,v in path)
            flow+=delta
            for u,v in path:
                cap[u,v]-=delta;cap[v,u]+=delta
        return min(10*a[j],constant+flow)
    return -endpoint(-1),endpoint(1)
