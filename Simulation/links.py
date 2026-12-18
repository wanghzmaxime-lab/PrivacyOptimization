"""Compare every possible additional private initialization link, with a fixed online graph."""
from itertools import combinations
import numpy as np
from model import B, EDGES, OUT, instance, simulate
from privacy import bounds
import csv
def test():
    a,b,*_=instance()
    rows=[];detail=[];base={}
    for edge in [None]+[e for e in combinations(range(6),2) if e not in EDGES]:
        edges=EDGES.copy()
        if edge is not None: edges.append(edge)
        D=np.zeros((6,len(edges)))
        for k,(i,j) in enumerate(edges): D[i,k]=1;D[j,k]=-1
        data,met,_=simulate(init_B=D)
        if edge is None: ref=data['flow']
        else: assert np.array_equal(data['flow'][:9],ref)
        tag='base' if edge is None else '%d-%d'%(edge[0]+1,edge[1]+1)
        rad=[];gain=[];x4=None
        for C in combinations(range(6),2):
            for j in range(6):
                if j in C:continue
                item,_=bounds(a,data['y0'],data['flow'],8,C,j,D,edges)
                r=item['radius']
                if edge is None:base[C,j]=r
                gain.append(r-base[C,j]);rad.append(r)
                assert (r>1e-8)==any(j in e and not set(C).intersection(e) for e in edges)
                if j==3 and C==(0,4):x4=r
                detail.append(dict(link=tag,**item))
        assert min(gain)>-1e-9
        rows.append(dict(link=tag,new_offset=0 if not edge else data['flow'][-1],min_degree=int(abs(D).sum(1).min()),
                  zero=sum(r<1e-9 for r in rad),minimum=min(rad),median=np.median(rad),target4=x4,
                  improved=sum(r>1e-9 for r in gain),events=met['events'],refreshes=met['transactions'],error=met['end_error']))
    for f,tab in [('link_summary',rows),('link_pairs',detail)]:
        with (OUT/(f+'.csv')).open('w',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=tab[0].keys());w.writeheader();w.writerows(tab)
    return rows
if __name__=='__main__':test()
