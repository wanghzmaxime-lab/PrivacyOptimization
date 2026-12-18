"""Exact finite-grid setup verification. All sums use small signed integers."""
from scipy.optimize import linprog
import numpy as np
from model import B,EDGES,instance,simulate,OUT
import json
def verify_grid():
    a,b,*_=instance()
    scale=10000
    C=np.rint(a*b*scale).astype(np.int64)
    S=np.rint(np.random.RandomState(42).uniform(-.8,.8,len(EDGES))*8*scale).astype(np.int64)
    box=np.floor(10*a*scale).astype(np.int64)
    Bint=B.astype(np.int64); init=C+Bint@S
    base,met,log=simulate(setup=(C,S,scale),record=True)
    known=S.copy(); ids=[k for k,e in enumerate(EDGES) if 0 not in e];known[ids]=0
    A=np.hstack([np.eye(5),Bint[1:,ids]]);rhs=(init-Bint@known)[1:]
    fixtures=[]
    for sign in [1,-1]:
        lp=linprog([sign]+[0]*(A.shape[1]-1),A_eq=A,b_eq=rhs,
                   bounds=[(-u,u) for u in box[1:]]+[(-8*scale,8*scale)]*len(ids),method='highs')
        assert lp.success and np.max(abs(lp.x-np.rint(lp.x)))<1e-7
        alt=C.copy();alt[1:]=np.rint(lp.x[:5]).astype(np.int64)
        f=known.copy();f[ids]=np.rint(lp.x[5:]).astype(np.int64)
        assert np.array_equal(alt+Bint@f,init) and alt[0]==C[0]
        data,_,newlog=simulate(setup=(alt,f,scale),record=True)
        assert log==newlog
        for k in ['triggers','x_traj','y_traj']:
            assert base[k].tobytes()==data[k].tobytes()
        fixtures.append(dict(C=alt.tolist(),S=f.tolist(),b2=float(alt[1]/scale/a[1])))
    info=dict(scale=scale,C=C.tolist(),S=S.tolist(),Y=init.tolist(),fixtures=fixtures,
          count=fixtures[1]['C'][1]-fixtures[0]['C'][1]+1,bitwise_state_match=True,
          integer_messages_match=True,trigger_match=True,metrics=met)
    (OUT/'grid.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':verify_grid()
