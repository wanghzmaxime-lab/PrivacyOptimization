"""An instance-specific minimum capacity for a prescribed radius, checked via LP."""
import numpy as np
from model import instance,simulate,B,OUT
from privacy import bounds
import json
def check():
    a,b,*_=instance()
    target=3.
    threshold=target*a[3]
    out=[]
    for U in [threshold-.01,threshold,threshold+.01]:
        data,met,_=simulate(U=U)
        r,i,j=min((bounds(a,data['y0'],data['flow'],U,(i,),j)[0]['radius'],i,j)
                       for i in range(6) for j in range(6) if i!=j)
        out.append(dict(U=U,min_radius=r,observer=i+1,node=j+1,modulus_bits=met['modulus_bits']))
    assert out[0]['min_radius']<target<out[2]['min_radius']
    assert abs(out[1]['min_radius']-target)<1e-10
    (OUT/'capacity_design.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':check()
