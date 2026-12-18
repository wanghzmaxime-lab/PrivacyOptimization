"""Run all experiments from the model, including an independent privacy LP."""
from model import *
from privacy import bounds
from itertools import combinations
import platform, scipy, csv, json, hashlib
def table(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def dump(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def run():
    old,diag=archival_replay(); a,b,z,_=instance()
    dump('legacy.json',dict(**diag,a=a.tolist(),b=b.tolist(),z=z.tolist(),edges_1based=(np.array(EDGES)+1).tolist(),
        sha256_mat=hashlib.sha256((BASE/'archive'/'simulation_data_final.mat').read_bytes()).hexdigest()))
    # Negative tests for arithmetic, both signs and alias rejection.
    assert singlemod(0,3,2,2,13,7)[0]==-12
    assert singlemod(3,0,2,2,13,7)[0]==12
    assert singlemod(3,3,2,2,13,7)[0]==0
    try:singlemod(4,0,2,2,13,7)
    except ArithmeticError: pass
    else:raise AssertionError('wrap was not rejected')
    data,metrics,log=simulate(record=True)
    savemat(OUT/'revised.mat',data)
    np.savetxt(OUT/'weight_tape.csv',np.random.RandomState(10042).uniform(LO,HI,(K,6)),delimiter=',',fmt='%.17g')
    with (OUT/'transactions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('k edge Xi Xj Ri Rj P n E M Y product'.split());w.writerows(log)
    direct,_,_=simulate(use_sm=False)
    for key in ('x_traj','y_traj','triggers','traj_Psi_12'):
        assert np.array_equal(data[key],direct[key])
    periodic,pm,_=simulate(periodic=True)
    nonlin,nm,_=simulate(d=.5)
    savemat(OUT/'nonlinear.mat',nonlin)
    rows=[];allbounds=[];examples=[];witness=[]
    for U in [0.,2.,8.,16.,32.]:
        test,met,_=simulate(U=U); rows.append(met)
        for size in [1,2]:
            for coalition in combinations(range(6),size):
                for j in range(6):
                    if j in coalition:continue
                    row,sols=bounds(a,test['y0'],test['flow'],U,coalition,j)
                    allbounds.append(row)
                    if U==8 and coalition==(0,) and j==1:
                        for slopes,flows in sols:
                            alt,_,altlog=simulate(real_setup=(slopes,flows),record=True)
                            diff=float(np.max(abs(data['x_traj']-alt['x_traj'])))
                            assert altlog==log and np.array_equal(data['triggers'],alt['triggers']) and diff<1e-10
                            witness.append(dict(b=(slopes/a).tolist(),s=flows.tolist(),max_dx=diff,
                                                identical_integer_log=True,identical_events=True))
                    if U==8 and (coalition,j) in [((0,),1),((0,4),3),((0,),3)]:examples.append(row)
    table('capacities.csv',rows);table('privacy_intervals.csv',allbounds)
    table('controls.csv',[metrics,pm,nm])
    seeds=[]
    for seed in range(30):
        test,met,_=simulate(seed=seed)
        row,_=bounds(a,test['y0'],test['flow'],8.,(0,),1)
        met['radius_2_given_1']=row['radius'];seeds.append(met)
    table('seeds.csv',seeds)
    sweep=[]
    for q in [100,1000,10000,100000]:
        for seed in range(10):
            _,met,_=simulate(Qx=q,seed=seed);sweep.append(met)
    table('quantization.csv',sweep)
    def aggregate(rows,key):
        vals=[r[key] for r in rows]
        return [float(f(vals)) for f in (min,np.median,max)]
    def group(U,size=1):
        return [r for r in allbounds if r['U']==U and r['observer'].count(',')==size-1]
    results=dict(versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
        legacy=diag,primary=metrics,periodic=pm,nonlinear=nm,certificate=certificate(a,8),
        direct_equal=True,examples=examples,alternative_inputs=witness,
        privacy_cases=len(allbounds),max_public_cut_delta=max(r['cut_delta'] for r in allbounds),max_cut_LP_delta=max(r['lp_delta'] for r in allbounds),
        one_observer_by_U={str(r['U']):aggregate(group(r['U']),'radius') for r in rows},
        pair_zero_U8=sum(r['radius']<1e-10 for r in group(8,2)),
        seeds_min_median_max={key:aggregate(seeds,key) for key in ['events','transactions','end_error','max_tail_error','radius_2_given_1','drift']},
        Q_end_min_median_max={str(q):aggregate([r for r in sweep if r['Q']==q],'end_error') for q in [100,1000,10000,100000]})
    dump('summary.json',results)
    print(json.dumps(results,indent=2))
    from grid import verify_grid
    verify_grid()
    from design import check
    check()
    from links import test
    test()
    if '--no-plots' in __import__('sys').argv:return
    from figures import render
    render(old,data,periodic,allbounds,rows,results)
if __name__=='__main__':run()
