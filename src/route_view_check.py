import numpy as np
from multiprocessing import Pool
from prep_local import SP
from events import trips
from score_local import *
def one(f):
    x=np.load(f.replace('logs/','logs2/'))['ex'];return np.concatenate([x[s] for s,*_ in trips(f)])
if __name__=='__main__':
    E={}
    for s in('train','val','unseen'):
        with Pool(3) as p:E[s]=np.concatenate(p.map(one,SP[s],chunksize=2))
        assert len(E[s])==len(load(s)[0])
    f=lambda s,t:np.c_[raw(s,t),np.asarray(E[s][t],np.float32),np.stack([E[s][t-i] for i in range(10)]).astype(np.float32).mean(0)]
    J,w=trainidx();L={s:load(s)[1] for s in('val','unseen')};T=f('train',J[:,0].astype(int));F={s:f(s,L[s][:,0].astype(int)) for s in L}
    for sd in range(3):
        m=gbt(T,J[:,1],w,F['val'],L['val'][:,1],sd)
        for s in F:np.save(f'S_wide_1.0_{sd}_{s}.npy',m.predict(F[s],raw_score=True))
        print(sd,m.best_iteration,flush=True)
    from eval_local import sc,ops
    I=L['unseen'];NR=int(I[:,2].max())+1;a=sc('wide',1.,'unseen')[0];b=sc('gbt',1.,'unseen')[0];by=[np.where(I[:,2]==r)[0] for r in range(NR)];g=np.random.default_rng(0);D=[]
    for _ in range(1000):
        k=np.concatenate([by[i] for i in g.integers(0,NR,NR)])
        if not I[k,1].any(): continue  # only possible in the tiny SMOKE run
        D.append(ap(I[k,1],a[k])/ap(I[k,1],b[k])-1)
    print('wide AP',ap(I[:,1],a),'gain vs gbt',ap(I[:,1],a)/ap(I[:,1],b)-1,np.percentile(D,[2.5,97.5]))
    for n,q in(('wide',a),('gbt',b)):
        for r in(1.,3.):print(n,'FA/h',r,'caught, lead',ops(I,q,r))
