import numpy as np
from multiprocessing import Pool
from events import trips
import prep_local
F={'train':[f'logs3/{i}.npz' for i in range(160)],'val':[f'logs3/{1000+i}.npz' for i in range(24)],'test':[f'logs3/{4000+i}.npz' for i in range(72)]}
F=prep_local.cut(F)
def ex(f):
    x=np.load(f);e=x['ex'];m=x['m'];S=[s for s,*_ in trips(f)];return np.concatenate([e[s] for s in S]),np.concatenate([m[s,2] for s in S]).astype(np.float32)
if __name__=='__main__':
    with Pool(4) as p:
        R=p.map(prep_local.one,[(r,f,'test') for r,f in enumerate(F['test'])]);off=np.cumsum([0]+[len(r[0]) for r in R])
        for r,o in zip(R,off):r[1][:,0]+=o
        X=np.concatenate([r[0] for r in R]);I=np.concatenate([r[1] for r in R])
        if prep_local.SMOKE:I=I[(I[:,1]==1)|(np.arange(len(I))%20==0)]
        np.save('X_test.npy',X);np.save('I_test.npy',I);np.save('seg_test.npy',np.concatenate([r[3] for r in R]))
        print('test taxi-hours',round(len(X)/3600),'events',sum(r[2] for r in R),'moments',len(I),'base',I[:,1].mean().round(4))
        for s in F:
            q=p.map(ex,F[s]);e=np.concatenate([a for a,_ in q]);d=np.concatenate([b for _,b in q]);assert len(e)==len(np.load(f'X_{s}.npy',mmap_mode='r'))
            np.save(f'E_{s}.npy',e);np.save(f'D_{s}.npy',d);f=e[::50,48:].reshape(-1,12,5).astype(float)
            print(s,e.shape,'seen',f[...,4].mean(0).round(2),'fresh<60s',((f[...,3]<1)&(f[...,4]>0)).mean(0).round(2),flush=True)
