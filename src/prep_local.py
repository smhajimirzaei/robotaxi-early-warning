import numpy as np,glob,os
from multiprocessing import Pool
from events import trips
SP={'train':[f'logs/{i}.npz' for i in range(160)],'val':[f'logs/{1000+i}.npz' for i in range(24)],'unseen':[f'logs/{2000+i}.npz' for i in range(72)],'seen':[f'logs/{3000+i}.npz' for i in range(24)]}
SMOKE=bool(os.environ.get('SMOKE'))   # tiny splits, only to check that the pipeline runs
cut=lambda d:{k:v[:4] for k,v in d.items()} if SMOKE else d
SP=cut(SP)
def one(a):
    r,f,sp=a;O=[];I=[];q=0;rng=np.random.default_rng(r);ev=[]
    for s,o,m,l,v,on in trips(f):
        n=len(s);O.append(o[s]);t=np.where(v)[0]
        if sp!='train':t=t[m[s[t],1]%5==0]
        # columns: position in run array, label, run, taxi, time, seconds to next onset
        nx=np.full(n,9999.);
        for a_ in on[::-1]: nx[:a_]=a_-np.arange(a_)
        I.append(np.c_[q+t,l[t],np.full(len(t),r),m[s[t],0],m[s[t],1],nx[t]]);ev.append(len(on))
        O_n=n;q+=n
        S.append((q-n,n)) if False else None
    return np.concatenate(O),np.concatenate(I),sum(ev),[len(x) for x in O]
S=[]
if __name__=='__main__':
    for sp,F in SP.items():
        with Pool(4) as p: R=p.map(one,[(r,f,sp) for r,f in enumerate(F)],chunksize=2)
        off=np.cumsum([0]+[len(r[0]) for r in R])
        for r,o in zip(R,off): r[1][:,0]+=o
        X=np.concatenate([r[0] for r in R]);I=np.concatenate([r[1] for r in R]);seg=np.concatenate([r[3] for r in R])
        if SMOKE:I=I[(I[:,1]==1)|(np.arange(len(I))%20==0)]
        np.save(f'X_{sp}.npy',X);np.save(f'I_{sp}.npy',I);np.save(f'seg_{sp}.npy',seg)
        print(sp,X.shape,'taxi-hours',round(len(X)/3600),'events',sum(r[2] for r in R),'moments',len(I),'positive share',round(I[:,1].mean(),4),flush=True)
