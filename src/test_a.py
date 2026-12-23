# Test A
import numpy as np,sys
from score_local import *
from score_local import gbt
E={s:np.load(f'E_{s}.npy',mmap_mode='r') for s in('train','val','test')}
P=[i for i in range(48) if i%4!=3];FL=list(range(48,108))
def view(s,t,c):
    e=E[s];return np.concatenate([np.asarray(e[t],np.float32)[:,c],np.mean([np.asarray(e[t-i],np.float32)[:,c] for i in range(10)],0)],1)
def feats(s,t,k):
    r=raw(s,t);return r if k=='local' else np.c_[r,view(s,t,FL if k=='fleet' else P)]
if __name__=='__main__':
    k=sys.argv[1];J,w=trainidx();L={s:load(s)[1] for s in('val','test')};T=feats('train',J[:,0].astype(int),k);F={s:feats(s,L[s][:,0].astype(int),k) for s in L}
    for sd in range(3):
        m=gbt(T,J[:,1],w,F['val'],L['val'][:,1],sd)
        for s in F:np.save(f'S_A{k}_1.0_{sd}_{s}.npy',m.predict(F[s],raw_score=True))
        print(k,sd,m.best_iteration,'val ap',ap(L['val'][:,1],np.load(f'S_A{k}_1.0_{sd}_val.npy')),flush=True)
