import numpy as np,sys,glob
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score as ap,roc_auc_score as au
from eval_local import ops
I=np.load('I_test.npy');V=np.load('I_val.npy');y=I[:,1]
def sc(n,s):
    f=sorted(glob.glob(f'S_{n}_1.0_?_{s}.npy'));return sum(rankdata(np.load(a)) for a in f)/len(f)
NR=int(I[:,2].max())+1;by=[np.where(I[:,2]==r)[0] for r in range(NR)];g=np.random.default_rng(0);BK=[np.concatenate([by[i] for i in g.integers(0,NR,NR)]) for _ in range(500)];BK=[k for k in BK if y[k].any()]
def boot(n):s=sc(n,'test');return np.array([ap(y[k],s[k]) for k in BK])
ci=lambda d:'[%.3f, %.3f]'%tuple(np.percentile(d,[2.5,97.5]))
if __name__=='__main__':
    N=sys.argv[1:]
    for n in N:
        s=sc(n,'test');print(n,'val %.4f test AP %.4f AUC %.3f'%(ap(V[:,1],sc(n,'val')),ap(y,s),au(y,s)),*['| %g FA/h caught %.3f lead %.0f'%(r,*ops(I,s,r)[1:]) for r in(1.,3.)],flush=True)
    B={n:boot(n) for n in N};T={n:ap(y,sc(n,'test')) for n in N}
    if N[0].startswith('Alocal'):
        l,f,p=N;print('fleet/local',T[f]/T[l]-1,ci(B[f]/B[l]-1),'share of perfect gain kept',(T[f]-T[l])/(T[p]-T[l]),ci((B[f]-B[l])/(B[p]-B[l])))
    else:
        for n in N[1:]:print(n,'vs',N[0],'%.3f'%(T[n]/T[N[0]]-1),ci(B[n]/B[N[0]]-1))
