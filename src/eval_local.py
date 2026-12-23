import numpy as np,glob,os
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score as ap,roc_auc_score as au
L={s:np.load(f'I_{s}.npy') for s in('val','unseen','seen')}
def sc(n,fr,s):
    f=sorted(glob.glob(f'S_{n}_{fr}_?_{s}.npy'));return (sum(rankdata(np.load(a)) for a in f)/len(f),[np.load(a) for a in f]) if f else (None,None)
M=['logreg','gbt','gru','labelfree','latent','wm','rawplusimag']
def ops(I,s,rate=1.):
    """threshold giving `rate` merged false alarms per taxi-hour of scored time; returns share of events caught, median lead"""
    o=np.lexsort((I[:,4],I[:,3],I[:,2]));J,s=I[o],s[o];hrs=len(J)*5/3600;key=J[:,2]*100+J[:,3];ev={}
    fut=J[:,5];pos=(fut<=60)
    eid=np.where(pos,key*1e5+J[:,4]+fut,-1);allE=np.unique(eid[pos])
    lo,hi=0,1
    def run(q):
        th=np.quantile(s,q);a=np.where(s>=th)[0];fa=0;last=(-1,-1e9)
        for i in a:
            if fut[i]>60:
                if key[i]!=last[0] or J[i,4]-last[1]>60:fa+=1;last=(key[i],J[i,4])
        c={}
        for i in a:
            if pos[i]:c[eid[i]]=max(c.get(eid[i],0),fut[i])
        return fa/hrs,len(c)/len(allE),np.median(list(c.values())) if c else 0
    lo,hi=.3,1.
    for _ in range(14):
        m=(lo+hi)/2;r=run(m)
        if r[0]>rate:lo=m
        else:hi=m
    return run(hi)
if __name__=='__main__':
    for fr in (1.,.05):
        print('labels',fr);print('%-12s val  | unseen AP (per seed) AUC | seen AP | caught@1FA/h lead(s) | rank'%'method')
        for n in M:
            v,_=sc(n,fr,'val')
            if v is None:continue
            u,us=sc(n,fr,'unseen');s,_=sc(n,fr,'seen');r=ops(L['unseen'],u)
            print('%-12s %.4f | %.4f %s %.3f | %.4f | %.3f %.0f'%(n,ap(L['val'][:,1],v),ap(L['unseen'][:,1],u),[round(ap(L['unseen'][:,1],x),4) for x in us],au(L['unseen'][:,1],u),ap(L['seen'][:,1],s),r[1],r[2]),flush=True)
        base=max([n for n in('logreg','gbt','gru') if sc(n,fr,'val')[0] is not None],key=lambda n:ap(L['val'][:,1],sc(n,fr,'val')[0]));I=L['unseen'];NR=int(I[:,2].max())+1;by=[np.where(I[:,2]==r)[0] for r in range(NR)];g=np.random.default_rng(0)
        b=sc(base,fr,'unseen')[0]
        for n in('wm','rawplusimag','latent'):
            w=sc(n,fr,'unseen')[0]
            if w is None:continue
            D=[]
            for _ in range(1000):
                k=np.concatenate([by[i] for i in g.integers(0,NR,NR)])
                if not I[k,1].any(): continue  # only possible in the tiny SMOKE run
                D.append(ap(I[k,1],w[k])/ap(I[k,1],b[k])-1)
            print(f'{n} vs {base}: relative gain {ap(I[:,1],w)/ap(I[:,1],b)-1:+.3f} 95% [{np.percentile(D,2.5):+.3f},{np.percentile(D,97.5):+.3f}]',flush=True)
        # lead-time breakdown
        for a,b_ in((10,25),(25,40),(40,60)):
            m=(I[:,5]>60)|((I[:,5]>=a)&(I[:,5]<b_+(b_==60)));print(f'event {a}-{b_}s ahead, base {I[m,1].mean():.4f}',{n:round(ap(I[m,1],sc(n,fr,"unseen")[0][m]),4) for n in M if sc(n,fr,'unseen')[0] is not None})
