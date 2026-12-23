# Test B baselines (local + fleet inputs) and world-model scorers
import numpy as np,sys
from wm_fleet import *
from test_a import feats,E
from score_local import gbt,ap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
FLT={}
def w316(s,t,L=40):
    ix=t[:,None]+np.arange(-L+1,1);return torch.cat([win(s,t),torch.from_numpy(np.asarray(E[s][ix.ravel()][:,48:],np.float32).reshape(*ix.shape,60))],-1)
class C3(nn.Module):
    def __init__(s):super().__init__();s.e=nn.Sequential(nn.Linear(316,256),nn.SiLU(),nn.Linear(256,128),nn.SiLU());s.g=nn.GRU(128,192,batch_first=True);s.o=nn.Linear(192,1)
    def forward(s,x):return s.o(s.g(s.e(x))[1][0])[:,0]
def gru(seed,its=5000,B=256):
    torch.manual_seed(seed);g=np.random.default_rng(seed);n=C3();J,_=trainidx();t=J[:,0].astype(int);y=torch.tensor(J[:,1],dtype=torch.float32);p=np.where(J[:,1]==1)[0];q=np.where(J[:,1]==0)[0]
    V=load('val')[1];vt=V[:,0].astype(int);op=torch.optim.AdamW(n.parameters(),5e-4,weight_decay=1e-2);best=(-1,None)
    for i in range(its):
        k=np.r_[g.choice(p,B//4),g.choice(q,B-B//4)];l=FF.binary_cross_entropy_with_logits(n(w316('train',t[k])),y[k]);op.zero_grad();l.backward();nn.utils.clip_grad_norm_(n.parameters(),1.);op.step()
        if i%250==249:
            with torch.no_grad():s=np.concatenate([n(w316('val',vt[j:j+2048])).numpy() for j in range(0,len(vt),2048)])
            a=ap(V[:,1],s)
            if a>best[0]:best=(a,{k:v.clone() for k,v in n.state_dict().items()})
    n.load_state_dict(best[1]);print('gru',seed,'val ap',round(best[0],4),flush=True)
    with torch.no_grad():
        for sp in('val','test'):
            v=load(sp)[1][:,0].astype(int);np.save(f'S_Bgru_1.0_{seed}_{sp}.npy',np.concatenate([n(w316(sp,v[j:j+2048])).numpy() for j in range(0,len(v),2048)]))
if __name__=='__main__':
    k=sys.argv[1]
    if k=='gru':gru(int(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 5000);sys.exit()
    J,w=trainidx();L={s:load(s)[1] for s in('val','test')};ix={'train':J[:,0].astype(int),**{s:L[s][:,0].astype(int) for s in L}}
    R={s:feats(s,ix[s],'fleet') for s in ix}
    if k=='lr':
        sc=StandardScaler().fit(R['train']);Z={s:np.clip(sc.transform(R[s]),-8,8) for s in R};b=(-1,)
        for c in(1e-4,1e-3):
            m=LogisticRegression(C=c,max_iter=300).fit(Z['train'],J[:,1],w);a=ap(L['val'][:,1],m.decision_function(Z['val']))
            if a>b[0]:b=(a,m)
        for s in L:np.save(f'S_Blr_1.0_0_{s}.npy',b[1].decision_function(Z[s]))
        print('lr val ap',b[0])
    if k=='wm':
        for sd in range(3):
            G={s:np.load(f'G_{sd}_{s}.npz') for s in ix}
            for nm,f in(q for q in(('Bwm',lambda s:np.c_[G[s]['a'],G[s]['b']]),('Bwmraw',lambda s:np.c_[R[s],G[s]['a'],G[s]['b']]),('Bimag',lambda s:np.c_[R[s],G[s]['b']])) if q[0]==sys.argv[2]):
                F={s:f(s) for s in ix};m=gbt(F['train'],J[:,1],w,F['val'],L['val'][:,1],sd)
                for s in L:np.save(f'S_{nm}_1.0_{sd}_{s}.npy',m.predict(F[s],raw_score=True))
                print(nm,sd,m.best_iteration,'val ap',ap(L['val'][:,1],np.load(f'S_{nm}_1.0_{sd}_val.npy')),flush=True)
