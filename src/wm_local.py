import numpy as np,torch,sys,time,torch.nn as nn,torch.nn.functional as FF
torch.set_num_threads(1)
X={};I={}
def load(sp):
    if sp not in X:X[sp]=np.load(f'X_{sp}.npy',mmap_mode='r');I[sp]=np.load(f'I_{sp}.npy')
    return X[sp],I[sp]
def trainidx(frac=1.):
    _,J=load('train');J=J if frac==1. else J[J[:,2]<8];g=np.random.default_rng(0)
    p=J[J[:,1]==1];n=J[J[:,1]==0];k=min(len(n),150000);w=len(n)/k;n=n[g.choice(len(n),k,False)]
    A=np.r_[p,n];return A,np.r_[np.ones(len(p)),np.full(k,w)]
def win(sp,t,L=40): # (n,L,256)
    x,_=load(sp);return torch.from_numpy(np.asarray(x[(t[:,None]+np.arange(-L+1,1))],np.float32))
def enc(H=128):return nn.Sequential(nn.Linear(256,256),nn.SiLU(),nn.Linear(256,H),nn.SiLU())
class Clf(nn.Module):
    def __init__(s):super().__init__();s.e=enc();s.g=nn.GRU(128,192,batch_first=True);s.o=nn.Linear(192,1)
    def forward(s,x):return s.o(s.g(s.e(x))[1][0])[:,0]
class WM(nn.Module):
    H,Z=192,24
    def __init__(s):
        super().__init__();H,Z=s.H,s.Z;s.e=enc();s.c=nn.GRUCell(Z,H);s.pr=nn.Sequential(nn.Linear(H,128),nn.SiLU(),nn.Linear(128,2*Z));s.po=nn.Sequential(nn.Linear(H+128,128),nn.SiLU(),nn.Linear(128,2*Z))
        s.d=nn.Sequential(nn.Linear(H+Z,256),nn.SiLU(),nn.Linear(256,256));s.pg=nn.Sequential(nn.Linear(H+Z,128),nn.SiLU(),nn.Linear(128,2)) # pg: speed, still
    def ms(s,x):m,v=x.chunk(2,-1);return m,.1+FF.softplus(v)
    def post(s,x,noise=True):
        e=s.e(x);h=x.new_zeros(len(x),s.H);z=x.new_zeros(len(x),s.Z);o=[]
        for t in range(x.shape[1]):
            h=s.c(z,h);p=s.ms(s.pr(h));q=s.ms(s.po(torch.cat([h,e[:,t]],-1)));z=q[0]+(q[1]*torch.randn_like(q[1]) if noise else 0);o.append((h,z,*p,*q))
        return [torch.stack(a,1) for a in zip(*o)]
    def imagine(s,h,z,T):
        o=[]
        for _ in range(T):
            h=s.c(z,h);m,v=s.ms(s.pr(h));z=m+v*torch.randn_like(v);o.append(s.pg(torch.cat([h,z],-1)))
        return torch.stack(o,1),h
W=torch.ones(256);W[:16]=6.
def kl(a,b,c,d):return (torch.log(d/b)+(b**2+(a-c)**2)/(2*d**2)-.5).sum(-1)
def train_wm(seed,its=7000,L=72,B=96):
    torch.manual_seed(seed);g=np.random.default_rng(seed);n=WM();x,_=load('train');seg=np.load('seg_train.npy');st=np.r_[0,np.cumsum(seg)[:-1]];ok=seg>L;st,seg=st[ok],seg[ok];pr=(seg-L)/(seg-L).sum()
    op=torch.optim.AdamW(n.parameters(),1e-3,weight_decay=1e-4);sc=torch.optim.lr_scheduler.OneCycleLR(op,2e-3,its);t0=time.time()
    for i in range(its):
        k=g.choice(len(st),B,p=pr);a=st[k]+(g.random(B)*(seg[k]-L)).astype(int);y=win('train',a+L-1,L)
        h,z,pm,ps,qm,qs=n.post(y);f=torch.cat([h,z],-1);rec=((n.d(f)-y)**2*W).sum(-1);r2=((n.pg(f)-y[...,:2])**2).sum(-1)*6
        k1=kl(qm.detach(),qs.detach(),pm,ps).clamp(min=1.);k2=kl(qm,qs,pm.detach(),ps.detach()).clamp(min=1.)
        l=(rec+r2)[:,3:].mean()*2+(.8*k1+.2*k2)[:,3:].mean();op.zero_grad();l.backward();nn.utils.clip_grad_norm_(n.parameters(),10.);op.step();sc.step()
        if i%500==0 or i==its-1:print('wm',seed,i,'rec',round(rec.mean().item(),3),'kl',round(k1.mean().item(),3),round(time.time()-t0),'s',flush=True)
    torch.save(n.state_dict(),f'wm{seed}.pt');return n
@torch.no_grad()
def wmfeat(n,sp,t,N=16,T=70,bs=512):
    A=[];B=[]
    for i in range(0,len(t),bs):
        x=win(sp,t[i:i+bs]);h,z,*_=n.post(x,False);h,z=h[:,-1],z[:,-1];A.append(torch.cat([h,z],-1).numpy())
        y,hT=n.imagine(h.repeat_interleave(N,0),z.repeat_interleave(N,0),T);b=len(x);sp_=(y[...,0].clamp(min=0)*10).view(b,N,T);sl=(y[...,1].clamp(0,4)*30).view(b,N,T)
        c=torch.cumsum(sp_,-1);tail=c[...,-1]-c[...,29];q=[(tail<10).float().mean(1),(tail<3).float().mean(1),tail.mean(1),tail.min(1).values,tail.median(1).values,(sl[...,-1]>30).float().mean(1),(sl[...,-1]>50).float().mean(1)]
        for k in (9,19,29,39,49,59,69): q+=[sp_[...,k].mean(1),sp_[...,k].std(1),sl[...,k].mean(1),sl[...,k].max(1).values,(sp_[...,k]<.5).float().mean(1),c[...,k].mean(1),c[...,k].std(1)]
        B.append(torch.stack(q,1).numpy())
    return np.concatenate(A),np.concatenate(B)
def train_clf(seed,frac,its=5000,B=256):
    torch.manual_seed(seed);g=np.random.default_rng(seed);n=Clf();J,w=trainidx(frac);t=J[:,0].astype(int);y=torch.tensor(J[:,1],dtype=torch.float32);p=np.where(J[:,1]==1)[0];q=np.where(J[:,1]==0)[0]
    from sklearn.metrics import average_precision_score as ap
    _,V=load('val');vt=V[:,0].astype(int);op=torch.optim.AdamW(n.parameters(),5e-4,weight_decay=1e-2);best=(-1,None)
    for i in range(its):
        k=np.r_[g.choice(p,B//4),g.choice(q,B-B//4)];o=n(win('train',t[k]));l=FF.binary_cross_entropy_with_logits(o,y[k]);op.zero_grad();l.backward();nn.utils.clip_grad_norm_(n.parameters(),1.);op.step()
        if i%250==249:
            with torch.no_grad():s=np.concatenate([n(win('val',vt[j:j+2048])).numpy() for j in range(0,len(vt),2048)])
            a=ap(V[:,1],s)
            if a>best[0]:best=(a,{k:v.clone() for k,v in n.state_dict().items()})
    n.load_state_dict(best[1]);print('gru clf',seed,frac,'val ap',round(best[0],4),flush=True);n.eval()
    with torch.no_grad():
        for sp in ('val','unseen','seen'):
            _,V=load(sp);vt=V[:,0].astype(int);np.save(f'S_gru_{frac}_{seed}_{sp}.npy',np.concatenate([n(win(sp,vt[j:j+2048])).numpy() for j in range(0,len(vt),2048)]))
if __name__=='__main__':
    k,seed=sys.argv[1],int(sys.argv[2]);its=int(sys.argv[3]) if len(sys.argv)>3 else None
    if k=='clf':
        for f in (1.,.05):train_clf(seed,f,its or 5000)
    else:
        n=train_wm(seed,its or 7000);n.eval();torch.manual_seed(seed);t0=time.time()
        for sp in ('val','unseen','seen','train'):
            t=(trainidx()[0] if sp=='train' else load(sp)[1])[:,0].astype(int);a,b=wmfeat(n,sp,t);np.savez(f'F_{seed}_{sp}.npz',a=a.astype(np.float32),b=b.astype(np.float32));print('feat',seed,sp,len(t),round(time.time()-t0),flush=True)
        a5=trainidx(.05)[0][:,0].astype(int);a,b=wmfeat(n,'train',a5);np.savez(f'F_{seed}_train5.npz',a=a.astype(np.float32),b=b.astype(np.float32));print('feat done',seed,flush=True)
