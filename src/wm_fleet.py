# Test B world model: 5 s steps, stochastic latent, open-loop training, categorical progress
import sys,time
from wm_local import *
E={s:np.load(f'E_{s}.npy',mmap_mode='r') for s in('train','val','test')};D={s:np.load(f'D_{s}.npy') for s in E}
ED=torch.tensor([.25,1,2.5,5,8,12,16,20,25,30,35,40,45,50,60.]);MID=torch.tensor([0,.6,1.7,3.7,6.5,10,14,18,22.5,27.5,32.5,37.5,42.5,47.5,55,65.]);K=16;C,Hh=8,24
FS=np.tile(np.array([1/3,1/3,.5,.2,1],np.float32),12)
def build(sp): # per-second 332-d input: local, 5 s mean of ego features, scaled fleet view
    x,_=load(sp);n=len(x);o=np.lib.format.open_memmap(f'O_{sp}.npy','w+',np.float16,(n,332))
    for i in range(0,n,200000):
        j=min(n,i+200000);o[i:j,:256]=x[i:j];o[i:j,256:272]=np.mean([np.asarray(x[np.maximum(np.arange(i,j)-u,0)][:,:16],np.float32) for u in range(5)],0);o[i:j,272:]=E[sp][i:j,48:]*FS
O={}
def obs(sp,t):
    if sp not in O:O[sp]=np.load(f'O_{sp}.npy',mmap_mode='r')
    return np.asarray(O[sp][t],np.float32)
def seqs(sp,t,L,end=None): # context ends at t; L future steps
    off=5*np.arange(-C+1,L+1);T=t[:,None]+off;ok=np.ones(T.shape,bool) if end is None else T<end[:,None];T=np.where(ok,T,t[:,None]);o=obs(sp,T.ravel()).reshape(*T.shape,-1)
    d=D[sp];pg=d[T]-d[np.maximum(T-5,0)];return torch.from_numpy(o),torch.bucketize(torch.from_numpy(pg).float().clamp(min=0),ED),torch.from_numpy(ok)
def ms(s,x):m,v=x.chunk(2,-1);return 3*torch.tanh(m/3),.3+FF.softplus(v)
class W2(nn.Module):
    def __init__(s,H=256,Z=32):
        super().__init__();s.H,s.Z=H,Z;s.e=nn.Sequential(nn.Linear(332,384),nn.SiLU(),nn.Linear(384,192),nn.SiLU());s.emb=nn.Embedding(K,32);s.c=nn.GRUCell(Z+32,H)
        s.pr=nn.Sequential(nn.Linear(H,128),nn.SiLU(),nn.Linear(128,2*Z));s.po=nn.Sequential(nn.Linear(H+192,128),nn.SiLU(),nn.Linear(128,2*Z))
        s.p=nn.Sequential(nn.Linear(H+Z,192),nn.SiLU(),nn.Linear(192,K));s.d=nn.Sequential(nn.Linear(H+Z+32,256),nn.SiLU(),nn.Linear(256,332))
    # order in a step: h <- (z,token); z ~ prior(h) or posterior(h,obs); token ~ p(h,z); obs decoded from h,z,token
    def step(s,h,z,k,e=None,noise=True):
        h=s.c(torch.cat([z,s.emb(k)],-1),h);p=ms(s,s.pr(h));q=ms(s,s.po(torch.cat([h,e],-1))) if e is not None else p;z=q[0]+(q[1]*torch.randn_like(q[1]) if noise else 0);return h,z,p,q
    def ctx(s,o,k,noise=False):
        e=s.e(o);n=len(o);h=o.new_zeros(n,s.H);z=o.new_zeros(n,s.Z);pk=k[:,0]*0;out=[]
        for t in range(o.shape[1]):h,z,p,q=s.step(h,z,pk,e[:,t],noise);pk=k[:,t];out.append((h,z,p,q))
        return out
WT=torch.ones(332);WT[:16]=4;WT[256:272]=4;WT[272:]=2
def train(seed,its,B=96):
    torch.manual_seed(seed);g=np.random.default_rng(seed);n=W2();seg=np.load('seg_train.npy');st=np.r_[0,np.cumsum(seg)[:-1]];ok=seg>110;st,seg=st[ok],seg[ok];pr=(seg-60.)/(seg-60.).sum()
    op=torch.optim.AdamW(n.parameters(),1e-3,weight_decay=1e-4);sc=torch.optim.lr_scheduler.OneCycleLR(op,1.5e-3,its);t0=time.time()
    for i in range(its):
        j=g.choice(len(st),B,p=pr);t=st[j]+40+(g.random(B)*(seg[j]-60)).astype(int);o,k,m=seqs('train',t,Hh,(st+seg)[j]);m=m.float()
        out=n.ctx(o[:,:C],k[:,:C],True);h=torch.stack([a[0] for a in out],1);z=torch.stack([a[1] for a in out],1);f=torch.cat([h,z],-1)
        pm,ps,qm,qs=[torch.stack([a[u][v] for a in out],1) for u in(2,3) for v in(0,1)];kc=k[:,:C];oc=o[:,:C]
        ce=lambda l,k:FF.cross_entropy(l.flatten(0,1),k.flatten(),reduction='none').view(k.shape);R=lambda f,k,o:((n.d(torch.cat([f,n.emb(k)],-1))-o)**2*WT).sum(-1)
        kk=.8*kl(qm.detach(),qs.detach(),pm,ps)+.2*kl(qm,qs,pm.detach(),ps.detach())
        l1=(ce(n.p(f),kc)+R(f,kc,oc)*.1+kk*.2)[:,1:].mean()
        # open loop from the end of context
        hh,zz=out[C-1][0],out[C-1][1];pk=k[:,C-1];F_=[]
        for u in range(Hh):hh,zz,_,_=n.step(hh,zz,pk);F_.append(torch.cat([hh,zz],-1));pk=k[:,C+u]
        F_=torch.stack(F_,1);kf,of,mf=k[:,C:],o[:,C:],m[:,C:];c2=(ce(n.p(F_),kf)*mf).sum()/mf.sum();r2=(R(F_,kf,of)*mf).sum()/mf.sum()
        l=l1+4*c2+.05*r2;op.zero_grad();l.backward();nn.utils.clip_grad_norm_(n.parameters(),10.);op.step();sc.step()
        if i%500==0 or i==its-1:print(seed,i,'open-loop progress nll',round(c2.item(),4),'rec',round(r2.item(),3),'kl',round(kk.mean().item(),3),'val nll',round(valnll(n),4),round(time.time()-t0),'s',flush=True)
    torch.save(n.state_dict(),f'w2_{seed}.pt');return n
@torch.no_grad()
def feat(n,sp,t,N=16,T=24,bs=512):
    A=[];B=[]
    for i in range(0,len(t),bs):
        o,k,_=seqs(sp,t[i:i+bs],0);h,z,_,_=n.ctx(o,k)[-1];A.append(torch.cat([h,z],-1).numpy());b=len(o);h,z,pk=[a.repeat_interleave(N,0) for a in(h,z,k[:,-1])];P=[]
        for u in range(T):h,z,_,_=n.step(h,z,pk);pk=torch.multinomial(n.p(torch.cat([h,z],-1)).softmax(-1),1)[:,0];P.append(pk)
        p=MID[torch.stack(P,1)].view(b,N,T);c=torch.cumsum(p,-1);Z0=torch.zeros(b,N,1);c0=torch.cat([Z0,c],-1);q=[]
        for a in(2,4,6,8,10,12):
            d=c0[...,min(a+8,T)]-c0[...,a];q+=[(d<10).float().mean(1),d.mean(1),d.min(1).values]
        d=c0[...,14]-c0[...,6];q=[(d<10).float().mean(1)]+q
        w=c0[...,18:]-c0[...,:-18];q+=[(w[...,2:].min(-1).values<10).float().mean(1)]     # any 90 s window
        for u in(1,3,5,7,9,11,13,17,23):q+=[p[...,u].mean(1),(p[...,u]<1).float().mean(1),c[...,u].mean(1),c[...,u].std(1)]
        B.append(torch.stack(q,1).numpy())
    return np.concatenate(A).astype(np.float32),np.concatenate(B).astype(np.float32)
@torch.no_grad()
def valnll(n):
    I=load('val')[1];t=I[::97,0].astype(int);torch.manual_seed(0);o,k,_=seqs('val',t,Hh);h,z=n.ctx(o[:,:C],k[:,:C])[-1][:2];pk=k[:,C-1];c=0
    for u in range(Hh):h,z,_,_=n.step(h,z,pk);pk=k[:,C+u];c+=FF.cross_entropy(n.p(torch.cat([h,z],-1)),pk).item()/Hh
    return c
def calib(sp,b,t):
    d=D[sp];real=(d[t+70]-d[t+30])<10;return b[:,0].mean(),real.mean()
if __name__=='__main__':
    seed=int(sys.argv[1]);n=train(seed,int(sys.argv[2]));n.eval();torch.manual_seed(seed)
    for sp in('val','train','test'):
        t=(trainidx()[0] if sp=='train' else load(sp)[1])[:,0].astype(int);a,b=feat(n,sp,t);np.savez(f'G_{seed}_{sp}.npz',a=a,b=b);w=trainidx()[1] if sp=='train' else None
        if sp!='train':print('CALIB',sp,'predicted still %.4f real %.4f'%calib(sp,b,t),flush=True)
