import numpy as np,lightgbm as lgb,sys,os
from wm_local import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score as ap
NT=int(os.environ.get('NT','1'))
def raw(sp,t):
    o=[]
    for i in range(0,len(t),4096):
        x=win(sp,t[i:i+4096]).numpy();m10=x[:,-10:].mean(1);o.append(np.concatenate([x[:,-1],m10,x.mean(1),x[:,-1]-x[:,-11]],1).astype(np.float32))
    return np.concatenate(o)
def gbt(Xt,y,w,Xv,yv,seed):
    p=dict(objective='binary',learning_rate=.05,num_leaves=31,min_data_in_leaf=100,feature_fraction=.3,bagging_fraction=.7,bagging_freq=1,lambda_l2=5.,seed=seed,num_threads=NT,verbose=-1,metric='average_precision')
    return lgb.train(p,lgb.Dataset(Xt,y,weight=w),800,valid_sets=[lgb.Dataset(Xv,yv)],callbacks=[lgb.early_stopping(80,verbose=False)])
def main(which):
    lab={s:load(s)[1] for s in ('val','unseen','seen')}
    for fr in (1.,.05):
        J,w=trainidx(fr);y=J[:,1]
        def go(name,Ft,Fs,seed):
            m=gbt(Ft,y,w,Fs['val'],lab['val'][:,1],seed)
            for s in Fs:np.save(f'S_{name}_{fr}_{seed}_{s}.npy',m.predict(Fs[s],raw_score=True))
            print(name,fr,seed,'trees',m.best_iteration,'val ap',round(ap(lab['val'][:,1],np.load(f'S_{name}_{fr}_{seed}_val.npy')),4),flush=True)
        if which in('base','all','mix'):
            Rt=raw('train',J[:,0].astype(int));Rs={s:raw(s,lab[s][:,0].astype(int)) for s in lab}
        if which in('base','all'):
            sc=StandardScaler().fit(Rt);c=min(((-ap(lab['val'][:,1],(q:=LogisticRegression(C=C,max_iter=300).fit(np.clip(sc.transform(Rt),-8,8),y,w)).decision_function(np.clip(sc.transform(Rs['val']),-8,8))),C,q) for C in (1e-4,1e-3)),key=lambda a:a[0])
            for s in Rs:np.save(f'S_logreg_{fr}_0_{s}.npy',c[2].decision_function(np.clip(sc.transform(Rs[s]),-8,8)))
            print('logreg',fr,'C',c[1],'val ap',round(-c[0],4),flush=True)
            for sd in range(3):go('gbt',Rt,Rs,sd)
        if which in('wm','mix','all'):
            for sd in range(3):
                T=np.load(f"F_{sd}_{'train' if fr==1. else 'train5'}.npz");F={s:np.load(f'F_{sd}_{s}.npz') for s in lab}
                if which!='mix':
                    go('wm',np.c_[T['a'],T['b']],{s:np.c_[F[s]['a'],F[s]['b']] for s in F},sd);go('latent',T['a'],{s:F[s]['a'] for s in F},sd)
                    for s in F:np.save(f'S_labelfree_{fr}_{sd}_{s}.npy',F[s]['b'][:,0]-F[s]['b'][:,2]/1e4)
                if which!='wm':go('rawplusimag',np.c_[Rt,T['b']],{s:np.c_[Rs[s],F[s]['b']] for s in F},sd)
if __name__=='__main__':main(sys.argv[1])
