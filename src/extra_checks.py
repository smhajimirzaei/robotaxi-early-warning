# exploratory: labels from only 8 of 160 runs; and no labels at all
import numpy as np
from test_b import *
J,w=trainidx();q=J[:,2]<8;L={s:load(s)[1] for s in('val','test')};ix={'train':J[q,0].astype(int),**{s:L[s][:,0].astype(int) for s in L}}
R={s:feats(s,ix[s],'fleet') for s in ix};print('events moments',J[q,1].sum())
for sd in range(3):
    G={s:np.load(f'G_{sd}_{s}.npz') for s in ix};g=lambda s,k:G[s][k][q] if s=='train' else G[s][k]
    for s in L:np.save(f'S_Lfree_1.0_{sd}_{s}.npy',G[s]['b'][:,19])
    for nm,f in(('L5tree',lambda s:R[s]),('L5wm',lambda s:np.c_[g(s,'a'),g(s,'b')]),('L5imag',lambda s:np.c_[R[s],g(s,'b')])):
        m=gbt(f('train'),J[q,1],w[q],f('val'),L['val'][:,1],sd)
        for s in L:np.save(f'S_{nm}_1.0_{sd}_{s}.npy',m.predict(f(s),raw_score=True))
