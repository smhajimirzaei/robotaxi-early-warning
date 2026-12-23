import numpy as np,glob
from numpy.lib.format import open_memmap
def trips(f):
    """yield contiguous 1 Hz segments per taxi trip: obs, dist, still-seconds, label, valid, onset times"""
    d=np.load(f);o,m=d['o'],d['m']
    for k in np.unique(m[:,0]):
        i=np.where(m[:,0]==k)[0];t,dist=m[i,1],m[i,2]
        cut=np.where((np.diff(t)!=1)|(np.diff(dist)<-1))[0]+1
        for s in np.split(i,cut):
            if len(s)<60: continue
            D=m[s,2];n=len(s);on=[];j=0
            # onset: first second of a window with <10 m progress over next 90 s
            stuck=np.zeros(n,bool)
            if n>90: stuck[:n-90]=(D[90:]-D[:-90])<10
            on=np.where(stuck&~np.r_[False,stuck[:-1]])[0]
            lab=np.zeros(n,bool)
            for a in on: lab[max(0,a-60):max(0,a-10+1)]=1
            # valid: future fully observed for 60+90 s, currently moving recently (>=10 m in last 20 s), not already stuck, not within 10 s of onset
            val=np.zeros(n,bool);end=n-150
            if end>40: val[40:end]=True
            mv=np.zeros(n,bool);mv[20:]=(D[20:]-D[:-20])>=10;val&=mv&~stuck
            for a in on: val[max(0,a-9):a+1]=0
            yield s,o,m,lab,val,on
