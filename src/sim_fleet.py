# SUMO robotaxi logs. usage: sim.py
import os,sys,subprocess,random,math,numpy as np
from multiprocessing import Pool
import sumo,sumolib
H=sumo.SUMO_HOME;B=os.path.join(H,'bin')
GX,GY=10,6
def net(town):
    f=f'nets/t{town}.net.xml'
    if not os.path.exists(f):
        os.makedirs('nets',exist_ok=True)
        r=random.Random(town)
        subprocess.run(['netgenerate','--rand','--rand.iterations',str(r.randint(45,70)),'--rand.min-distance','80','--rand.max-distance','220','--default.lanenumber',str(r.choice([1,1,2])),
          '--default.speed',str(r.choice([11.1,13.9])),'--tls.guess','true','--tls.guess.threshold',str(r.choice([25,35,45])),'--opposites.guess','true','--no-turnarounds','true','--seed',str(town),'-o',f,'--no-warnings'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    return f
def job(a):
    idx,town,seed,T=a
    import libsumo as L
    r=random.Random(seed);f=net(town);N=sumolib.net.readNet(f)
    E=[e for e in N.getEdges() if e.getLength()>40 and e.allows('passenger')]
    L.start(['sumo','-n',f,'--step-length','0.5','--no-step-log','--no-warnings','--time-to-teleport','400','--seed',str(seed),'--collision.action','none','--lanechange.duration','0','--device.rerouting.probability','0'])
    L.vehicletype.copy('DEFAULT_VEHTYPE','bg');L.vehicletype.setImperfection('bg',.5);L.vehicletype.setParameter('bg','lcOpposite','1')
    L.vehicletype.copy('DEFAULT_VEHTYPE','taxi');L.vehicletype.setTau('taxi',1.8);L.vehicletype.setMinGap('taxi',3.);L.vehicletype.setAccel('taxi',1.8);L.vehicletype.setImperfection('taxi',.1)
    for k,v in dict(lcOpposite=0,lcAssertive=.6,lcCooperative=1.).items(): L.vehicletype.setParameter('taxi',k,str(v))
    L.vehicletype.setParameter('taxi','jmTimegapMinor','2.2')
    EL={e.getID():e.getLength() for e in N.getEdges()}
    BP=[];BK=[]   # 50 m bins: midpoint and (edge,bin)
    for e in N.getEdges():
        n_=max(1,int(math.ceil(e.getLength()/50)))
        for b_ in range(n_):
            BP.append(sumolib.geomhelper.positionAtShapeOffset(e.getShape(),min(e.getLength()*.999,(b_*50+min(e.getLength(),(b_+1)*50))/2)));BK.append((e.getID(),b_))
    BP=np.array(BP)[:,:2];BI={k:i for i,k in enumerate(BK)};BM=np.zeros((len(BK),3),np.float32);BT=np.full(len(BK),-1e9);fs={};ls={}
    LM=sum(e.getLength()*e.getLaneNumber() for e in E)/1000
    dens=r.uniform(3,11);want=int(dens*LM);blk=r.uniform(.4,1.6)*LM/3600*3  # double-parking events per second
    nt=12;n=0;log=[];still={};taxis=[f'x{i}' for i in range(nt)]
    def add(v,t):
        nonlocal n
        for _ in range(6):
            a,b=r.choice(E),r.choice(E)
            rt=L.simulation.findRoute(a.getID(),b.getID(),t)
            if len(rt.edges)>=3:
                rid=f'r{n}';n+=1;L.route.add(rid,rt.edges)
                try:L.vehicle.add(v,rid,t,departLane='best',departSpeed='0',departPos='random_free')
                except Exception:return False
                return True
        return False
    present=set()
    for s in range(int(T*2)):
        now=L.simulation.getTime()
        if s%2==0:
            ids=L.vehicle.getIDList();bg=[i for i in ids if i[0]=='b']
            for _ in range(min(12 if s<200 else 3,max(0,want-len(bg)))): add(f'b{n}','bg')
            live=set(ids)|set(L.simulation.getPendingVehicles()) if hasattr(L.simulation,'getPendingVehicles') else set(ids)
            for x in taxis:
                if x not in live:add(x,'taxi')
            if s%20==0:
                for x in taxis:   # taxis roam: extend the route before it ends
                    if x in live and x in ids:
                        try:
                            R=L.vehicle.getRoute(x);i=L.vehicle.getRouteIndex(x)
                            if len(R)-i<=5 and not L.vehicle.getRoadID(x).startswith(':'):
                                q=L.simulation.findRoute(R[-1],r.choice(E).getID(),'taxi').edges
                                if len(q)>1:L.vehicle.setRoute(x,list(R[i:])+list(q[1:]))
                        except Exception:pass
            if bg and r.random()<blk:
                v=r.choice(bg)
                try:
                    e=L.vehicle.getRoadID(v);p=L.vehicle.getLanePosition(v);l=L.vehicle.getLaneID(v)
                    if not e.startswith(':'):
                        ln=L.lane.getLength(l);q=p+25
                        if q<ln-12:L.vehicle.setStop(v,e,q,L.vehicle.getLaneIndex(v),duration=min(1500,r.lognormvariate(math.log(110),1.0)))
                except Exception:pass
            pos={};EV={};EV2={}
            for v in ids:
                sp=L.vehicle.getSpeed(v);still[v]=(still.get(v,0)+1) if sp<.3 else 0;pos[v]=(*L.vehicle.getPosition(v),sp,L.vehicle.getAngle(v));EV2.setdefault(L.vehicle.getRoadID(v),[]).append((L.vehicle.getLanePosition(v),sp,still[v],v));EV.setdefault(L.vehicle.getRoadID(v),[]).append((L.vehicle.getLanePosition(v),sp,still[v],float(L.vehicle.getStopState(v)&1)))
            if s>=240 and ids:
                V=list(pos);P=np.array([pos[v] for v in V]);S=np.array([still[v] for v in V])
                seen=set();sb=set()
                for x in taxis:
                    if x not in pos: continue
                    X,Y,sp,an=pos[x];h=math.radians(90-an);c,sn=math.cos(h),math.sin(h)
                    for Q,out in ((P[:,:2],seen),(BP,sb)):
                        dx,dy=Q[:,0]-X,Q[:,1]-Y;fx=dx*c+dy*sn;fy=-dx*sn+dy*c;out.update(np.where((fx>-20)&(fx<80)&(abs(fy)<15))[0].tolist())
                for i in seen:
                    v=V[i]
                    if now-ls.get(v,-99)>2.5:fs[v]=now
                    ls[v]=now
                cont={}
                for ee,q_ in EV2.items():
                    for (p_,s_,st_,v) in q_:
                        if ls.get(v)==now:
                            a_=cont.setdefault((ee,int(p_//50)),[0,0.,0.]);a_[0]+=1;a_[1]+=s_/10;a_[2]=max(a_[2],min(st_,now-fs[v],300)/30)
                for i in sb:BT[i]=now;BM[i]=cont.get(BK[i],(0,0,0))
                for k,x in enumerate(taxis):
                    if x not in pos: continue
                    X,Y,sp,an=pos[x];h=math.radians(90-an);c,sn=math.cos(h),math.sin(h)
                    dx,dy=P[:,0]-X,P[:,1]-Y;fx=dx*c+dy*sn;fy=-dx*sn+dy*c
                    m=(fx>-20)&(fx<80)&(abs(fy)<15)&(np.array(V)!=x)
                    g=np.zeros((4,GX,GY),np.float32);gi=((fx[m]+20)//10).astype(int);gj=((fy[m]+15)//5).astype(int)
                    hd=np.cos(np.radians(P[m,3]-an))
                    np.add.at(g[0],(gi,gj),1);np.add.at(g[1],(gi,gj),P[m,2]/10*hd);np.maximum.at(g[2],(gi,gj),np.minimum(S[m],120)/30.);np.add.at(g[3],(gi,gj),hd)
                    e=L.vehicle.getRoadID(x);lp=L.vehicle.getLanePosition(x);la=L.vehicle.getLaneID(x);ll=L.lane.getLength(la)
                    tl=L.vehicle.getNextTLS(x);ld=L.vehicle.getLeader(x,80.)
                    tst=[0,0,0,1] if not tl or tl[0][2]>80 else [float(tl[0][3] in 'rRu'),float(tl[0][3] in 'yY'),float(tl[0][3] in 'gG'),0]
                    lk=L.vehicle.getNextLinks(x) if hasattr(L.vehicle,'getNextLinks') else []
                    prio=float(lk[0][1]) if lk and len(lk[0])>1 else 1.
                    lsp,lst,lga=(0,0,1.) if not ld or ld[0]=='' or ld[0] not in pos else (pos[ld[0]][2]/10,min(still[ld[0]],120)/30.,ld[1]/80)
                    ego=[sp/10,min(still[x],120)/30.,min(ll-lp,200)/100,L.edge.getLaneNumber(e)-1,float(e[0]==':'),prio,*tst,(min(tl[0][2],200)/100 if tl else 2.),lsp,lst,lga,float(bool(ld) and ld[0]!=''),L.lane.getMaxSpeed(la)/10]
                    ex=np.zeros((12,4),np.float32);fl=np.zeros((12,5),np.float32);fl[:,3]=10.;R=L.vehicle.getRoute(x);ri=L.vehicle.getRouteIndex(x);base=0. if e[0]==':' else -lp
                    for ee in (R[ri:] if e[0]!=':' else R[ri+1:]):
                        if base>600:break
                        for (p_,s_,st_,pk) in EV.get(ee,()):
                            q_=base+p_
                            if 0<q_<600:
                                b_=int(q_//50);ex[b_,0]+=1;ex[b_,1]+=s_/10;ex[b_,2]=max(ex[b_,2],min(st_,300)/30);ex[b_,3]+=pk
                        for b_ in range(max(1,int(math.ceil(EL[ee]/50)))):
                            i_=BI.get((ee,b_));md=base+min(b_*50+25,EL[ee])
                            if i_ is not None and 0<md<600:
                                j_=int(md//50);ag=now-BT[i_]
                                if ag<1e6:
                                    fl[j_,0]+=BM[i_,0];fl[j_,1]+=BM[i_,1];fl[j_,2]=max(fl[j_,2],BM[i_,2]);fl[j_,3]=min(ag,600)/60 if fl[j_,4]==0 else max(fl[j_,3],min(ag,600)/60);fl[j_,4]=1
                        base+=EL[ee]
                    log.append((k,now,L.vehicle.getDistance(x),L.vehicle.getRouteIndex(x),np.r_[ego,g.ravel()].astype(np.float16),np.r_[ex.ravel(),fl.ravel()].astype(np.float16)))
        L.simulationStep()
    L.close()
    o=np.array([l[4] for l in log]);m=np.array([l[:4] for l in log],np.float32);np.savez_compressed(f'logs3/{idx}.npz',o=o,ex=np.array([l[5] for l in log]),m=m,town=town,seed=seed,dens=dens);return idx,town,len(o),round(dens,1),round(LM,1)
if __name__=='__main__':
    os.makedirs('logs3',exist_ok=True);T=int(sys.argv[2]);
    J=eval(sys.argv[1])
    J=[(*j,T) for j in J]
    for t in sorted({j[1] for j in J}): net(t)
    with Pool(4,maxtasksperchild=1) as p:
        for q in p.imap_unordered(job,J): print(*q,flush=True)
