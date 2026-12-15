from __future__ import annotations
import sys,os,json,time,hashlib,traceback,importlib.util
from pathlib import Path
from dataclasses import replace
from datetime import datetime
import numpy as np,torch
from torch import nn
ROOT=Path(__file__).resolve().parent.parent;OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'learning_diagnostic'),str(ROOT/'retrieval_pilot'),str(ROOT/'retrieval_expanded_memory')]
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
ep=module('episodic',ROOT/'episodic_support.py')
od=ep.p.od;ev=ep.p.ev;tm=module('metrics',ROOT/'trajectory_metrics.py')
SEEDS=(120201,120202,120203)
SPLITS={'train':tuple(range(2046150001,2046150017)),'val':tuple(range(2046151001,2046151009)),'dev':tuple(range(2046152001,2046152017))}
DOM=('joint_qr_jump','dynamics_switch','r_heavy_tail');DEL=(0,2,4);STEPS=(0,50,100,200,400,800,1600);BATCH=8
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,obj):
 p=OUT/name;t=p.with_name(p.name+f'.{os.getpid()}.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
 for i in range(200):
  try:os.replace(t,p);return
  except PermissionError:time.sleep(.05)
 raise OSError('write failed')
START=time.monotonic()
def status(stage,done,total,**kw):
 e=time.monotonic()-START;write('progress.json',dict(status='running',stage=stage,completed=done,total=total,elapsed_seconds=round(e,1),eta_seconds=round(e*(total-done)/done,1) if done else None,eta_scope='current stage',updated_at=datetime.now().astimezone().isoformat(),pid=os.getpid(),**kw))
def features(raw,kf,event,estimate):
 n,T,_=raw.shape;power=np.ones((n,2));prev=np.zeros(n);out=[]
 for t in range(T):
  e=event[:,t];fresh=e[:,0]>.5;z=np.where(fresh,e[:,1]/np.sqrt(np.maximum(e[:,2],1e-9)),0.).clip(-8,8)
  lag=prev.copy();power[:,0]=np.where(fresh,.7*power[:,0]+.3*z*z,power[:,0]);power[:,1]=np.where(fresh,.98*power[:,1]+.02*z*z,power[:,1]);prev=np.where(fresh,z,prev)
  out.append(np.column_stack([kf[:,t],estimate[:,t]-kf[:,t],raw[:,t,3],raw[:,t,5],e[:,0],z,lag,np.log1p(power),z*lag]))
 return np.asarray(np.stack(out,axis=1),dtype=np.float32)
class Net(nn.Module):
 def __init__(self,dim):
  super().__init__();self.f=nn.Sequential(nn.Linear(dim,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,2));nn.init.zeros_(self.f[-1].weight);nn.init.zeros_(self.f[-1].bias)
 def forward(self,x):return torch.tanh(self.f(x))
class Adapter(nn.Module):
 def __init__(self,base,net,mu,sd,cap):
  super().__init__();self.base=base;self.net=net;self.mu=mu;self.sd=sd;self.cap=cap
 def initial(self,n):
  self.power=np.ones((n,2));self.prev=np.zeros(n);self.t=0;self.corr=None;return self.base.initial(n)
 def step(self,raw,kf,event,carry):
  d,c,diag=self.base.step(raw,kf,event,carry);r=raw.numpy();k=kf.numpy();e=event.numpy();est=k+self.base.gate(d,raw,self.t).numpy();fresh=e[:,0]>.5;z=np.where(fresh,e[:,1]/np.sqrt(np.maximum(e[:,2],1e-9)),0.).clip(-8,8);lag=self.prev.copy()
  self.power[:,0]=np.where(fresh,.7*self.power[:,0]+.3*z*z,self.power[:,0]);self.power[:,1]=np.where(fresh,.98*self.power[:,1]+.02*z*z,self.power[:,1]);self.prev=np.where(fresh,z,self.prev)
  x=np.column_stack([k,est-k,r[:,3],r[:,5],e[:,0],z,lag,np.log1p(self.power),z*lag]).astype(np.float32)
  self.corr=self.net(torch.from_numpy((x-self.mu)/self.sd)).numpy()*self.cap;self.t+=1
  return d,c,diag
 def gate(self,d,raw,t):return self.base.gate(d,raw,t)+torch.from_numpy(self.corr)
def cfg():
 ep.p.pv.OBSERVER_CFG=replace(ep.p.pv.OBSERVER_CFG,horizon=700,change_tick=450)
 return replace(ep.p.linear.Config(),horizon=700,change_tick=450)
def tape(c,domain,delay,case):
 return od.make_tape(c,domain,delay,case) if domain=='joint_qr_jump' else ep.rec.make_tape(c,domain,delay,case)
def base(seed):return ep.prep.model(seed)
def collect(split,seed):
 c=cfg();xs=[];ys=[];ids=SPLITS[split];ev.CausalSensor=od.AdaptiveSensor
 for dom in DOM:
  for delay in DEL:
   for i in range(0,len(ids),BATCH):
    ts=[tape(c,dom,delay,j) for j in ids[i:i+BATCH]];_,tr=ev.feedback_batch(c,ts,base(seed),return_traces=True)
    f=features(tr['raw'],tr['kf'],tr['event'],tr['estimate']);err=tr['truth']-tr['estimate'];sl=slice(450,700,2)
    xs.append(f[:,sl].reshape(-1,f.shape[-1]));ys.append(err[:,sl].reshape(-1,2))
 return np.concatenate(xs),np.concatenate(ys).astype('float32')
def train(seed,x,y,vx,vy):
 mu=x.mean(0);sd=np.maximum(x.std(0),1e-5);scale=np.maximum(y.std(0),1e-4).astype('float32');cap=3*scale
 device='cuda:0' if torch.cuda.is_available() else 'cpu';torch.manual_seed(seed);net=Net(x.shape[1]).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.05)
 X,Y,VX,VY,C,S=(torch.as_tensor(a,device=device,dtype=torch.float32) for a in ((x-mu)/sd,y,(vx-mu)/sd,vy,cap,scale));gen=torch.Generator(device=device).manual_seed(seed+33);best=float('inf');curve=[];c=cfg()
 for step in range(1601):
  if step in STEPS:
   with torch.no_grad():
    err=(net(VX)*C-VY)/S;val=float(err.square().mean().cpu());curve.append({'step':step,'validation_state_nmse':val})
    if val<best:
     best=val;torch.save({'state_dict':{k:v.cpu() for k,v in net.state_dict().items()},'mu':mu,'sd':sd,'cap':cap,'step':step,'seed':seed},OUT/f'model_{seed}.pt')
  if step==1600:break
  ix=torch.randint(len(X),(512,),device=device,generator=gen);pred=net(X[ix])*C;err=(pred-Y[ix])/S
  du=(c.kp*(pred[:,0]-Y[ix,0])+c.kd*(pred[:,1]-Y[ix,1]))/(c.kp*scale[0]+c.kd*scale[1])
  loss=err.square().mean()+.5*du.square().mean()+.02*(pred/S).square().mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
 write(f'curve_{seed}.json',curve)
def load(seed):
 ck=torch.load(OUT/f'model_{seed}.pt',map_location='cpu',weights_only=False);net=Net(len(ck['mu']));net.load_state_dict(ck['state_dict']);net.eval();return Adapter(base(seed),net,ck['mu'],ck['sd'],ck['cap'])
def main():
 torch.set_num_threads(1)
 if (OUT/'protocol.json').exists():raise RuntimeError('existing frozen run; use new directory')
 paths=[Path(__file__),Path(ep.__file__),Path(od.__file__),Path(ev.__file__),Path(ep.p.linear.__file__)]+[ep.prep.MODELS[s] for s in SEEDS]
 plan={'scope':'development only; G1 protected scenes untouched','seeds':SEEDS,'splits':SPLITS,'domains':DOM,'delays_ms':[0,40,80],'training':'causal continuous bounded state correction to full observer, normalized state MSE plus 0.5 local PD action error and 0.02 correction penalty; 1600 AdamW steps, val-only selection','g1_original':{'tracking_relative_upper_bound':-.05,'control_mean_difference_max':0,'tracking_loss_difference_max':0,'references':['single','adaptive_kf'],'delays_ms':[0,40,80],'independent_scenes':80,'bootstrap_draws':50000,'family_size':6},'sources':{str(p):sha(p) for p in paths},'created_at':datetime.now().astimezone().isoformat(),'note':'new dev IDs; no formal G1 release from this development runner'}
 write('protocol.json',plan);write('protocol_digest.json',{'sha256':sha(OUT/'protocol.json')})
 for j,seed in enumerate(SEEDS):
  status('collect_and_train',j,len(SEEDS),seed=seed);x,y=collect('train',seed);vx,vy=collect('val',seed);train(seed,x,y,vx,vy);status('collect_and_train',j+1,len(SEEDS),seed=seed)
 c=cfg();rows=[];total=len(DOM)*len(DEL)*len(SEEDS)*2;done=0;status('paired_development',0,total)
 for dom in DOM:
  for delay in DEL:
   for seed in SEEDS:
    for arm in ('baseline','continuous'):
     model=base(seed) if arm=='baseline' else load(seed)
     for i in range(0,len(SPLITS['dev']),BATCH):
      ts=[tape(c,dom,delay,k) for k in SPLITS['dev'][i:i+BATCH]];_,tr=ev.feedback_batch(c,ts,model,return_traces=True)
      for n,t in enumerate(ts):
       m=tm.metrics(tr['truth'][n],t.reference,tr['action'][n],start_tick=450,dt=c.dt,threshold=.7,dwell_ticks=25,action_limit=c.max_abs_action)
       if m['numerical_invalid']:raise ValueError('nonfinite rollout')
       rows.append(dict(domain=dom,delay_ms=delay*20,seed=seed,arm=arm,scene=int(t.scenario.seed),**m))
     done+=1;write('partial.json',rows);status('paired_development',done,total,domain=dom,delay_ms=delay*20,seed=seed,arm=arm)
 checks=[]
 for dom in DOM:
  for delay in DEL:
   groups={a:[r for r in rows if r['domain']==dom and r['delay_ms']==delay*20 and r['arm']==a] for a in ('baseline','continuous')};mean=lambda a,k:float(np.mean([r[k] for r in groups[a]]))
   checks.append(dict(domain=dom,delay_ms=delay*20,tracking_relative_difference=mean('continuous','tracking_rmse')/mean('baseline','tracking_rmse')-1,control_difference=mean('continuous','control_integral')-mean('baseline','control_integral'),loss_rate_difference=mean('continuous','tracking_loss')-mean('baseline','tracking_loss')))
 write('result.json',dict(status='completed',scope='paired development versus original dual observer; original G1 also requires single and adaptive KF and independent 80 scenes',checks=checks,rows=rows,protocol_sha256=sha(OUT/'protocol.json')))
 write('progress.json',dict(status='completed',stage='development_complete',completed=total,total=total,eta_seconds=0,elapsed_seconds=round(time.monotonic()-START,1),updated_at=datetime.now().astimezone().isoformat()))
if __name__=='__main__':
 try:main()
 except BaseException as e:write('progress.json',dict(status='failed',error=repr(e),traceback=traceback.format_exc(),updated_at=datetime.now().astimezone().isoformat()));raise
