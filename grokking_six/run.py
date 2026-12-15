import sys,os,json,time,hashlib,traceback,importlib.util,subprocess
from pathlib import Path
from datetime import datetime
import numpy as np,torch
from torch import nn
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
P=Path(os.environ.get('GROKKING_RUN_DIR', str(ROOT/'runs'/'six'))).resolve()
P.mkdir(parents=True,exist_ok=True)
os.environ['GROKKING_RUN_DIR']=str(P)
s=importlib.util.spec_from_file_location('base_six',ROOT/'continuous_correction_aligned/run.py');r=importlib.util.module_from_spec(s);sys.modules[s.name]=r;s.loader.exec_module(r)
SEEDS=r.SEEDS;STEPS=(0,100,200,400,800,1600);TRAIN_ARMS=('continuous','physics','mechanism_trigger','validation_trigger','plasticity','gated_adaptive')
METHODS=('continuous','physics','mechanism_trigger','mechanism_select','plasticity','gated_adaptive','validation_trigger')
START=time.monotonic()
class Gate(nn.Module):
 def __init__(self,dim):
  super().__init__();self.net=r.Net(dim);self.gate=nn.Sequential(nn.Linear(dim,16),nn.Tanh(),nn.Linear(16,1),nn.Sigmoid())
 def forward(self,z):return self.net(z)*self.gate(z)
def build_net(dim,arm):return Gate(dim) if arm=='gated_adaptive' else r.Net(dim)
def save(n,obj):
 p=P/n;t=P/(n+'.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
 for _ in range(200):
  try:os.replace(t,p);return
  except PermissionError:time.sleep(.05)
 raise OSError('atomic write failed')
def status(stage,n,total,**kw):
 e=time.monotonic()-START;save('progress.json',dict(status='running',stage=stage,completed=n,total=total,elapsed_seconds=round(e,1),pid=os.getpid(),updated_at=datetime.now().astimezone().isoformat(),**kw))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def train(seed,arm,x,y,vx,vy,ox,oy):
 mu=x.mean(0);sd=np.maximum(x.std(0),1e-5);scale=np.maximum(y.std(0),1e-4).astype('float32');cap=3*scale
 device='cuda:'+str((list(SEEDS).index(seed))%2) if torch.cuda.device_count()>1 else ('cuda:0' if torch.cuda.is_available() else 'cpu')
 torch.manual_seed(seed);net=build_net(x.shape[1],arm).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.05)
 X,Y,VX,VY,OX,OY,C,S,M,D=(torch.as_tensor(a,device=device,dtype=torch.float32) for a in ((x-mu)/sd,y,(vx-mu)/sd,vy,(ox-mu)/sd,oy,cap,scale,mu,sd))
 gen=torch.Generator(device=device).manual_seed(seed+33);curve=[];active=False;prev=None;cfg=r.cfg()
 for step in range(1601):
  if step in STEPS:
   with torch.no_grad():
    def scores(A,B):
     pred=net(A)*C;return float(((pred-B)/S).square().mean().cpu())
    va=scores(VX,VY);oo=scores(OX,OY);tr=scores(X[:min(4096,len(X))],Y[:min(4096,len(Y))]);z=VX[:min(4096,len(VX))];q=z.clone();q[:,4]+=.04/float(sd[4]);age=float((((net(q)-net(z))*C)[:,0]/S[0]).square().mean().cpu())
    if arm=='mechanism_trigger' and step>=200 and age>.0002:active=True
    if arm=='validation_trigger' and step>=200 and prev is not None and va>=prev*.995:active=True
    prev=va
    curve.append(dict(step=step,train_nmse=tr,validation_nmse=va,ood_80ms_nmse=oo,age_response=age,trigger_active=active))
    torch.save({'state_dict':{k:v.detach().cpu().clone() for k,v in net.state_dict().items()},'mu':mu,'sd':sd,'cap':cap,'step':step,'seed':seed,'arm':arm},P/f'{arm}_{seed}_step_{step}.pt')
    save(f'curve_{arm}_{seed}.json',curve)
  if step==1600:break
  ix=torch.randint(len(X),(512,),device=device,generator=gen);ix=torch.where(ix%125==124,ix-1,ix)
  z=X[ix];z2=X[ix+1];pred=net(z)*C;pred2=net(z2)*C;err=(pred-Y[ix])/S
  du=(cfg.kp*(pred[:,0]-Y[ix,0])+cfg.kd*(pred[:,1]-Y[ix,1]))/(cfg.kp*scale[0]+cfg.kd*scale[1])
  raw=z*D+M;raw2=z2*D+M
  pos=raw[:,0]+raw[:,2]+pred[:,0];vel=raw[:,1]+raw[:,3]+pred[:,1];pos2=raw2[:,0]+raw2[:,2]+pred2[:,0]
  physical=((pos2-pos-.04*vel)/S[0]).square().mean()
  weight=.2 if arm in ('physics','gated_adaptive') or (arm in ('mechanism_trigger','validation_trigger') and active) else 0.
  if arm=='plasticity' and step==800:
   for group in opt.param_groups:group['lr']=.0002;group['weight_decay']=.001
  loss=err.square().mean()+.5*du.square().mean()+.02*(pred/S).square().mean()+weight*physical
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
 return curve
def main():
 torch.set_num_threads(1)
 if (P/'protocol.json').exists():raise RuntimeError('existing protocol')
 r.SPLITS={'train':tuple(range(2246200001,2246200013)),'val':tuple(range(2246201001,2246201009)),'dev':tuple(range(2246202001,2246202009))}
 deps=[Path(__file__),Path(r.__file__),Path(r.ep.__file__)]+[r.ep.prep.MODELS[s] for s in SEEDS]
 save('protocol.json',dict(scope='development; no original G1 or protected holdout',seeds=SEEDS,splits=r.SPLITS,train_delays_ms=[0,40],ood_development_delay_ms=80,methods=list(METHODS),control='validation_trigger',steps=list(STEPS),training='same init, minibatches, 1600 updates per arm; gated arm adds gate parameters',physical='fixed chronological 40ms between sampled training points; penalize predicted position difference minus current velocity times 0.04 seconds, approximate kinematics with noise/acceleration; true simulator state used only for training loss labels',mechanism_trigger='age response on validation >0.0002 at >=200 updates activates kinematic loss, fixed thereafter',validation_trigger='validation NMSE fails 0.5 percent improvement at >=200 activates loss',mechanism_select='continuous checkpoints within 1 percent of best validation NMSE choose smallest age response',plasticity='after step 800 lower LR and weight decay',gated_adaptive='causal feature conditioned learnable sigmoid gate on residual plus kinematic auxiliary; shared PD controller, not RL',sources={str(p):sha(p) for p in deps}))
 selections={a:{} for a in METHODS};done=0
 for seed in SEEDS:
  status('collect',list(SEEDS).index(seed),len(SEEDS),seed=seed)
  r.DEL=(0,2);x,y=r.collect('train',seed);vx,vy=r.collect('val',seed)
  r.DEL=(4,);ox,oy=r.collect('dev',seed)
  for arm in TRAIN_ARMS:
   status('train',done,len(SEEDS)*len(TRAIN_ARMS),seed=seed,arm=arm)
   c=train(seed,arm,x,y,vx,vy,ox,oy);best=min(c,key=lambda v:v['validation_nmse'])
   selections[arm][str(seed)]=str(P/f'{arm}_{seed}_step_{best["step"]}.pt')
   if arm=='continuous':
    choices=[v for v in c if v['validation_nmse']<=best['validation_nmse']*1.01]
    mech=min(choices,key=lambda v:(v['age_response'],v['validation_nmse']))
    selections['mechanism_select'][str(seed)]=str(P/f'continuous_{seed}_step_{mech["step"]}.pt')
   done+=1;status('train',done,len(SEEDS)*len(TRAIN_ARMS),seed=seed,arm=arm)
 save('selection.json',dict(methods=METHODS,seeds=SEEDS,checkpoints=selections))
 status('evaluation_start',0,1)
 p=subprocess.run([sys.executable,'-B',str(HERE/'evaluate_six.py')],cwd=str(P))
 if p.returncode:raise RuntimeError('evaluation failed exit '+str(p.returncode))
 save('progress.json',dict(status='completed',stage='complete',elapsed_seconds=round(time.monotonic()-START,1),updated_at=datetime.now().astimezone().isoformat()))
if __name__=='__main__':
 try:main()
 except BaseException as e:save('progress.json',dict(status='failed',error=repr(e),traceback=traceback.format_exc()));raise
