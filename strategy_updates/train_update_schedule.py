import os,sys,time,json,hashlib,traceback,importlib.util
from pathlib import Path
from datetime import datetime
import numpy as np,torch
ROOT=Path(__file__).resolve().parent.parent
P=Path(os.environ.get('GROKKING_FACTORIAL_DIR',str(ROOT/'runs'/'update_schedule'))).resolve()
P.mkdir(parents=True,exist_ok=True)
s=importlib.util.spec_from_file_location('base_factor',ROOT/'continuous_correction_aligned_20261215/run.py');r=importlib.util.module_from_spec(s);sys.modules[s.name]=r;s.loader.exec_module(r)
SEEDS=r.SEEDS;ARMS=('unchanged','lr_only','decay_only','both');IDS=tuple(range(2257323001,2257323013));STEPS=(0,100,200,400,800,1200,1600);START=time.monotonic()
r.SPLITS={'train':tuple(range(2257320001,2257320013)),'val':tuple(range(2257321001,2257321009))}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
 p=P/n;q=P/(n+'.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf8')
 for _ in range(200):
  try:os.replace(q,p);return
  except PermissionError:time.sleep(.05)
 raise OSError('write error')
def status(stage,n,total,**kw):
 e=time.monotonic()-START;save('progress.json',dict(status='running',stage=stage,completed=n,total=total,elapsed_seconds=round(e,1),updated_at=datetime.now().astimezone().isoformat(),pid=os.getpid(),**kw))
def train(seed,arm,x,y,vx,vy):
 mu=x.mean(0);sd=np.maximum(x.std(0),1e-5);scale=np.maximum(y.std(0),1e-4).astype('float32');cap=3*scale
 device='cuda:'+str(list(SEEDS).index(seed)%2) if torch.cuda.device_count()>1 else ('cuda:0' if torch.cuda.is_available() else 'cpu')
 torch.manual_seed(seed);net=r.Net(x.shape[1]).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.05)
 X,Y,VX,VY,C,S=(torch.as_tensor(a,device=device,dtype=torch.float32) for a in ((x-mu)/sd,y,(vx-mu)/sd,vy,cap,scale))
 gen=torch.Generator(device=device).manual_seed(seed+33);cfg=r.cfg();curve=[]
 for step in range(1601):
  if step in STEPS:
   with torch.inference_mode():
    pred=net(VX)*C;val=float(((pred-VY)/S).square().mean().cpu());tr=float(((net(X[:4096])*C-Y[:4096])/S).square().mean().cpu())
   curve.append(dict(step=step,train_nmse=tr,validation_nmse=val));torch.save(dict(state_dict={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},mu=mu,sd=sd,cap=cap,seed=seed,arm=arm,step=step),P/f'{arm}_{seed}_{step}.pt');save(f'curve_{arm}_{seed}.json',curve)
  if step==1600:break
  if step==800:
   for g in opt.param_groups:
    if arm in ('lr_only','both'):g['lr']=.0002
    if arm in ('decay_only','both'):g['weight_decay']=.001
  ix=torch.randint(len(X),(512,),device=device,generator=gen);pred=net(X[ix])*C;err=(pred-Y[ix])/S
  du=(cfg.kp*(pred[:,0]-Y[ix,0])+cfg.kd*(pred[:,1]-Y[ix,1]))/(cfg.kp*scale[0]+cfg.kd*scale[1])
  loss=err.square().mean()+.5*du.square().mean()+.02*(pred/S).square().mean()
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
def model(seed,arm):
 c=torch.load(P/f'{arm}_{seed}_1600.pt',map_location='cpu',weights_only=False);net=r.Net(len(c['mu']));net.load_state_dict(c['state_dict']);net.eval();return r.Adapter(r.base(seed),net,c['mu'],c['sd'],c['cap'])
def main():
 torch.set_num_threads(1)
 if (P/'protocol.json').exists():raise RuntimeError('existing protocol')
 paths=[Path(__file__),Path(r.__file__)]+[r.ep.prep.MODELS[s] for s in SEEDS]
 save('protocol.json',dict(scope='development factorial; no G1 or protected holdout',training_splits=r.SPLITS,test_ids=IDS,seeds=SEEDS,arms=ARMS,steps=STEPS,delays_train_ms=[0,40],test_delays_ms=[0,40,80],domains=r.DOM,design='same initialization and minibatch sequence within seed; 800th checkpoint before changes; 2x2 post-800 factors learning rate .0005/.0002 and AdamW decay .05/.001, fixed 1600 for all; 80ms unseen during training',test='pair same exogenous tape with independent feedback, 12 scenes, 3 seeds',sources={str(p):sha(p) for p in paths}))
 n=0
 for seed in SEEDS:
  status('collect',list(SEEDS).index(seed),3,seed=seed);r.DEL=(0,2);x,y=r.collect('train',seed);vx,vy=r.collect('val',seed)
  for arm in ARMS:
   status('train',n,len(SEEDS)*len(ARMS),seed=seed,arm=arm);train(seed,arm,x,y,vx,vy);n+=1;status('train',n,len(SEEDS)*len(ARMS),seed=seed,arm=arm)
 cfg=r.cfg();r.ev.CausalSensor=r.od.AdaptiveSensor;rows=[];n=0;total=len(r.DOM)*3*len(SEEDS)*len(ARMS)
 for dom in r.DOM:
  for delay in (0,2,4):
   for seed in SEEDS:
    for arm in ARMS:
     net=model(seed,arm)
     for i in range(0,len(IDS),r.BATCH):
      ts=[r.tape(cfg,dom,delay,k) for k in IDS[i:i+r.BATCH]]
      with torch.inference_mode():_,tr=r.ev.feedback_batch(cfg,ts,net,return_traces=True)
      for j,t in enumerate(ts):
       met=r.tm.metrics(tr['truth'][j],t.reference,tr['action'][j],start_tick=450,dt=cfg.dt,threshold=.7,dwell_ticks=25,action_limit=cfg.max_abs_action)
       if met['numerical_invalid']:raise ValueError('invalid rollout')
       rows.append(dict(domain=dom,delay_ms=delay*20,seed=seed,arm=arm,scene=int(t.scenario.seed),**met))
     n+=1;save('partial.json',rows);status('evaluation',n,total,domain=dom,delay_ms=delay*20,seed=seed,arm=arm)
 save('result.json',dict(status='completed',scope='development only, paired by scene',rows=rows,protocol_sha256=sha(P/'protocol.json')))
 save('progress.json',dict(status='completed',stage='complete',elapsed_seconds=round(time.monotonic()-START,1),updated_at=datetime.now().astimezone().isoformat()))
if __name__=='__main__':
 try:main()
 except BaseException as e:save('progress.json',dict(status='failed',error=repr(e),traceback=traceback.format_exc()));raise
