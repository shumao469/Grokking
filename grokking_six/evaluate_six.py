from __future__ import annotations
import os,sys,time,json,hashlib,traceback,importlib.util
from pathlib import Path
from datetime import datetime
import numpy as np,torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
P=Path(os.environ.get('GROKKING_RUN_DIR',str(ROOT/'runs'/'six'))).resolve()
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path)
 m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m)
 return m
train=module('grokking_six_train_eval',HERE/'run.py')
r=train.r
START=time.monotonic()
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,obj):
 p=P/name;tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
 for _ in range(200):
  try:os.replace(tmp,p);return
  except PermissionError:time.sleep(.05)
 raise OSError('atomic save failed')
def progress(done,total,**kw):
 e=time.monotonic()-START
 save('eval_progress.json',dict(status='running',stage='closed_loop',completed=done,total=total,elapsed_seconds=round(e,1),eta_seconds=round(e*(total-done)/done,1) if done else None,updated_at=datetime.now().astimezone().isoformat(),pid=os.getpid(),**kw))
def load(arm,seed,entry):
 path=Path(entry)
 if not path.is_absolute():path=P/path
 ck=torch.load(path,map_location='cpu',weights_only=False)
 if int(ck['seed'])!=int(seed):raise ValueError('checkpoint seed mismatch')
 net=train.build_net(len(ck['mu']),arm);net.load_state_dict(ck['state_dict']);net.eval()
 return r.Adapter(r.base(seed),net,ck['mu'],ck['sd'],ck['cap']),digest(path)
def main():
 torch.set_num_threads(1)
 if (P/'evaluation.json').exists():raise RuntimeError('evaluation already exists')
 sel=json.loads((P/'selection.json').read_text(encoding='utf8'))
 methods=sel['methods'];seeds=[int(s) for s in sel['seeds']]
 arms=['observer']+methods
 if len(methods)!=len(set(methods)) or 'observer' in methods:raise ValueError('invalid methods')
 ids=tuple(range(2246203001,2246203013))
 domains=('joint_qr_jump','dynamics_switch','r_heavy_tail');delays=(0,2,4)
 sources={str(Path(__file__)):digest(Path(__file__)),str(HERE/'run.py'):digest(HERE/'run.py'),str(P/'selection.json'):digest(P/'selection.json'),str(Path(r.__file__)):digest(Path(r.__file__))}
 for arm in methods:
  for seed in seeds:
   path=Path(sel['checkpoints'][arm][str(seed)])
   if not path.is_absolute():path=P/path
   sources[str(path)]=digest(path)
 spec=dict(scope='fresh scene developmental closed-loop evaluation; no protected holdout or G1 confirmation',ids=ids,domains=domains,delays_ms=[0,40,80],seeds=seeds,arms=arms,metrics=['tracking_rmse','control_integral','tracking_loss'],bootstrap='scene-level paired descriptive 95% intervals, seed means within each scene, no multiplicity adjustment',sources=sources)
 save('evaluation_protocol.json',spec)
 cfg=r.cfg();r.ev.CausalSensor=r.od.AdaptiveSensor;rows=[];done=0;total=len(domains)*len(delays)*len(seeds)*len(arms)
 progress(0,total)
 for dom in domains:
  for delay in delays:
   for seed in seeds:
    for arm in arms:
     model,ckhash=(r.base(seed),None) if arm=='observer' else load(arm,seed,sel['checkpoints'][arm][str(seed)])
     for start in range(0,len(ids),r.BATCH):
      batch=ids[start:start+r.BATCH];ts=[r.tape(cfg,dom,delay,k) for k in batch]
      with torch.inference_mode():_,tr=r.ev.feedback_batch(cfg,ts,model,return_traces=True)
      for i,tape in enumerate(ts):
       m=r.tm.metrics(tr['truth'][i],tape.reference,tr['action'][i],start_tick=450,dt=cfg.dt,threshold=.7,dwell_ticks=25,action_limit=cfg.max_abs_action)
       if m['numerical_invalid']:raise ValueError('invalid rollout')
       rows.append(dict(domain=dom,delay_ms=delay*20,seed=seed,arm=arm,scene=int(tape.scenario.seed),checkpoint_sha256=ckhash,**m))
     done+=1;save('evaluation_partial.json',rows);progress(done,total,domain=dom,delay_ms=delay*20,seed=seed,arm=arm)
 summary=[];gen=np.random.default_rng(2246203);draw=gen.integers(0,len(ids),(10000,len(ids)))
 for dom in domains:
  for delay in delays:
   selected=[v for v in rows if v['domain']==dom and v['delay_ms']==delay*20]
   for arm in methods:
    d={}
    for field in ('tracking_rmse','control_integral','tracking_loss'):
     def vals(a):
      return np.array([np.mean([q[field] for q in selected if q['arm']==a and q['scene']==scene]) for scene in ids])
     a,b=vals(arm),vals('observer');delta=a-b
     d[field]=dict(mean=float(a.mean()),observer=float(b.mean()),difference=float(delta.mean()),interval=np.quantile(delta[draw].mean(1),[.025,.975]).tolist())
     if field=='tracking_rmse':d[field]['relative_change']=float(a.mean()/b.mean()-1)
    summary.append(dict(domain=dom,delay_ms=delay*20,arm=arm,**d))
 save('evaluation.json',dict(status='completed',scope=spec['scope'],evaluation_protocol_sha256=digest(P/'evaluation_protocol.json'),cells=summary,rows=rows))
 save('eval_progress.json',dict(status='completed',stage='closed_loop',completed=total,total=total,elapsed_seconds=round(time.monotonic()-START,1),eta_seconds=0,updated_at=datetime.now().astimezone().isoformat()))
if __name__=='__main__':
 try:main()
 except BaseException as e:
  save('eval_progress.json',dict(status='failed',error=repr(e),traceback=traceback.format_exc(),updated_at=datetime.now().astimezone().isoformat()))
  raise
