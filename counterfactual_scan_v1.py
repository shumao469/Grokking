from __future__ import annotations
import os, sys, json, time, argparse, hashlib, tempfile, traceback
from pathlib import Path
from datetime import datetime, timezone
os.environ['OMP_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'; os.environ['PYTHONDONTWRITEBYTECODE']='1'
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
import numpy as np
import torch
from torch import nn
import linear, factorial_events as ev, factorial_model as fm
from dataclasses import replace

class ContextObserver(nn.Module):
    def __init__(self,mode,cfg,norm):
        super().__init__(); self.mode=mode; self.cfg=cfg
        self.core=fm.FactorialObserver('fixed_tau_fixed_gain' if mode=='fixed' else 'fixed_tau_adaptive_gain',cfg,norm)
        if mode=='dual':
            self.fast=nn.GRUCell(7,8); self.slow=nn.GRUCell(8,8)
            self.fast_tau=nn.Linear(7,1); self.slow_tau=nn.Linear(8,1)
            self.fast_gate=nn.Linear(7,1); self.slow_gate=nn.Linear(8,1)
            self.fast_head=nn.Linear(8,2); self.slow_head=nn.Linear(8,2)
        elif mode=='single':
            self.single=nn.GRUCell(15,16); self.head=nn.Linear(16,2)
        if mode=='single':
            nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        if mode=='dual':
            for layer in (self.fast_head,self.slow_head):
                nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
    def initial(self,n):
        carry=self.core.initial(n)
        return carry, self.core.raw_scale.new_zeros(n,8),self.core.raw_scale.new_zeros(n,8),self.core.raw_scale.new_zeros(n,16)
    def gate(self,delta,raw,tick):return self.core.gate(delta,raw,tick)
    def step(self,raw,kf,event,carry):
        core,fast,slow,single=carry
        old_h,prev_kf,hist,flags=core
        delta,new_core,diag=self.core.step(raw,kf,event,core)
        if self.mode in ('single','dual'):
            accepted=event[:,0:1]
            z=torch.where(accepted>0.5,event[:,1:2]/event[:,2:3].clamp_min(1e-9).sqrt(),torch.zeros_like(accepted)).clamp(-8,8)
            obs=torch.cat((torch.tanh(z),torch.tanh(event[:,3:4]/.2),event[:,0:1],event[:,5:6],torch.tanh(event[:,4:5]),torch.tanh(hist[:,:2])),dim=-1)
            dyn=torch.cat((torch.tanh(prev_kf),torch.tanh(raw[:,5:6]/self.core.raw_scale[5]),torch.tanh(hist)),dim=-1)
            if getattr(self,'context_clamp',False):
                obs=torch.zeros_like(obs);dyn=torch.zeros_like(dyn)
            dt=raw[:,4:5].clamp(min=0,max=.2)
            if self.mode=='dual':
                tau_fast=.03+.27*torch.sigmoid(self.fast_tau(obs))
                tau_slow=.30+1.20*torch.sigmoid(self.slow_tau(dyn))
                rf=torch.exp(-dt/tau_fast); rs=torch.exp(-dt/tau_slow)
                candidate=self.fast(obs,fast)
                fast=torch.where(accepted>.5,rf*fast+(1-rf)*candidate,rf*fast)
                slow=rs*slow+(1-rs)*self.slow(dyn,slow)
                fast_delta=.25*torch.sigmoid(self.fast_gate(obs))*torch.tanh(self.fast_head(fast))
                slow_delta=.25*torch.sigmoid(self.slow_gate(dyn))*torch.tanh(self.slow_head(slow))
            else:
                rate=torch.exp(-dt/.25)
                single=rate*single+(1-rate)*self.single(torch.cat((obs,dyn),-1),single)
                zctx=single
            cap=self.core.residual_cap
            correction=fast_delta+slow_delta if self.mode=='dual' else .5*torch.tanh(self.head(zctx))
            delta=torch.maximum(torch.minimum(delta+cap*correction,cap),-cap)
        return delta,(new_core,fast,slow,single),diag
    def forward(self,raw,kf,event,start_tick=None):
        carry=self.initial(raw.shape[0]); offset=torch.zeros(raw.shape[0],device=raw.device,dtype=torch.int64) if start_tick is None else start_tick
        result=[]
        for i in range(raw.shape[1]):
            d,carry,_=self.step(raw[:,i],kf[:,i],event[:,i],carry)
            result.append(self.gate(d,raw[:,i],offset+i))
        return torch.stack(result,1)

CFG=linear.Config()
# The filter hypothesis grid is fixed independently of the plant's unknown stress parameters.
OBSERVER_CFG=linear.Config()
_ORIGINAL_ADAPTIVE_KF=linear.AdaptiveKF
def _frozen_adaptive_kf(_plant_cfg):
    return _ORIGINAL_ADAPTIVE_KF(OBSERVER_CFG)
linear.AdaptiveKF=_frozen_adaptive_kf
TRAIN_IDS=tuple(range(9950001,9950005))
EVAL_IDS=tuple(range(9955001,9955017))
REGIMES=('q_up','r_up','ab_switch');DELAYS=(0,2,4)

def atomic_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    # Windows readers may briefly hold the destination without delete sharing.
    # Keep the complete temporary file and retry replacement; never truncate the target.
    for attempt in range(300):
        try:
            os.replace(temp,path)
            break
        except PermissionError:
            if attempt == 299:
                raise
            time.sleep(.05)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def closed_history(cfg,tape):
    row=linear.rollout(cfg,tape,method='adaptive_kf',closed_loop=True)
    event=np.zeros((cfg.horizon,len(ev.EVENT_FEATURES)),dtype=np.float32)
    used=set()
    for p in row['event_records']:
        a,c=p['arrival_tick'],p['source_tick']
        if not 0<=c<=a<cfg.horizon or a in used:raise ValueError('Invalid causal packet event')
        used.add(a)
        event[a]=[1.,p['innovation'],p['innovation_var'],(a-c)*cfg.dt,p['quality'],p['quality_present']]
    if not np.array_equal(event[:,0]!=0,row['fresh']):raise ValueError('fresh mismatch')
    return {**row,'event':event}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=('gain','single','dual','dual_task','adaptive_kf','huber_kf'),required=True)
    ap.add_argument('--effort-weight',type=float,choices=(0.4,0.8,1.2),default=0.8);ap.add_argument('--seed',type=int,default=99501);ap.add_argument('--device',default='cuda:0');ap.add_argument('--steps',type=int,default=192)
    ap.add_argument('--backbone',choices=('fixed','adaptive'),default='adaptive');ap.add_argument('--objective',choices=('state_pd','state_effort','state_only','counterfactual','counterfactual_guard','constrained_scan'),default='state_effort');ap.add_argument('--out',type=Path,required=True);ap.add_argument('--eval-scenarios',type=int,default=16);args=ap.parse_args()
    if not 1<=args.eval_scenarios<=16: raise ValueError('eval scenarios must be 1 to 16')
    if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    args.out.mkdir(parents=True,exist_ok=True); start=time.monotonic(); info=args.out/'progress.json'
    def status(stage,done,total,**kw):
        elapsed=time.monotonic()-start
        atomic_json(info,{'status':'running','stage':stage,'completed':done,'total':total,'elapsed_seconds':round(elapsed,2),'updated_at':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),'arm':args.arm,'seed':args.seed,'device':args.device,**kw})
    status('prepare',0,1)
    if args.backbone != 'adaptive':raise ValueError('this development comparison uses adaptive backbone')
    cfg=fm.FactorialConfig(optimizer_steps=args.steps)
    model=None
    if args.arm not in ('adaptive_kf','huber_kf'):
        rows=[]; prep_total=2*len(REGIMES)*len(DELAYS)*len(TRAIN_IDS); prep_start=time.monotonic()
        for strength in (.35,.8):
          cc=replace(CFG,q_add_position_sd=CFG.q_add_position_sd*strength,q_add_velocity_sd=CFG.q_add_velocity_sd*strength)
          for regime in REGIMES:
           for delay in DELAYS:
            for ident in TRAIN_IDS:
             tape=linear.generate_tape(cc,regime,delay,ident,quality_available=False)
             row=closed_history(cc,tape);row['plant_f']=tape.f.copy();row['plant_b']=tape.b.copy();rows.append(row)
             nprep=len(rows); status('prepare_data',nprep,prep_total,eta_seconds=round((time.monotonic()-prep_start)*(prep_total-nprep)/nprep,1))
        raw,kf,truth=fm._train_arrays(rows,cfg)
        events=np.ascontiguousarray(np.stack([np.asarray(r['event'],dtype=np.float32) for r in rows]));references=np.ascontiguousarray(np.stack([np.asarray(r['reference'],dtype=np.float32) for r in rows]));commands=np.ascontiguousarray(np.stack([np.asarray(r['action'],dtype=np.float32) for r in rows]));plant_f=np.ascontiguousarray(np.stack([np.asarray(r['plant_f'],dtype=np.float32) for r in rows]));plant_b=np.ascontiguousarray(np.stack([np.asarray(r['plant_b'],dtype=np.float32) for r in rows]));fm._validate_events(events,raw)
        norm=fm._train_norm(raw,kf,truth,cfg)
        torch.manual_seed(args.seed);torch.set_num_threads(1)
        model=ContextObserver('dual' if args.arm=='dual_task' else args.arm,cfg,norm).to(args.device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
        rng=np.random.default_rng(np.random.SeedSequence([args.seed,0x5032]))
        steps=np.arange(cfg.sequence_length);last_loss=None; train_start=time.monotonic()
        for step in range(1,args.steps+1):
            ids=rng.integers(len(raw),size=cfg.batch_size); offsets=rng.integers(raw.shape[1]-cfg.sequence_length+1,size=cfg.batch_size);ix=(ids[:,None],offsets[:,None]+steps)
            x,k,y,e,ref,teacher_u,plant_a,plant_b_t=(torch.as_tensor(v[ix],device=args.device) for v in (raw,kf,truth,events,references,commands,plant_f,plant_b)); t0=torch.as_tensor(offsets,device=args.device)
            target=y-k;result=model(x,k,e,start_tick=t0)
            err=result[:,cfg.burn_in:]-target[:,cfg.burn_in:]
            state_loss=(err/model.core.residual_rms).square().mean()
            scale=(CFG.kp*model.core.residual_rms[0]+CFG.kd*model.core.residual_rms[1]).clamp_min(1e-6)
            control_loss=((CFG.kp*err[...,0]+CFG.kd*err[...,1])/scale).square().mean()
            score_start=cfg.burn_in
            command_base=(CFG.kp*(ref[:,score_start:,0]-k[:,score_start:,0])+CFG.kd*(ref[:,score_start:,1]-k[:,score_start:,1])).clamp(-CFG.max_abs_action,CFG.max_abs_action)
            command_model=(CFG.kp*(ref[:,score_start:,0]-k[:,score_start:,0]-result[:,score_start:,0])+CFG.kd*(ref[:,score_start:,1]-k[:,score_start:,1]-result[:,score_start:,1])).clamp(-CFG.max_abs_action,CFG.max_abs_action)
            # Teacher-forced local control surrogate; not differentiated closed-loop training.
            effort_delta=((command_model.square()-command_base.square())/(CFG.max_abs_action**2)).mean()
            if args.objective in ('counterfactual','counterfactual_guard','constrained_scan'):
                # Fixed teacher observation/action history; known simulated dynamics only enter the training loss.
                dx=torch.zeros_like(y[:,score_start,:]); predictions=[]
                for j in range(score_start,y.shape[1]):
                    predictions.append(dx[:,0])
                    if j+1<y.shape[1]:
                        change=command_model[:,j-score_start]-teacher_u[:,j]
                        dx=torch.bmm(plant_a[:,j+1],dx.unsqueeze(-1)).squeeze(-1)+plant_b_t[:,j+1]*change.unsqueeze(-1)
                cf_delta=torch.stack(predictions,dim=1)
                cf_track=((y[:,score_start:,0]+cf_delta-ref[:,score_start:,0])/.7).square().mean()
                cf_effort=(command_model/CFG.max_abs_action).square().mean()
                if args.objective=='constrained_scan':
                    # Fixed-history simulated tracking surrogate. These soft penalties
                    # are not hard closed-loop guarantees; paired rollouts decide.
                    path_error=y[:,score_start:,0]+cf_delta-ref[:,score_start:,0]
                    exceed=torch.relu((path_error.abs()-.7)/.7).square().mean()
                    occupancy=torch.sigmoid((path_error.abs()-.7)/.05)
                    if occupancy.shape[1] < 25: raise ValueError('dwell proxy requires >=25 predicted ticks')
                    dwell_proxy=occupancy.unfold(1,25,1).prod(-1).mean()
                    action_shift=((command_model-teacher_u[:,score_start:])/CFG.max_abs_action).square().mean()
                    bounded_residual=(result[:,score_start:]/model.core.residual_rms).square().mean()
                    loss=0.5*state_loss+2.0*cf_track+args.effort_weight*cf_effort+0.5*action_shift+0.1*bounded_residual+2.0*exceed+2.0*dwell_proxy
                elif args.objective=='counterfactual_guard':
                    # Penalize squared control and deviation from the causal KF teacher action.
                    # These are fixed-history surrogates; actual closed-loop evaluation remains separate.
                    action_shift=((command_model-teacher_u[:,score_start:])/CFG.max_abs_action).square().mean()
                    bounded_residual=(result[:,score_start:]/model.core.residual_rms).square().mean()
                    loss=0.5*state_loss+2.0*cf_track+2.0*cf_effort+0.5*action_shift+0.1*bounded_residual
                else:
                    loss=0.5*state_loss+2.0*cf_track+0.25*cf_effort
            else:
                loss=state_loss + (0.5*control_loss if args.objective=='state_pd' else (0.5*control_loss+0.5*effort_delta if args.objective=='state_effort' else 0.0))
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            last_loss=float(loss.detach().cpu())
            if step==1 or step%5==0 or step==args.steps:
                dur=time.monotonic()-train_start
                status('train',step,args.steps,loss=last_loss,eta_seconds=round(dur*(args.steps-step)/step,1),parameter_count=sum(p.numel() for p in model.parameters()))
        model.to('cpu').eval()
        ck={'mode':'dual' if args.arm=='dual_task' else args.arm,'objective':args.objective,'effort_weight':args.effort_weight,'backbone':args.backbone,'seed':args.seed,'steps':args.steps,'config':cfg.__dict__,'state_dict':model.state_dict(),'norm':norm,'training_cases':TRAIN_IDS,'training_regimes':REGIMES,'strengths':[.35,.8],'delays_ticks':DELAYS,'device':args.device}
        tmp=args.out/'checkpoint.pt.tmp';torch.save(ck,tmp);os.replace(tmp,args.out/'checkpoint.pt')
    if args.backbone=='adaptive' and model is not None:
        from ood_v2 import AdaptiveSensor
        ev.CausalSensor=AdaptiveSensor
    if args.arm=='huber_kf':
        from ood_v2 import HuberKalman
        linear.DelayedKalman=HuberKalman
    allrows=[];total=len(REGIMES)*len(DELAYS)*args.eval_scenarios;done=0; eval_start=time.monotonic()
    # Unseen Q/R strength (1.35x) and fresh evaluation scenario IDs; ab_switch tests new scenes.
    cfg_eval=replace(CFG,q_add_position_sd=CFG.q_add_position_sd*1.35,q_add_velocity_sd=CFG.q_add_velocity_sd*1.35)
    for regime in REGIMES:
      for delay in DELAYS:
        tapes=[linear.generate_tape(cfg_eval,regime,delay,i,quality_available=False) for i in EVAL_IDS[:args.eval_scenarios]]
        if model is None:
          for tape in tapes:
            row=linear.rollout(cfg_eval,tape,method=('fixed_kf' if args.arm=='huber_kf' else 'adaptive_kf'),closed_loop=True)
            t=cfg_eval.change_tick
            truth=row['truth'];estimate=row['estimate'];ref=row['reference'];action=row['action']
            m={'tracking_rmse':float(np.sqrt(np.mean((truth[t:,0]-ref[t:,0])**2))),'position_rmse':float(np.sqrt(np.mean((estimate[t:,0]-truth[t:,0])**2))),'velocity_rmse':float(np.sqrt(np.mean((estimate[t:,1]-truth[t:,1])**2))),'control_energy':float(cfg_eval.dt*np.sum(action[t:]**2)),'saturation_fraction':float(np.mean(np.abs(action[t:])>=cfg_eval.max_abs_action))}
            allrows.append({'case':tape.scenario.seed,'regime':regime,'delay_ms':delay*20,'arm':args.arm,'seed':args.seed,**m});done+=1
            status('evaluate',done,total,eta_seconds=round((time.monotonic()-eval_start)*(total-done)/done,1))
        else:
          traces=ev.feedback_batch(cfg_eval,tapes,model,return_traces=False)
          # feedback_batch output contains per-scenario metrics.
          for tape,row in zip(tapes,traces):
            m=dict(row)
            m.pop('failed',None)
            m['control_energy']=float(m['command_rms']**2*(cfg_eval.horizon-cfg_eval.change_tick)*cfg_eval.dt)
            m['saturation_fraction_whole']=float(m['saturated_ticks']/cfg_eval.horizon)
            allrows.append({'case':tape.scenario.seed,'regime':regime,'delay_ms':delay*20,'arm':args.arm,'seed':args.seed,**m});done+=1
          status('evaluate',done,total,eta_seconds=round((time.monotonic()-eval_start)*(total-done)/max(done,1),1))
        atomic_json(args.out/'partial_results.json',{'rows':allrows})
    result={'status':'completed','architecture':{'fixed':'fixed tau and gain baseline','gain':'fixed tau, adaptive gain baseline','single':'single recurrent context residual','dual':'two adaptive-timescale contexts, two bounded gated residuals','dual_task':'dual context observer; objective separately specified, including fixed-history multistep control counterfactual','adaptive_kf':'four-hypothesis adaptive Kalman','huber_kf':'fixed nominal delayed KF with Huber 2.5 sigma clipping'}[args.arm],'scope':'fixed-history action weight scan with soft tracking and dwell proxies development training; not full closed-loop training or protected confirmation','observer_config':OBSERVER_CFG.__dict__,'observer_config_scope':'fixed default independent of plant strength and regime','counterfactual_scope':'fixed teacher observation history, model-free future features, known simulator dynamics used for training loss only; not full differentiable feedback','training_source':'causal adaptive-KF closed-loop teacher rollouts','objective':args.objective,'effort_weight':args.effort_weight,'tracking_constraint_scope':'soft fixed-history proxies only; closed-loop thresholds evaluated separately','training_regimes':list(REGIMES),'training_strengths':[.35,.8],'evaluation_strength':1.35,'train_scenario_ids':list(TRAIN_IDS),'evaluation_scenario_ids':list(EVAL_IDS[:args.eval_scenarios]),'delays_ms':[0,40,80], 'inputs':'causal packet values, timestamps, past actions, KF residual history; no regime labels or future events','arm':args.arm,'backbone':args.backbone,'event_innovation':'nominal hypothesis innovation; adaptive mixture state when adaptive backbone','seed':args.seed,'device_train':args.device,'model_code_sha256':sha(Path(__file__)),'source_hashes':{f:sha(BASE/f) for f in ('linear.py','factorial_model.py','factorial_events.py')},'model_sha256':sha(args.out/'checkpoint.pt') if model else None,'rows':allrows}
    atomic_json(args.out/'result.json',result)
    atomic_json(info,{'status':'completed','stage':'complete','completed':total,'total':total,'elapsed_seconds':round(time.monotonic()-start,2),'updated_at':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),'arm':args.arm,'seed':args.seed,'device':args.device,'eta_seconds':0})
if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc();raise




