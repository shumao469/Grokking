from __future__ import annotations
import argparse, hashlib, json, math, os, sys, time, traceback
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
os.environ['PYTHONDONTWRITEBYTECODE']='1'
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import counterfactual_scan_v1 as pv
import numpy as np
from trajectory_metrics import save_trajectory_bank
import torch
linear,ev=pv.linear,pv.ev
CASES=tuple(range(9960001,9960033))
SHIFTS=('joint_qr_jump','joint_qr_ramp','r_heavy_tail','dynamics_switch')
DELAYS=(0,2,4)

def make_tape(cfg,kind,delay,case):
    # A shared seed gives identical reference, initial state and standard noise draws
    # across methods for each (kind,delay,case). No future info enters the observer.
    tape=linear.generate_tape(cfg,'nominal',delay,case,quality_available=False)
    rng=np.random.default_rng(np.random.SeedSequence([case, 0xA73F]))
    process_z=rng.normal(size=(cfg.horizon,2)); measurement_z=rng.normal(size=cfg.horizon)
    heavy=rng.standard_t(df=3,size=cfg.horizon)/math.sqrt(3.)
    t=np.arange(cfg.horizon);shift=(t>=cfg.change_tick).astype(float)
    if kind=='joint_qr_ramp':shift=np.clip((t-cfg.change_tick+1)/100.,0.,1.)
    q=np.tile(np.diag([cfg.process_position_sd**2,cfg.process_velocity_sd**2]),(cfg.horizon,1,1))
    r=np.full(cfg.horizon,cfg.measurement_sd**2)
    f=tape.f.copy();b=tape.b.copy()
    if kind in ('joint_qr_jump','joint_qr_ramp'):
        q[:,0,0]+=shift*(.07**2);q[:,1,1]+=shift*(.07**2);r+=shift*(.07**2)
    elif kind=='r_heavy_tail':
        r+=shift*(.07**2); measurement_z=np.where(shift>0,heavy,measurement_z)
    elif kind=='dynamics_switch':
        f[cfg.change_tick:,1,1]=.94;b[cfg.change_tick:]*=.55
    else:raise ValueError(kind)
    process=process_z*np.sqrt(np.diagonal(q,axis1=1,axis2=2));process[0]=0.
    measurement=measurement_z*np.sqrt(r)
    truth=np.empty_like(tape.truth);truth[0]=tape.truth[0]
    for tick in range(1,cfg.horizon):
        truth[tick]=f[tick]@truth[tick-1]+b[tick]*tape.action[tick-1]+process[tick]
    packets=tuple(linear.Packet(p.source_tick,p.arrival_tick,float(truth[p.source_tick,0]+measurement[p.source_tick]),p.quality,p.quality_present) for p in tape.packets)
    return replace(tape,truth=truth,process_increments=process,measurement_increments=measurement,f=f,b=b,q=q,r=r,packets=packets)

class HuberKalman(linear.DelayedKalman):
    def step(self,tick,previous_action,delivered):
        if tick!=self.tick+1:raise ValueError('nonconsecutive tick')
        self.tick=tick;self.actions[tick]=previous_action;new={}
        for packet in delivered:
            source=packet.source_tick
            if not 0<=source<=packet.arrival_tick==tick or source in self.accepted or source in new:raise ValueError('noncausal packet')
            new[source]=packet
        first=min(new,default=tick);self.accepted.update(new);scores={}
        for k in range(first,tick+1):
            f,b,q,r=self._params(k)
            if k>0:prior=f@self.mean[k-1]+b*self.actions[k];p=f@self.cov[k-1]@f.T+q
            else:prior,p=np.zeros(2),self.initial_cov.copy()
            if k in self.accepted:
                raw=self.accepted[k].value-prior[0];variance=p[0,0]+r;gain=p[:,0]/variance
                if k in new:scores[k]=(float(raw),float(variance),float(gain[0]))
                clipped=np.clip(raw,-2.5*np.sqrt(variance),2.5*np.sqrt(variance))
                prior=prior+gain*clipped;j=np.eye(2)-np.outer(gain,linear._H)
                p=j@p@j.T+r*np.outer(gain,gain)
            self.mean[k],self.cov[k]=prior,p
        return self.mean[tick].copy(),scores

class HuberSensor(ev.CausalSensor):
    def __init__(self,cfg,tape):super().__init__(cfg,tape);self.observer=HuberKalman(cfg)
class AdaptiveSensor(ev.CausalSensor):
    def __init__(self,cfg,tape):super().__init__(cfg,tape);self.observer=linear.AdaptiveKF(cfg)
class AgeZero(torch.nn.Module):
    def __init__(self,base):super().__init__();self.base=base
    def initial(self,n):return self.base.initial(n)
    def gate(self,delta,raw,tick):return self.base.gate(delta,raw,tick)
    def step(self,raw,kf,event,carry):
        raw2=raw.clone();event2=event.clone();raw2[:,3]=0.;event2[:,3]=0.
        return self.base.step(raw2,kf,event2,carry)

class TraceDual(torch.nn.Module):
    """Record causal dual-context internals without feeding diagnostics into the model."""
    def __init__(self,base,zero_age=False):
        super().__init__();self.base=base;self.zero_age=zero_age;self.records={}
    def initial(self,n):
        self.records={k:[] for k in ('fast_tau','slow_tau','fast_gate','slow_gate','fast_memory_norm','slow_memory_norm')}
        return self.base.initial(n)
    def gate(self,delta,raw,tick):return self.base.gate(delta,raw,tick)
    def step(self,raw,kf,event,carry):
        # AgeZero wraps the original observer; reconstruct precisely what it receives.
        inner=self.base.base if isinstance(self.base,AgeZero) else self.base
        rr=raw.clone();ee=event.clone()
        if self.zero_age:rr[:,3]=0.;ee[:,3]=0.
        core,fast,slow,single=carry
        _,prev_kf,hist,_=core
        accepted=ee[:,0:1]
        z=torch.where(accepted>.5,ee[:,1:2]/ee[:,2:3].clamp_min(1e-9).sqrt(),torch.zeros_like(accepted)).clamp(-8,8)
        obs=torch.cat((torch.tanh(z),torch.tanh(ee[:,3:4]/.2),ee[:,0:1],ee[:,5:6],torch.tanh(ee[:,4:5]),torch.tanh(hist[:,:2])),dim=-1)
        dyn=torch.cat((torch.tanh(prev_kf),torch.tanh(rr[:,5:6]/inner.core.raw_scale[5]),torch.tanh(hist)),dim=-1)
        if getattr(inner,'context_clamp',False):obs=torch.zeros_like(obs);dyn=torch.zeros_like(dyn)
        with torch.no_grad():
            vals={'fast_tau':.03+.27*torch.sigmoid(inner.fast_tau(obs)),
                  'slow_tau':.30+1.20*torch.sigmoid(inner.slow_tau(dyn)),
                  'fast_gate':torch.sigmoid(inner.fast_gate(obs)),
                  'slow_gate':torch.sigmoid(inner.slow_gate(dyn)),
                  'fast_memory_norm':torch.linalg.vector_norm(fast,dim=-1,keepdim=True),
                  'slow_memory_norm':torch.linalg.vector_norm(slow,dim=-1,keepdim=True)}
            for name,value in vals.items():self.records[name].append(value.squeeze(-1).detach().cpu().numpy().copy())
        return self.base.step(raw,kf,event,carry)

def load_model(ckpath, intervention):
    ckpath=ckpath.resolve(); receipt=ckpath.parent/'result.json'
    record=json.loads(receipt.read_text(encoding='utf8'))
    digest=pv.sha(ckpath)
    if record.get('status')!='completed' or record.get('model_sha256')!=digest:raise ValueError('Checkpoint is not bound to a completed result receipt')
    accepted_pilot={'counterfactual_scan_v1.py'}
    code_hash=record.get('model_code_sha256')
    if code_hash not in {pv.sha(HERE/name) for name in accepted_pilot}:raise ValueError('Checkpoint training code hash differs from frozen versions')
    ck=torch.load(ckpath,map_location='cpu',weights_only=False)
    if ck['mode']!='dual' and intervention!='identity':raise ValueError('Interventions restricted to dual observer')
    cfg=pv.fm.FactorialConfig(**ck['config']);model=pv.ContextObserver(ck['mode'],cfg,ck['norm'])
    model.load_state_dict(ck['state_dict'],strict=True);model.eval()
    with torch.no_grad():
        if intervention=='fast_off':model.fast_head.weight.zero_();model.fast_head.bias.zero_()
        elif intervention=='slow_off':model.slow_head.weight.zero_();model.slow_head.bias.zero_()
        elif intervention=='tau_clamp':
            for layer in (model.fast_tau,model.slow_tau):layer.weight.zero_();layer.bias.zero_()
        elif intervention=='ctx_zero':model.context_clamp=True
        elif intervention not in ('identity','age_zero'):raise ValueError(intervention)
    if intervention=='age_zero':model=AgeZero(model)
    if ck['mode']=='dual':model=TraceDual(model,zero_age=(intervention=='age_zero'))
    return model, {'checkpoint_sha256':digest,'training_code_sha256':code_hash,'training_arm':ck['mode'],'training_seed':ck['seed'],'training_steps':ck['steps'],'training_backbone':ck.get('backbone','fixed'),'training_objective':ck.get('objective') }

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=('checkpoint','huber','adaptive_kf','fixed_kf'),required=True)
    ap.add_argument('--checkpoint',type=Path);ap.add_argument('--intervention',choices=('identity','fast_off','slow_off','tau_clamp','age_zero','ctx_zero'),default='identity')
    ap.add_argument('--eval-scenarios',type=int,default=16);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    if not 1<=args.eval_scenarios<=len(CASES):raise ValueError('eval-scenarios out of range')
    if args.arm=='checkpoint' and not args.checkpoint:raise ValueError('checkpoint path required')
    if args.arm!='checkpoint' and (args.checkpoint or args.intervention!='identity'):raise ValueError('invalid comparator arguments')
    args.out.mkdir(parents=True,exist_ok=True);start=time.monotonic();model=None;meta={}
    if args.arm=='checkpoint':model,meta=load_model(args.checkpoint,args.intervention)
    if args.arm=='checkpoint' and meta.get('training_backbone')=='adaptive':ev.CausalSensor=AdaptiveSensor
    if args.arm=='huber':ev.CausalSensor=HuberSensor
    elif args.arm=='adaptive_kf':ev.CausalSensor=AdaptiveSensor
    cfg=linear.Config();rows=[];diagnostic_files={};trajectory_files={};total=len(SHIFTS)*len(DELAYS)*args.eval_scenarios;done=0
    def status(stage,done):
        elapsed=time.monotonic()-start
        pv.atomic_json(args.out/'progress.json',{'status':'running','stage':stage,'completed':done,'total':total,'updated_at':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':round(elapsed,2),'eta_seconds':round(elapsed*(total-done)/done,1) if done else None,'pid':os.getpid(),'arm':args.arm,'intervention':args.intervention})
    status('prepare',0)
    for kind in SHIFTS:
        for delay in DELAYS:
            tapes=[make_tape(cfg,kind,delay,case) for case in CASES[:args.eval_scenarios]]
            batch,traces=ev.feedback_batch(cfg,tapes,model,return_traces=True)
            if len(batch)!=len(tapes):raise RuntimeError('batch size mismatch')
            bank=save_trajectory_bank(args.out/f'trajectories_{kind}_{delay*20}ms.npz',tapes,traces,dt=cfg.dt,start_tick=cfg.change_tick,specification={'threshold':0.7,'dwell_ticks':25,'action_limit':cfg.max_abs_action,'scope':'candidate engineering event, not physical instability'})
            trajectory_files[f'{kind}_{delay*20}ms']= {'file':bank['trajectory_file'],'sha256':bank['sha256']}
            event_metrics={int(x['case']):x for x in bank['rows']}
            if isinstance(model,TraceDual):
                arrays={k:np.stack(v,axis=1) for k,v in model.records.items()}
                arrays['case_ids']=np.asarray([t.scenario.seed for t in tapes],dtype=np.int64)
                name=f'diagnostics_{kind}_{delay*20}ms.npz';target=args.out/name;temp=args.out/(name+'.tmp.npz')
                np.savez_compressed(temp,**arrays);os.replace(temp,target)
                diagnostic_files[name]=pv.sha(target)
            for tape,item in zip(tapes,batch):
                metrics=dict(item);metrics.pop('failed',None)
                event_result=event_metrics[int(tape.scenario.seed)]
                metrics['tracking_loss']=event_result['tracking_loss']; metrics['numerical_invalid']=event_result['numerical_invalid']
                metrics['control_energy']=float(metrics['command_rms']**2*(cfg.horizon-cfg.change_tick)*cfg.dt)
                metrics['saturation_fraction_whole']=float(metrics['saturated_ticks']/cfg.horizon)
                rows.append({'case':tape.scenario.seed,'scenario':kind,'delay_ms':delay*20,'arm':args.arm,'intervention':args.intervention,'tape_sha256':ev.tape_sha(tape),**metrics});done+=1
            pv.atomic_json(args.out/'partial_results.json',{'rows':rows});status('evaluate',done)
    result={'status':'completed','scope':'post-development OOD pilot; not protected holdout or prospective confirmatory inference',
            'scenarios':list(SHIFTS),'scenario_seeds':list(CASES[:args.eval_scenarios]),'delays_ms':[0,40,80],
            'scenario_spec':{'joint_qr_jump':'Q position/velocity and R each add 0.07² after switch','joint_qr_ramp':'same variance increments ramp over 100 ticks','r_heavy_tail':'R increases by 0.07² with standardized Student-t(3) post switch','dynamics_switch':'velocity persistence 0.94 and input gain 0.55 after switch'},
            'no_hidden_state_or_scenario_label_to_observer':True,'arm':args.arm,'intervention':args.intervention,**meta,'ood_code_sha256':pv.sha(Path(__file__)),'pilot_code_sha256':pv.sha(HERE/'counterfactual_scan_v1.py'),'trajectory_files':trajectory_files,'failure_metric_scope':'candidate tracking error > 0.7 model position units continuously for 25 ticks, not physical instability','diagnostic_sha256':diagnostic_files,'diagnostic_scope':'per-tick causal internal tau, gate and memory norms; not an effective observation kernel','rows':rows}
    pv.atomic_json(args.out/'result.json',result)
    pv.atomic_json(args.out/'progress.json',{'status':'completed','stage':'complete','completed':done,'total':total,'elapsed_seconds':round(time.monotonic()-start,2),'eta_seconds':0,'updated_at':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),'arm':args.arm,'intervention':args.intervention})
if __name__=='__main__':
    try:main()
    except Exception:traceback.print_exc();raise
