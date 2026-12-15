"""Prospective trajectory metrics for phase-one development.

The tracking-loss definition is an engineering candidate, not physical
instability.  Callers must freeze the settings before looking at the new
trajectory bank.  Numerical invalidity is reported separately.
"""
from __future__ import annotations
import hashlib, json, os, time
from pathlib import Path
import numpy as np


def metrics(truth, reference, action, *, start_tick, dt, threshold, dwell_ticks, action_limit):
    truth=np.asarray(truth,dtype=float)
    reference=np.asarray(reference,dtype=float)
    action=np.asarray(action,dtype=float)
    if truth.ndim!=2 or truth.shape[1]!=2 or reference.shape!=truth.shape or action.shape!=(len(truth),):
        raise ValueError('truth/reference must be [T,2] and action must be [T]')
    if not 0<=start_tick<len(truth) or dt<=0 or threshold<=0 or dwell_ticks<1 or action_limit<=0:
        raise ValueError('invalid metric configuration')
    finite=bool(np.isfinite(truth).all() and np.isfinite(reference).all() and np.isfinite(action).all())
    if not finite:
        return {'numerical_invalid':True,'tracking_loss':None,'tracking_rmse':None,
                'control_integral':None,'post_saturation_fraction':None,'max_abs_tracking_error':None}
    x=truth[start_tick:,0]-reference[start_tick:,0]
    u=action[start_tick:]
    exceed=np.abs(x)>threshold
    run=0;max_run=0
    for value in exceed:
        run=run+1 if value else 0
        max_run=max(max_run,run)
    return {'numerical_invalid':False,'tracking_loss':bool(max_run>=dwell_ticks),
            'tracking_rmse':float(np.sqrt(np.mean(x*x))),
            'control_integral':float(dt*np.sum(u*u)),
            'post_saturation_fraction':float(np.mean(np.abs(u)>=action_limit)),
            'max_abs_tracking_error':float(np.max(np.abs(x))),
            'longest_threshold_exceedance_ticks':int(max_run)}


def save_trajectory_bank(path, tapes, traces, *, dt, start_tick, specification):
    """Persist exactly the arrays returned by factorial_events.feedback_batch.

    source tape reference is stored explicitly, as feedback_batch traces do not
    contain it. One bank covers one arm and scenario/delay condition.
    """
    path=Path(path)
    arrays={name:np.asarray(traces[name]) for name in ('truth','estimate','action','raw','kf','event')}
    arrays['reference']=np.stack([np.asarray(t.reference) for t in tapes])
    arrays['case_ids']=np.asarray([t.scenario.seed for t in tapes],dtype=np.int64)
    n=len(tapes)
    if any(len(a)!=n for a in arrays.values()): raise ValueError('batch/tape alignment mismatch')
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.stem+f'.{os.getpid()}.tmp.npz')
    np.savez_compressed(tmp,**arrays)
    for attempt in range(100):
        try: os.replace(tmp,path);break
        except PermissionError:
            if attempt==99: raise
            time.sleep(.05)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    records=[{'case':int(t.scenario.seed),**metrics(arrays['truth'][i],arrays['reference'][i],arrays['action'][i],
        start_tick=start_tick,dt=dt,threshold=specification['threshold'],dwell_ticks=specification['dwell_ticks'],
        action_limit=specification['action_limit'])} for i,t in enumerate(tapes)]
    return {'trajectory_file':str(path),'sha256':digest,'metrics_spec':specification,'dt':dt,
            'start_tick':start_tick,'rows':records}
