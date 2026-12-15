import numpy as np
import pilot as p

def make_tape(cfg,kind,delay,case):
 tape=p.linear.generate_tape(cfg,'nominal',delay,case,quality_available=False)
 rng=np.random.default_rng(np.random.SeedSequence([case,0xABA216]))
 process_z=rng.normal(size=(cfg.horizon,2)); gaussian=rng.normal(size=cfg.horizon)
 heavy=rng.standard_t(df=3,size=cfg.horizon)/np.sqrt(3.)
 ticks=np.arange(cfg.horizon);active=((ticks>=100)&(ticks<250))|(ticks>=450)
 q=np.tile(np.diag([cfg.process_position_sd**2,cfg.process_velocity_sd**2]),(cfg.horizon,1,1));r=np.full(cfg.horizon,cfg.measurement_sd**2)
 f=tape.f.copy();b=tape.b.copy();measurement_z=gaussian.copy()
 if kind=='r_heavy_tail':
  r[active]+=.07**2;measurement_z[active]=heavy[active]
 elif kind=='dynamics_switch':
  f[active,1,1]=.94;b[active]*=.55
 else:raise ValueError(kind)
 process=process_z*np.sqrt(np.diagonal(q,axis1=1,axis2=2));process[0]=0
 measurement=measurement_z*np.sqrt(r)
 truth=np.empty_like(tape.truth);truth[0]=tape.truth[0]
 for t in range(1,cfg.horizon):truth[t]=f[t]@truth[t-1]+b[t]*tape.action[t-1]+process[t]
 packets=tuple(p.linear.Packet(x.source_tick,x.arrival_tick,float(truth[x.source_tick,0]+measurement[x.source_tick]),x.quality,x.quality_present) for x in tape.packets)
 for name,arr in [('f',f),('b',b),('q',q),('r',r)]:
  if not np.allclose(arr[100],arr[450]):raise ValueError('recurrent A mismatch: '+name)
 if kind=='dynamics_switch' and np.allclose(f[100],f[250]) and np.allclose(b[100],b[250]):raise ValueError('B not different')
 if kind=='r_heavy_tail' and np.allclose(r[100],r[250]):raise ValueError('B not different')
 return replace(tape,truth=truth,process_increments=process,measurement_increments=measurement,f=f,b=b,q=q,r=r,packets=packets)

