"""J = 3: critical ratio for a field at the angle ups versus the cutoff L (12 and 20), untilted / opposite / equal tilts -> j3L.log"""
import sys; sys.path.insert(0, '.')
import json, time, wsm_tilt_exact as tl
from rc_angle_scan import make_c2, bracket_root
for (psi,ups,cfg,r0) in ((90,30,'un',0.26),(90,30,'opp',0.11),(0,60,'eq',0.09)):
    for L in (12,20):
        t=time.time(); g=tl.build_grid(L=L)
        t2={'un':(0.,0.),'opp':(0.4,-0.4),'eq':(0.4,0.4)}[cfg]
        print(psi,ups,cfg,L, bracket_root(make_c2(3,psi,ups,g,t2,0.0025), r0), round(time.time()-t), flush=True)
