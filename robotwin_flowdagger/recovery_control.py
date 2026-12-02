"""Pure decision logic for a conservative, prefix-preserving expert ablation."""
import numpy as np


def preserved_prefix(positions, velocities, target_y, z_centers):
    """Keep only a stable red/green prefix already in a valid relative row.

    Targets follow the preserved prefix, rather than moving completed blocks to
    the simulator's arbitrary demonstration target coordinates. Thresholds are
    fixed before trials; this is an explicit expert variant, not ground truth.
    """
    p=np.asarray(positions,float);v=np.asarray(velocities,float)
    stable=np.linalg.norm(v,axis=1)<.02
    stable &= np.abs(p[:,2]-np.asarray(z_centers))<.015
    targets=[[-.085,float(target_y)], [0.,float(target_y)], [.085,float(target_y)]]
    prefix=0
    if stable[0] and -.21<=p[0,0]<=-.01 and -.24<=p[0,1]<=.065:
        prefix=1;targets=[[float(p[0,0]),float(p[0,1])],
                          [float(p[0,0]+.085),float(p[0,1])],
                          [float(p[0,0]+.17),float(p[0,1])]]
        if (stable[1] and .055<=p[1,0]-p[0,0]<=.12 and abs(p[1,1]-p[0,1])<=.02):
            prefix=2;targets[1]=p[1,:2].tolist();targets[2]=[float(p[1,0]+.085),float((p[0,1]+p[1,1])/2)]
    # Bounds avoid inventing a target outside the useful table region.
    if not all(-.27<=x<=.27 and -.25<=y<=.08 for x,y in targets):
        return 0,[[-.085,float(target_y)],[0.,float(target_y)],[.085,float(target_y)]]
    return prefix,targets
