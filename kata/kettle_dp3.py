"""Fixed initial kettle frame. Crop a sphere around the visible handle crown."""
import numpy as np
from scipy.spatial import cKDTree


class HandleNotDetected(ValueError):
    pass


def handle_frame(points, center, axes):
    local = (points-center) @ axes
    top = local[(np.linalg.norm(local[:,:2],axis=1)<.075) &
                (local[:,2]>.085) & (local[:,2]<.135)]
    if len(top)<80:
        raise HandleNotDetected("やかんの取っ手を確認できません")
    handle = np.median(top[top[:,2]>=np.quantile(top[:,2],.55)],axis=0)
    reference = local[np.linalg.norm(local-handle,axis=1)<=.10]
    return handle, cKDTree(reference)


def kettle_crop(points, center, axes, pose, handle, reference):
    local = (points-center) @ axes
    keep = np.sum((local-handle)**2,axis=1)<=.1**2
    local = local[keep]
    palm = (points[keep]-pose[:3,3]) @ pose[:3,:3]
    near = ((palm[:,0]>-.195) & (palm[:,0]<.025) &
            (np.abs(palm[:,1])<.085) & (np.abs(palm[:,2])<.08))
    # Reject depth that still belongs to the static handle even when inside the palm box.
    hand = near & (local[:,2]>.052)
    hand[hand] = reference.query(local[hand],distance_upper_bound=.012)[0] >= .012
    obj = (local[:,2] < .134) & (np.linalg.norm(local[:,:2],axis=1) < .085)
    keep = hand | obj
    return local[keep], ~hand[keep]
