"""Minimum signed distance to the observed table using v4 collision meshes, in mm."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from closure_data import ROOT,RUN,digest

STL = ROOT.parent/'kaina-policy-platform/external/KainaAssets/KAINA_metal_v4'
URDF = ROOT/'assets/reference/KAINA_metal_v4.urdf'
MESHES = ['R_forearm_ver.6','R_wrist_ver6','R_hand_base_ver.6']
def vec(s):
    return np.fromstring(s,sep=' ')
def transform(node):
    a=np.eye(4)
    a[:3,3]=vec(node.get('xyz'))
    a[:3,:3]=Rotation.from_euler('xyz',vec(node.get('rpy'))).as_matrix()
    return a

class Arm:
    def __init__(self):
        robot = ET.parse(URDF).getroot()
        self.files={URDF.name:digest(URDF)}
        self.vertices=[]
        self.origin=[]
        self.axis=[]
        current='R_hand_base_ver.6'
        for sign in [-1,-1,-1,-1,-1,1,1]:
            j=next(j for j in robot.findall('joint') if j.find('child').get('link')==current)
            current=j.find('parent').get('link')
            self.origin.insert(0,transform(j.find('origin')))
            self.axis.insert(0,sign*vec(j.find('axis').get('xyz')))
        assert current=='R_shoulder_pitch_v4.0'
        self.axis=np.stack(self.axis)
        for link in MESHES:
            c=robot.find(f"link[@name='{link}']/collision")
            o=transform(c.find('origin'))
            mesh=c.find('geometry/mesh')
            f=STL/mesh.get('filename')
            self.files[f.name]=digest(f)
            tri=np.fromfile(f,offset=84,dtype=[('normal','<3f4'),('v','<9f4'),('pad','<u2')])
            assert len(tri)==int.from_bytes(f.read_bytes()[80:84],'little')
            v=tri['v'].reshape(-1,3)*vec(mesh.get('scale'))
            # A linear support function has the same minimum on the convex hull.
            v=v[ConvexHull(v).vertices]
            self.vertices.append(v@o[:3,:3].T+o[:3,3])
    def fk(self,q):
        angles=q[:,:7,None]*self.axis
        rotations=Rotation.from_rotvec(angles.reshape(-1,3)).as_matrix().reshape(len(q),7,3,3)
        tf=np.repeat(np.eye(4)[None],len(q),axis=0)
        layers=[]
        for i in range(7):
            tf=tf@self.origin[i]
            tf[:,:3,:3]=tf[:,:3,:3]@rotations[:,i]
            if i>=4: layers.append(tf)
        return layers
    def clearance(self,layers,normal,offset):
        return np.stack([((tf[:,:3,:3].transpose(0,2,1)@normal)@v.T).min(1)+tf[:,:3,3]@normal+offset
            for tf,v in zip(layers,self.vertices)],1)*1000

def recorded(arm):
    meta=json.loads((RUN/'dataset/manifest.json').read_bytes())
    rows=[]
    for row in meta['episodes']:
        ep=row['episode']
        a=np.load(RUN/f'joints/{ep}.npz')
        d=np.load(RUN/f'dataset/{ep}.npz')
        t=(a['t']-row['start_ns'])*1e-9
        mask=(t>=0)&(t<=row['duration_s'])
        q=np.vstack([d['q'][0],a['q'][mask],d['q'][-1]])
        layers=arm.fk(q)
        fk_err=np.max(np.abs(layers[-1][1:-1]-a['pose'][mask]))
        assert fk_err<1e-6,(ep,fk_err)
        n=d['axes'][:,2]
        clear=arm.clearance(layers,n,-float(d['floor'])-d['origin']@n)
        ix=int(np.argmin(clear[:,1]))
        time=np.r_[0,t[mask],row['duration_s']]
        rows.append(dict(episode=ep,split=row['split'],n=len(q),min_mm=clear.min(0).tolist(),
            time_min_wrist_s=float(time[ix]),max_fk_error=float(fk_err)))
    data=dict(source='MCAP joint samples plus interpolated endpoints, D435 estimated plane per episode',
        link_order=MESHES,units='mm',files=arm.files,rows=rows)
    (RUN/'clearance.json').write_text(json.dumps(data,indent=2))
    for name in ['train','all']:
        s=[r for r in rows if r['split']==name or name=='all']
        v=np.array([r['min_mm'] for r in s])
        print(name,'n',sum(r['n'] for r in s),'min,median,max',np.percentile(v,[0,50,100],axis=0).round(2),
              'intersections',(v<=0).sum(0),'worst',[s[k]['episode'] for k in v.argmin(0)])
    print('fk',max(r['max_fk_error'] for r in rows))
if __name__=='__main__':
    recorded(Arm())
