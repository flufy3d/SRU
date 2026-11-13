import bpy, numpy as np, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
bpy.ops.import_scene.gltf(filepath=str(ROOT/'tmp'/'Vita.glb'))
body=bpy.data.objects['Body']; me=body.data
co=np.empty(len(me.vertices)*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)
mw=np.array(body.matrix_world); co=co@mw[:3,:3].T+mw[:3,3]
mats=[m.name for m in me.materials]
print('materials',mats)
for mi,mn in enumerate(mats):
    v=set()
    for p in me.polygons:
        if p.material_index==mi: v.update(p.vertices)
    v=np.array(sorted(v))
    if len(v):
        p=co[v]; print('MAT',mi,mn,'verts',len(v),'bbox',p.min(0).round(3).tolist(),p.max(0).round(3).tolist())
# skin z bands >1.4
skin=[i for i,m in enumerate(mats) if 'SKIN' in m]
v=set()
for p in me.polygons:
    if p.material_index in skin: v.update(p.vertices)
v=np.array(sorted(v)); p=co[v]
for lo in np.arange(1.40,1.70,0.02):
    m=(p[:,2]>=lo)&(p[:,2]<lo+0.02)
    if m.any():
        q=p[m]; print('band',round(lo,2),len(q),'x',round(float(q[:,0].min()),3),round(float(q[:,0].max()),3),'y',round(float(q[:,1].min()),3),round(float(q[:,1].max()),3))
