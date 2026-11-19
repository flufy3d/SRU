import sys
sys.path.insert(0,"D:/Projects/SRU"); sys.path.insert(0,"D:/Projects/SRU/scripts")
import numpy as np
from scipy.spatial import cKDTree
from sru.asset import bake, colorregion
from sru.asset.stencil import build_stencils, patch_control_points
from sru.asset.parts import build_unit_set, load_model
from sru.asset.bake import _prim_uv_tris, _prim_geom, unit_name_table
import m2_42_rd as RD

spec, ratio, mode = sys.argv[1], sys.argv[2], sys.argv[3]
model=load_model("D:/Projects/deepseek-chan-vrm/DeepSeek-chan.vrm")
allu=list(build_unit_set(model).units)
units,_=RD.select_units(allu,spec)
z=np.load(f"tmp/rd49/{mode}/{spec}/{ratio}/cage.npz")
v=np.asarray(z["vertices"],np.float64); quads=np.asarray(z["quads"],np.int64)
st=build_stencils(v,quads,crease=None); C=patch_control_points(v,st)
print("patches",len(quads),"tris C",C.shape)
import m2_5_eval as E
uvtex=E._unit_uv_and_tex(units,model)
ct_all=[]; uv_all=[]; comp_all=[]; comp_off=0
for ui,u in enumerate(units):
    tris=np.asarray(u.triangles,np.int64).reshape(-1,3); ov=np.asarray(u.positions,np.float64); tp=ov[tris]
    vuv=uvtex[ui][0]; tuv3=uvtex[ui][2]
    col_uv=(tuv3 if tuv3 is not None else vuv[tris])
    comp_all.append(np.zeros(len(col_uv),np.int64))
    ct_all.append(tp); uv_all.append(col_uv)
    print(ui,"col tris",len(col_uv))
ct=np.concatenate(ct_all); cu=np.concatenate(uv_all); comp=np.concatenate(comp_all)
print("total col tris",len(ct))
regions,stats=colorregion.build_unit_regions(quads,C,ct,comp,None,verbose=False)
print({k:round(v,3) if isinstance(v,float) else v for k,v in stats.items()})
tree=cKDTree(ct.mean(1))
sizes=np.zeros(len(quads),int); fps=np.zeros(len(quads),int)
for q in range(len(quads)):
    S=bake.patch_grid_color_points(C[q],9).reshape(-1,3)
    _d,idx=tree.query(S,k=8); idx=np.asarray(idx)
    T=ct[idx]
    bary=bake._closest_bary(S[:,None,:],T[:,:,0],T[:,:,1],T[:,:,2])
    qq=(bary[...,0:1]*T[:,:,0]+bary[...,1:2]*T[:,:,1]+bary[...,2:3]*T[:,:,2])
    d2=((qq-S[:,None,:])**2).sum(-1); pick=d2.argmin(1)
    fps[q]=len(np.unique(idx[np.arange(len(S)),pick]))
    r=regions[q]; sizes[q]=0 if r is None else len(r)
print("region size p50/p95/max",np.percentile(sizes,[50,95,100]),"min",sizes.min(),"fallback",int((sizes==0).sum()))
print("footprint unique tris p50/p95/max",np.percentile(fps,[50,95,100]))
print("region/footprint p50/p95 min",np.percentile(sizes/np.maximum(fps,1),[50,95]), (sizes/np.maximum(fps,1)).min())
print("region<footprint frac",float(np.mean(sizes<fps)))
# 逐采样点：全网格最近三角形是否在区域内
inside=0; total=0; deltas=[]
import numpy as np
for q in range(len(quads)):
    r=regions[q]
    if r is None: continue
    S=bake.patch_grid_color_points(C[q],9).reshape(-1,3)
    _d,idx=tree.query(S,k=32); T=ct[idx]
    bary=bake._closest_bary(S[:,None,:],T[:,:,0],T[:,:,1],T[:,:,2])
    qq=(bary[...,0:1]*T[:,:,0]+bary[...,1:2]*T[:,:,1]+bary[...,2:3]*T[:,:,2])
    d2=((qq-S[:,None,:])**2).sum(-1); pick=d2.argmin(1)
    ni=idx[np.arange(len(S)),pick]
    rs=set(r.tolist()); ins=np.array([i in rs for i in ni])
    total+=len(S); inside+=int(ins.sum())
# 一个代表性 patch 全图 32x32，比较颜色
q=776; r=regions[q]; S=bake.patch_grid_color_points(C[q],32).reshape(-1,3)
_d,idx=tree.query(S,k=32); T=ct[idx]
bary=bake._closest_bary(S[:,None,:],T[:,:,0],T[:,:,1],T[:,:,2]); qq=(bary[...,0:1]*T[:,:,0]+bary[...,1:2]*T[:,:,1]+bary[...,2:3]*T[:,:,2])
d2=((qq-S[:,None,:])**2).sum(-1); pick=d2.argmin(1); ni=idx[np.arange(len(S)),pick]
rs=set(r.tolist()); ins=np.array([i in rs for i in ni])
print(f"global nearest inside region: {inside}/{total} = {inside/total:.3f}; patch776 {ins.mean():.3f}")
