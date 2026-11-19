import sys
sys.path.insert(0,"D:/Projects/SRU"); sys.path.insert(0,"D:/Projects/SRU/scripts")
import numpy as np
from scipy.spatial import cKDTree
from sru.asset import bake
from sru.asset.format import read_sru
from sru.asset.parts import build_unit_set, load_model
from sru.asset.render import render_kwargs
from sru import golden, quantize
import m2_5_eval as E, m2_46_cmp as C46
model=load_model("D:/Projects/deepseek-chan-vrm/DeepSeek-chan.vrm"); units=list(build_unit_set(model).units)
cats,_=E.category_table(); uvtex=E._unit_uv_and_tex(units,model)
cam=C46.cameras(units,model,420)["face"]; h,w=420,420
a=read_sru("tmp/m248_reduced.sru"); dm,cm,am=E.dense_maps(a)
fr=golden.render_stencil(np.asarray(a.control_points,np.int64),a.patch_neighbors,a.patch_row_template,a.patch_row_local,a.stencil_weights,quantize.quantize_camera(cam,rate=1.0),stencil_frac_bits=int(a.stencil_frac_bits),double_sided=np.asarray(a.patch_double_sided),flip=np.asarray(a.patch_flip),visibility="microquad",**render_kwargs(a,disp_map=dm,alpha_map=am))
rgb,keep=golden.deferred_color(fr,color_map=cm,ambient=255,diffuse=0); rgb=np.asarray(rgb,np.int32)
rmask,rcat,rdepth,rrgb=E.rasterize_ref(units,cam,cats,uvtex); R=rrgb.astype(np.int32)
red=rgb[...,0]-(rgb[...,1]+rgb[...,2])/2.0; redr=R[...,0]-(R[...,1]+R[...,2])/2.0
br=rgb.mean(-1); brr=R.mean(-1)
skin=(R[...,0]>200)&(R[...,1]>175)&(R[...,2]>175)&(np.abs(R[...,0]-R[...,1])<45)
cand=np.asarray(keep,bool)&rmask&skin&(red>25)&(br<210)
ys,xs=np.nonzero(cand)
print("cand",len(ys))
ur=next(i for i,u in enumerate(units) if u.category=="脸皮"); u=units[ur]
tris=np.asarray(u.triangles,np.int64); ov=np.asarray(u.positions,float)
tp=ov[tris]; tuv=uvtex[ur][2] if uvtex[ur][2] is not None else uvtex[ur][0][tris]; tex=uvtex[ur][1]
tree=cKDTree(tp.mean(1)); depth=np.asarray(fr.depth,np.float64)/65536.0; f=float(cam.focal)
pid=np.asarray(fr.patch_id)
order=np.argsort(br[ys,xs])
for i in order[:12]:
    x,y=int(xs[i]),int(ys[i]); d=depth[y,x]
    vv=np.array([(x+0.5-w/2)*d/f, -(y+0.5-h/2)*d/f, -d,1.0])
    p=(vv@np.linalg.inv(np.asarray(cam.view,float)).T)[:3]
    _dd,idx=tree.query(p,k=8); idx=np.asarray(idx)
    T=tp[idx]; bary=bake._closest_bary(p[None,None,:],T[:,0],T[:,1],T[:,2])[0]
    q=bary[...,0:1]*T[:,0]+bary[...,1:2]*T[:,1]+bary[...,2:3]*T[:,2]
    d2=((q-p)**2).sum(-1); pick=int(d2.argmin())
    uvv=np.einsum("nc,ncd->nd",bary[pick][None,:],tuv[idx[pick]][None,:,:])[0]
    c,_=bake._sample_tex(tex,uvv[None,:])
    t0=T[pick]; n=np.cross(t0[1]-t0[0],t0[2]-t0[0]); n/=np.linalg.norm(n)
    e=np.asarray(cam.view,float)[:3,3]; vd=(p-e)/np.linalg.norm(p-e)
    print(f"px({x},{y}) ours={rgb[y,x]} ref={R[y,x]} pid={int(pid[y,x])} d={np.sqrt(d2[pick])*1000:.2f}mm uv={uvv.round(4)} tex={c.reshape(-1,3).astype(int)[0]} n·v={np.dot(n,vd):.2f} tri={idx[pick]}")
