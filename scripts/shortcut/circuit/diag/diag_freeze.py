import os, sys
from pathlib import Path
from contextlib import ExitStack
R="/workspace/VLA-MI/scripts/shortcut"
for p in (R+"/circuit", R, R+"/sae", R+"/train"): sys.path.insert(0,p)
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"; os.environ["CUDA_VISIBLE_DEVICES"]="1"
import numpy as np, torch, pandas as pd
from collect import dataset_source, gpu_lock, noise_for, resolve_model
import lrm as L
from phase0 import text_groups, prefix_groups, spearman, GRIP
from torch.utils.data import DataLoader, Subset
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb, repeat_kv

def fwd(parts, fz, k, dp, ds, fa_pre, fa_suf, fn_pre, fn_suf):
    """original forward of prefix + step k with live MLPs; optional freezing of attention P / norm inv per stream"""
    lm, ae = parts.lm, parts.ae
    h = fz.prefix_embs; cos, sin = lm.rotary_emb(h, fz.pre_pos); Ks=[];Vs=[]
    for i, layer in enumerate(lm.layers):
        att=layer.self_attn; inv1,inv2=fz.pre_inv[i]
        if not fn_pre: inv1=L._inv_rms(h,layer.input_layernorm.eps)
        x=L._norm_plain(layer.input_layernorm,h,inv1)
        q=L._heads(att.q_proj,x,att.head_dim); kk=L._heads(att.k_proj,x,att.head_dim); v=L._heads(att.v_proj,x,att.head_dim)
        q,kk=apply_rotary_pos_emb(q,kk,cos,sin); Ks.append(kk); Vs.append(v)
        if fa_pre: p=fz.pre_P[i]
        else: p=torch.softmax(torch.matmul(q,repeat_kv(kk,8).transpose(2,3))*att.scaling+fz.pre_mask4d,-1)
        h=h+att.o_proj(L._merge(torch.matmul(p,repeat_kv(v,8))))
        if not fn_pre: inv2=L._inv_rms(h,layer.post_attention_layernorm.eps)
        h=h+layer.mlp(L._norm_plain(layer.post_attention_layernorm,h,inv2))+dp[i]
    x_t=fz.x[k]; h=parts.action_in_proj(x_t); pos=fz.suf_pos[k]; cos,sin=ae.rotary_emb(h,pos)
    for i, layer in enumerate(ae.layers):
        att=layer.self_attn; (inv1,inv2),(m1,m2)=fz.suf_inv[k][i],fz.suf_mod[k][i]
        if not fn_suf: inv1=L._inv_rms(h,layer.input_layernorm.eps)
        xx=L._norm_ada(h,inv1,m1)
        q=L._heads(att.q_proj,xx,att.head_dim); kk=L._heads(att.k_proj,xx,att.head_dim); vv=L._heads(att.v_proj,xx,att.head_dim)
        q,kk=apply_rotary_pos_emb(q,kk,cos,sin)
        kall=repeat_kv(torch.cat([Ks[i],kk],2),8); vall=repeat_kv(torch.cat([Vs[i],vv],2),8)
        if fa_suf: p=fz.suf_P[k][i]
        else: p=torch.softmax(torch.matmul(q,kall.transpose(2,3))*att.scaling+fz.suf_mask4d[k],-1)
        h=h+att.o_proj(L._merge(torch.matmul(p,vall)))*m1[2]
        if not fn_suf: inv2=L._inv_rms(h,layer.post_attention_layernorm.eps)
        h=h+(layer.mlp(L._norm_ada(h,inv2,m2))+ds[i])*m2[2]
    invf,mf=fz.suf_final[k]
    if not fn_suf: invf=L._inv_rms(h,ae.norm.eps)
    return parts.action_out_proj(L._norm_ada(h,invf,mf)[:,-parts.chunk_size:])

with ExitStack() as st:
    gpu_lock(st,[1],allow_any=True)
    from common import load_policy
    m=resolve_model("pi05lib",Path("/outputs/VLA-shortcut-exps"))
    policy,pre,_,_,_,tok,_=load_policy("pi05",m["ckpt"],"libero_spatial",10,"cuda",m["adapter"])
    repo,root,rev=dataset_source(Path("/outputs/VLA-shortcut-exps"))
    ds_=LeRobotDataset(repo,root=root,revision=rev,episodes=[379,807])
    cols=ds_.hf_dataset.select_columns(["episode_index","frame_index"]).to_pandas()
    model=policy.model; cfg=policy.config
    obsl=[]
    for idx in cols.index[cols.frame_index==60].tolist():
        b=next(iter(DataLoader(Subset(ds_,[idx]),batch_size=1))); obsl.append((b,pre(b)))
    model.to(torch.float32); model.paligemma_with_expert.precision=torch.float32; model.requires_grad_(False)
    parts=L.Parts.from_model(model)
    configs={"none (true grad)":(0,0,0,0),"all frozen (LRM)":(1,1,1,1),"attn frozen only":(1,1,0,0),"norm frozen only":(0,0,1,1),
             "prefix attn only":(1,0,0,0),"action attn only":(0,1,0,0),"prefix norm only":(0,0,1,0),"action norm only":(0,0,0,1)}
    rows=[]
    for oi,(b,obs) in enumerate(obsl):
        noise=noise_for(b["episode_index"].numpy(),b["frame_index"].numpy(),(cfg.chunk_size,cfg.max_action_dim),0).cuda()
        with torch.no_grad():
            images,im=policy._preprocess_images(obs); tokens=obs["observation.language.tokens"]; masks=obs["observation.language.attention_mask"]
            pe,ppad,patt=model.embed_prefix(images,im,tokens,masks)
        fz=L.trace_forward(parts,pe,ppad,patt,noise)
        groups=prefix_groups(256,[bool(x[0]) for x in im],text_groups(tok,tokens[0].tolist(),masks[0].bool().tolist()))
        for k in (0,9):
            res={}
            for name,flags in configs.items():
                dp=[torch.zeros_like(y,requires_grad=True) for y in fz.pre_mlp]; dss=[torch.zeros_like(y,requires_grad=True) for y in fz.suf_mlp[k]]
                v=fwd(parts,fz,k,dp,dss,*[bool(f) for f in flags])
                assert float((v-fz.v[k]).abs().max())<1e-4, name
                v[0,0,GRIP].backward()
                res[name]=(torch.stack([(y*d.grad).sum(-1) if d.grad is not None else torch.zeros(y.shape[:-1],device=y.device) for y,d in zip(fz.pre_mlp,dp)],1)[0],
                           torch.stack([(y*d.grad).sum(-1) for y,d in zip(fz.suf_mlp[k],dss)],1)[0])
            for li in range(18):
                for gname in ["cam1","cam2","instr","state","act"]:
                    r=dict(obs=oi,k=k,layer=li,group=gname)
                    for name,(P,Sf) in res.items():
                        r[name]=float(Sf[li].sum()) if gname=="act" else float(P[li][torch.from_numpy(groups==gname).cuda()].sum())
                    rows.append(r)
    d=pd.DataFrame(rows); d.to_csv("/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase0/run2/diag/diag_freeze.csv",index=False)
    ref=d["none (true grad)"].to_numpy()
    for name in configs:
        if name.startswith("none"): continue
        for sub,dd in [("all",d),("prefix nodes",d[d.group!="act"]),("action nodes",d[d.group=="act"])]:
            a=dd[name].to_numpy(); t=dd["none (true grad)"].to_numpy()
            print(f"{name:20s} {sub:13s} pearson {np.corrcoef(a,t)[0,1]:+.3f} sign {np.mean(np.sign(a)==np.sign(t)):.2f} |a|/|t| median {np.median(np.abs(a)/np.maximum(np.abs(t),1e-9)):.2f}")
