import os, sys, json
from pathlib import Path
from contextlib import ExitStack
R="/workspace/VLA-MI/scripts/shortcut"
for p in (R+"/circuit", R, R+"/sae", R+"/train"): sys.path.insert(0,p)
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"; os.environ["CUDA_VISIBLE_DEVICES"]="1"
import numpy as np, torch
from collect import dataset_source, gpu_lock, noise_for, resolve_model
from lrm import Parts, Frozen, trace_forward, trace_prefix, trace_step, total_effects
from phase0 import text_groups, prefix_groups, spearman, GRIP
from torch.utils.data import DataLoader, Subset
from lerobot.datasets.lerobot_dataset import LeRobotDataset
with ExitStack() as st:
    gpu_lock(st,[1],allow_any=True)
    from common import load_policy
    m=resolve_model("pi05lib",Path("/outputs/VLA-shortcut-exps"))
    policy,pre,_,_,_,tok,_=load_policy("pi05",m["ckpt"],"libero_spatial",10,"cuda",m["adapter"])
    repo,root,rev=dataset_source(Path("/outputs/VLA-shortcut-exps"))
    ds=LeRobotDataset(repo,root=root,revision=rev,episodes=[379])
    cols=ds.hf_dataset.select_columns(["episode_index","frame_index"]).to_pandas()
    idx=cols.index[cols.frame_index==60][0]
    batch=next(iter(DataLoader(Subset(ds,[idx]),batch_size=1))); obs=pre(batch)
    cfg=policy.config
    noise=noise_for(batch["episode_index"].numpy(),batch["frame_index"].numpy(),(cfg.chunk_size,cfg.max_action_dim),0).cuda()
    model=policy.model; model.to(torch.float32); model.paligemma_with_expert.precision=torch.float32; model.requires_grad_(False)
    parts=Parts.from_model(model)
    with torch.no_grad():
        images,im=policy._preprocess_images(obs); tokens=obs["observation.language.tokens"]; masks=obs["observation.language.attention_mask"]
        pe,ppad,patt=model.embed_prefix(images,im,tokens,masks)
    fz=trace_forward(parts,pe,ppad,patt,noise)
    groups=prefix_groups((pe.shape[1]-tokens.shape[1])//len(images),[bool(x[0]) for x in im],text_groups(tok,tokens[0].tolist(),masks[0].bool().tolist()))
    out={}
    for k in (0,9):
        J0=float(fz.v[k][0,0,GRIP])
        TEp,TEs=total_effects(parts,fz,k,lambda o,k=k:o[k][0,0,GRIP])
        # true gradient of the original (nothing frozen)
        dp=[torch.zeros_like(y,requires_grad=True) for y in fz.pre_mlp]; ds_=[torch.zeros_like(y,requires_grad=True) for y in fz.suf_mlp[k]]
        edit={("pre",None,i):(lambda y,i=i:y+dp[i]) for i in range(18)}; edit.update({("suf",k,i):(lambda y,i=i:y+ds_[i]) for i in range(18)})
        g=Frozen(prefix_embs=fz.prefix_embs,prefix_pad=fz.prefix_pad,pre_mask4d=fz.pre_mask4d,pre_pos=fz.pre_pos); g.times,g.dt=fz.times,fz.dt
        with torch.enable_grad():
            trace_prefix.__wrapped__(parts,g,edit); v=trace_step.__wrapped__(parts,g,k,fz.x[k],edit); v[0,0,GRIP].backward()
        TGp=torch.stack([(y*d.grad).sum(-1) if d.grad is not None else torch.zeros(y.shape[:-1],device=y.device) for y,d in zip(fz.pre_mlp,dp)],1)
        TGs=torch.stack([(y*d.grad).sum(-1) for y,d in zip(fz.suf_mlp[k],ds_)],1)
        rows=[]
        for li in range(18):
            for gname in ["cam1","cam2","instr","state","all_suf"]:
                if gname=="all_suf":
                    te=float(TEs[0,li].sum()); tg=float(TGs[0,li].sum()); key=("suf",k,li); msk=None
                else:
                    msk=torch.from_numpy(groups==gname).cuda(); te=float(TEp[0,li][msk].sum()); tg=float(TGp[0,li][msk].sum()); key=("pre",None,li)
                for a in (0.9,0.99,0.999):
                    if msk is None: fn=lambda y,a=a:y*a
                    else:
                        def fn(y,a=a,msk=msk):
                            y=y.clone(); y[:,msk]=y[:,msk]*a; return y
                    g2=Frozen(prefix_embs=fz.prefix_embs,prefix_pad=fz.prefix_pad,pre_mask4d=fz.pre_mask4d,pre_pos=fz.pre_pos); g2.times,g2.dt=fz.times,fz.dt
                    trace_prefix(parts,g2,{key:fn}); vn=trace_step(parts,g2,k,fz.x[k],{key:fn})
                    rows.append(dict(layer=li,group=gname,alpha=a,actual=(float(vn[0,0,GRIP])-J0)/(1-a),te=-te,tg=-tg))
        import pandas as pd
        d=pd.DataFrame(rows)
        for a,dd in d.groupby("alpha"):
            ac=dd.actual.to_numpy()
            for pk in ("te","tg"):
                pa=dd[pk].to_numpy()
                print(f"k={k} alpha={a} pred={pk}: sign {np.mean(np.sign(pa)==np.sign(ac)):.2f} pearson {np.corrcoef(pa,ac)[0,1]:.3f} spearman|.| {spearman(np.abs(pa),np.abs(ac)):.3f}")
        d.to_csv(f"/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase0/run2/diag/diag_k{k}.csv",index=False)
