import os, sys
from pathlib import Path
from contextlib import ExitStack
R="/workspace/VLA-MI/scripts/shortcut"
for p in (R+"/circuit", R, R+"/sae", R+"/train"): sys.path.insert(0,p)
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"; os.environ["CUDA_VISIBLE_DEVICES"]="1"
import torch
from collect import dataset_source, gpu_lock, noise_for, resolve_model
import lrm as L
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
    b=next(iter(DataLoader(Subset(ds,[cols.index[cols.frame_index==60][0]]),batch_size=1))); obs=pre(b)
    model=policy.model; cfg=policy.config; model.to(torch.float32); model.paligemma_with_expert.precision=torch.float32; model.requires_grad_(False)
    parts=L.Parts.from_model(model)
    noise=noise_for(b["episode_index"].numpy(),b["frame_index"].numpy(),(cfg.chunk_size,cfg.max_action_dim),0).cuda()
    hs={"pre":[], "ae0":[], "ae9":[]}
    # capture residual inputs of each layer via forward pre-hooks is not possible (no module call) -> wrap mlp to see post-attn residual? use rms: record x before norm by monkeypatching _inv_rms
    orig=L._inv_rms; cur=[None]
    def spy(x,eps):
        if cur[0] is not None: hs[cur[0]].append(x.detach())
        return orig(x,eps)
    L._inv_rms=spy
    with torch.no_grad():
        images,im=policy._preprocess_images(obs); tokens=obs["observation.language.tokens"]; masks=obs["observation.language.attention_mask"]
        pe,ppad,patt=model.embed_prefix(images,im,tokens,masks)
        mask4d,pos=L.prefix_masks(ppad,patt)
        fz=L.Frozen(prefix_embs=pe,prefix_pad=ppad,pre_mask4d=mask4d,pre_pos=pos); fz.times,fz.dt=L.step_times(10)
        cur[0]="pre"; L.trace_prefix(parts,fz)
        x=noise
        for k in range(10):
            cur[0]={0:"ae0",9:"ae9"}.get(k); v=L.trace_step(parts,fz,k,x); x=x+fz.dt*v
    valid=ppad[0]
    for key,lst in hs.items():
        print(key, "norm inputs:",len(lst))
        for j,h in enumerate(lst[::2]):  # input_layernorm inputs = layer residual inputs
            h=h[0]
            if key=="pre": h=h[valid]
            sq=h**2; share=(sq.max(-1).values/sq.sum(-1)); top=sq.mean(0).topk(3)
            print(f"  layer {j:2d}: rms {h.pow(2).mean(-1).sqrt().median():8.2f}  top-1 channel share of Σh² median {share.median():.3f}  top channels {top.indices.tolist()}")
