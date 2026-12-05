"""Frozen ESM features and leakage-controlled retrospective Graphomer retraining."""
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
os.environ.setdefault("HF_HUB_OFFLINE","1")
import argparse,csv,json,time,random,hashlib,traceback,collections
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import EsmModel,AutoTokenizer
from model import GraphomerRevision

p=argparse.ArgumentParser()
p.add_argument("--root",required=True)
p.add_argument("--epochs",type=int,default=100)
p.add_argument("--device",default="cuda:0")
args=p.parse_args()
root=Path(args.root);results=root/"results";results.mkdir(exist_ok=True)
cache=root/"feature_cache";cache.mkdir(exist_ok=True)
torch.set_num_threads(4)
device=torch.device(args.device)
if device.type=="cuda":torch.cuda.set_per_process_memory_fraction(.65,device)
started=time.time()
def status(stage,**kw):
    record=dict(stage=stage,elapsed_seconds=round(time.time()-started,1),**kw)
    temp=results/"status.tmp"
    temp.write_text(json.dumps(record,indent=2));temp.replace(results/"status.json")
    print(json.dumps(record),flush=True)
def load_csv(path):
    with path.open() as f:return list(csv.DictReader(f))
def save_csv(path,rows):
    if not rows:return
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def metrics(y,pred):
    answer={}
    targets=[("log10_kon",y[:,0],pred[:,0]),("log10_koff",y[:,1],pred[:,1]),
             ("log10_KD",y[:,1]-y[:,0],pred[:,1]-pred[:,0])]
    for name,a,b in targets:
        den=((a-a.mean())**2).sum()
        answer[name]=dict(n=len(a),MAE=float(abs(a-b).mean()),
            RMSE=float(np.sqrt(((a-b)**2).mean())),
            R2=float(1-((a-b)**2).sum()/den) if den>0 else None,
            Pearson_r=float(np.corrcoef(a,b)[0,1]) if a.std()>0 and b.std()>0 else None)
    return answer
def group_score(y,pred,groups):
    errors=np.abs(y-pred).mean(1)+.25*np.abs((y[:,1]-y[:,0])-(pred[:,1]-pred[:,0]))
    return float(np.mean([errors[groups==g].mean() for g in set(groups)]))
def seed(n):
    random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

try:
    rows=load_csv(root/"data/curated_kinetics.csv")
    candidates=load_csv(root/"data/candidates.csv")
    splits={s:np.array([i for i,r in enumerate(rows) if r["split"]==s],dtype=int)
            for s in ["train","validation","test","historical_external"]}
    assert all(len(v)>0 for v in splits.values())
    group=np.array([r["group"] for r in rows])
    for a in splits:
        for b in splits:
            if a!=b:assert not set(group[splits[a]])&set(group[splits[b]])
    y=np.array([[float(r["log10_kon"]),float(r["log10_koff"])] for r in rows],dtype=np.float32)
    allrows=rows+candidates
    sequences=sorted({chain for r in allrows for side in ("seq1","seq2") for chain in r[side].split(":")})
    if any(not s or set(s)-set("ACDEFGHIKLMNPQRSTVWY") for s in sequences):
        raise ValueError("Nonstandard or empty sequence; resolve before training")
    token=AutoTokenizer.from_pretrained(root/"esm150",local_files_only=True)
    esm=EsmModel.from_pretrained(root/"esm150",local_files_only=True).to(device).eval()
    model_config=json.loads((root/"esm150/config.json").read_text())
    status("feature_extraction",unique_chains=len(sequences),esm_config=model_config.get("_name_or_path","local"))
    def key(seq):return hashlib.sha256(seq.encode()).hexdigest()
    with torch.inference_mode():
        for i,s in enumerate(sequences):
            path=cache/(key(s)+".npy")
            if not path.exists():
                # Complete coverage, without silently dropping residues.
                accum=torch.zeros(len(s),640);counts=torch.zeros(len(s),1)
                begins=list(range(0,len(s),872))
                for start in begins:
                    end=min(start+1000,len(s))
                    sub=s[start:end]
                    inputs=token(sub,return_tensors="pt",add_special_tokens=True)
                    if inputs["input_ids"].shape[1]!=len(sub)+2:raise ValueError("Tokenizer residue mismatch")
                    features=esm(**{k:v.to(device) for k,v in inputs.items()}).last_hidden_state[0,1:-1].float().cpu()
                    accum[start:end]+=features;counts[start:end]+=1
                    if end==len(s):break
                assert (counts>0).all()
                np.save(path,(accum/counts).numpy().astype(np.float16))
            if i%20==0 or i+1==len(sequences):
                status("feature_extraction",done=i+1,total=len(sequences))
    del esm;torch.cuda.empty_cache()
    features=[]
    pooled=[]
    for r in allrows:
        parts=[];means=[]
        for side in ("seq1","seq2"):
            x=torch.cat([torch.from_numpy(np.load(cache/(key(s)+".npy"))).float() for s in r[side].split(":")])
            means.append(x.mean(0).numpy())
            # Ordered segment means include all residues; this is not an atom graph.
            n=min(64,len(x))
            parts.append(F.adaptive_avg_pool1d(x.T[None],n)[0].T.contiguous())
        features.append(parts)
        pooled.append(np.concatenate([*means,[(float(r["temperature_k"])-298.15)/25]]))
    pooled=np.asarray(pooled,dtype=np.float32)
    np.savez_compressed(results/"pooled_features.npz",x=pooled)
    temperatures=torch.tensor([float(r["temperature_k"]) for r in allrows])
    def batch(indices):
        x=[];chains=[]
        for i in indices:
            a,b=features[int(i)];x.append(torch.cat([a,b]));chains.append(torch.cat([torch.zeros(len(a),dtype=torch.long),torch.ones(len(b),dtype=torch.long)]))
        lengths=torch.tensor([len(a) for a in x])
        xx=nn.utils.rnn.pad_sequence(x,batch_first=True)
        cc=nn.utils.rnn.pad_sequence(chains,batch_first=True,padding_value=-1)
        valid=torch.arange(xx.shape[1])[None]<lengths[:,None]
        return xx.to(device),valid.to(device),cc.to(device),temperatures[np.asarray(indices)].to(device)
    def predict(model,indices,offset):
        model.eval();pred=[]
        with torch.no_grad():
            for start in range(0,len(indices),32):
                pred.append((model(*batch(indices[start:start+32]))+offset).cpu().numpy())
        return np.concatenate(pred)
    tr=splits["train"];va=splits["validation"]
    offset=torch.tensor(y[tr].mean(0),device=device)
    target_scale=torch.tensor(y[tr].std(0).clip(.1),device=device)
    counts=collections.Counter(group[tr]);weights=np.array([1/counts[g] for g in group[tr]])
    weights/=weights.mean();sample_weights={int(i):float(w) for i,w in zip(tr,weights)}
    configs=[dict(hidden=32,layers=1,heads=4,dropout=.4,lr=.0001),
             dict(hidden=64,layers=1,heads=4,dropout=.4,lr=.0001)]
    protocol=dict(esm="esm2_t30_150M_UR50D",esm_frozen=True,per_chain_context_max=1000,
        overlap=128,max_segment_tokens_per_partner=64,configs=configs,seeds=[42,2026],
        max_epochs=args.epochs,early_stopping_patience=15,
        selection="mean over validation protein groups of rate MAE + 0.25 logKD MAE",
        data_sha256=hashlib.sha256((root/"data/curated_kinetics.csv").read_bytes()).hexdigest(),
        group_weight="inverse group size",weight_decay=.05,rate_loss="training-standard-deviation normalized",ratio_loss_weight=.1,caveat="Round2 retrospective development; prior test results already inspected; no fresh independent validation")
    (results/"protocol.json").write_text(json.dumps(protocol,indent=2))
    runs=[]
    for ci,cfg in enumerate(configs):
        for sd in [42,2026]:
            seed(sd)
            model=GraphomerRevision(input_dim=640,**{k:cfg[k] for k in ["hidden","layers","heads","dropout"]}).to(device)
            optimizer=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=.05)
            scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",factor=.5,patience=5)
            best=float("inf");patience=0;history=[];best_epoch=0
            dest=results/f"graphomer_c{ci}_seed{sd}.pt"
            for epoch in range(1,args.epochs+1):
                model.train();order=np.random.permutation(tr);losses=[]
                for start in range(0,len(order),32):
                    ids=order[start:start+32]
                    prediction=model(*batch(ids))+offset
                    truth=torch.tensor(y[ids],device=device)
                    per=F.smooth_l1_loss(prediction/target_scale,truth/target_scale,reduction="none").mean(1)
                    per+=.1*F.smooth_l1_loss(prediction[:,1]-prediction[:,0],truth[:,1]-truth[:,0],reduction="none")
                    w=torch.tensor([sample_weights[int(i)] for i in ids],device=device)
                    loss=(per*w).sum()/w.sum()
                    optimizer.zero_grad();loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
                    losses.append(float(loss.detach()))
                pv=predict(model,va,offset);score=group_score(y[va],pv,group[va]);scheduler.step(score)
                history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),validation_group_score=score))
                if score<best-1e-5:
                    best=score;best_epoch=epoch;patience=0
                    torch.save(dict(state_dict=model.state_dict(),config=cfg,seed=sd,offset=offset.cpu(),
                                    input_dim=640,epoch=epoch,validation_score=best),dest)
                else:patience+=1
                status("training",config=ci,seed=sd,epoch=epoch,best_epoch=best_epoch,
                       train_loss=float(np.mean(losses)),validation_group_score=score,best_validation_score=best)
                if patience>=15:break
            save_csv(results/f"history_c{ci}_seed{sd}.csv",history)
            runs.append(dict(config=ci,seed=sd,checkpoint=dest.name,best_epoch=best_epoch,score=best))
            del model;torch.cuda.empty_cache()
    chosen=min(range(len(configs)),key=lambda ci:np.mean([r["score"] for r in runs if r["config"]==ci]))
    (results/"model_selection.json").write_text(json.dumps(dict(runs=runs,selected_config=chosen),indent=2))
    members=[]
    for run in runs:
        if run["config"]!=chosen:continue
        checkpoint=torch.load(results/run["checkpoint"],map_location="cpu",weights_only=True)
        cfg=checkpoint["config"]
        model=GraphomerRevision(input_dim=640,**{k:cfg[k] for k in ["hidden","layers","heads","dropout"]}).to(device)
        model.load_state_dict(checkpoint["state_dict"],strict=True)
        members.append(predict(model,np.arange(len(allrows)),checkpoint["offset"].to(device)))
        del model
    ensemble=np.mean(members,axis=0)
    evaluations={s:metrics(y[ids],ensemble[ids]) for s,ids in splits.items()}
    # Baseline chooses regularization on validation only.
    x=pooled[:len(rows)].astype(np.float64)
    mu=x[tr].mean(0);scale=x[tr].std(0);scale[scale<1e-6]=1.
    xt=(x[tr]-mu)/scale
    ym=y[tr].mean(0);rhs=y[tr]-ym
    kernel=xt@xt.T
    scores=[];ridge_predictions={}
    for alpha in [1.,100.,10000.]:
        dual=np.linalg.solve(kernel+alpha*np.eye(len(tr)),rhs)
        vp=((x[va]-mu)/scale)@xt.T@dual+ym
        scores.append((group_score(y[va],vp,group[va]),alpha))
    alpha=min(scores)[1]
    dual=np.linalg.solve(kernel+alpha*np.eye(len(tr)),rhs)
    ridge_predictions=((pooled.astype(np.float64)-mu)/scale)@xt.T@dual+ym
    np.savez_compressed(results/"ridge_baseline.npz",mu=mu,scale=scale,train_x=xt,dual=dual,offset=ym,alpha=alpha)
    report=dict(graphomer=evaluations,baseline_ridge={s:metrics(y[ids],ridge_predictions[ids]) for s,ids in splits.items()},
                ridge_alpha=alpha,selection_uses_test=False,
                interpretation="Test scores are retrospective group-held-out estimates. No target guarantee.")
    (results/"metrics.json").write_text(json.dumps(report,indent=2))
    prediction_rows=[]
    for i,r in enumerate(rows):
        prediction_rows.append(dict(id=r["id"],split=r["split"],group=r["group"],temperature_k=r["temperature_k"],
            measured_log10_kon=float(y[i,0]),measured_log10_koff=float(y[i,1]),
            predicted_log10_kon=float(ensemble[i,0]),predicted_log10_koff=float(ensemble[i,1])))
    save_csv(results/"evaluation_predictions.csv",prediction_rows)
    candidate_rows=[]
    for j,r in enumerate(candidates):
        i=len(rows)+j
        wi=next(len(rows)+k for k,w in enumerate(candidates) if w["id"]=="origin" and w["temperature_k"]==r["temperature_k"])
        logon,logoff=map(float,ensemble[i]);kd=10**(logoff-logon+9)
        foldon=10**(logon-float(ensemble[wi,0]));foldoff=10**(logoff-float(ensemble[wi,1]))
        agreement=[]
        for member in members:
            a,b=map(float,member[i]);wa,wb=map(float,member[wi])
            agreement.append(a>wa and b>wb and 20<=10**(b-a+9)<=100)
        candidate_rows.append(dict(id=r["id"],temperature_k=r["temperature_k"],log10_kon=logon,log10_koff=logoff,
            kon_M_inverse_s_inverse=10**logon,koff_s_inverse=10**logoff,KD_nM=kd,
            kon_fold_vs_predicted_origin=foldon,koff_fold_vs_predicted_origin=foldoff,
            meets_mean_targets=foldon>1 and foldoff>1 and 20<=kd<=100,
            ensemble_members_meeting_targets=sum(agreement),ensemble_members=len(members),
            log10_kon_seed_sd=float(np.std([m[i,0] for m in members])),
            log10_koff_seed_sd=float(np.std([m[i,1] for m in members])),
            status="Unvalidated computational prediction; seed spread is not a confidence interval"))
    save_csv(results/"candidate_predictions.csv",candidate_rows)
    status("complete",selected_config=chosen,metrics="metrics.json",candidate_results="candidate_predictions.csv",
           mean_target_hits=sum(r["meets_mean_targets"] for r in candidate_rows),total_candidate_conditions=len(candidate_rows))
except Exception as e:
    status("failed",error=repr(e))
    (results/"error.txt").write_text(traceback.format_exc())
    raise
