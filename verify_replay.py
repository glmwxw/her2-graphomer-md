import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import GraphomerRevision
p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();root=Path(a.root);torch.set_num_threads(4)
rows=list(csv.DictReader((root/'data/candidates.csv').open()))
bundle=root/'results/candidate_segment_features.npz'
if bundle.exists():
    saved=np.load(bundle);parts=[[torch.from_numpy(saved[f'{i}_{s}']) for s in range(2)] for i in range(len(rows))]
else:
    parts=[]
    for r in rows:
        sides=[]
        for side in ['seq1','seq2']:
            x=torch.cat([torch.from_numpy(np.load(root/'feature_cache'/(hashlib.sha256(s.encode()).hexdigest()+'.npy'))).float() for s in r[side].split(':')])
            sides.append(F.adaptive_avg_pool1d(x.T[None],min(64,len(x)))[0].T.contiguous())
        parts.append(sides)
    np.savez_compressed(bundle,**{f'{i}_{s}':x.numpy() for i,pp in enumerate(parts) for s,x in enumerate(pp)})
x=torch.nn.utils.rnn.pad_sequence([torch.cat(pp) for pp in parts],batch_first=True)
c=torch.nn.utils.rnn.pad_sequence([torch.cat([torch.zeros(len(pp[0]),dtype=torch.long),torch.ones(len(pp[1]),dtype=torch.long)]) for pp in parts],batch_first=True,padding_value=-1)
mask=c>=0;t=torch.tensor([float(r['temperature_k']) for r in rows]);selection=json.loads((root/'results/model_selection.json').read_text());pred=[]
for run in selection['runs']:
    if run['config']!=selection['selected_config']:continue
    ck=torch.load(root/'results'/run['checkpoint'],map_location='cpu',weights_only=True)
    m=GraphomerRevision(input_dim=640,**{k:ck['config'][k] for k in ['hidden','layers','heads','dropout']});m.load_state_dict(ck['state_dict'],strict=True);m.eval()
    with torch.no_grad():pred.append((m(x,mask,c,t)+ck['offset']).numpy())
mean=np.mean(pred,axis=0)
expected=list(csv.DictReader((root/'results/candidate_predictions.csv').open()))
reference=np.array([[float(r['log10_kon']),float(r['log10_koff'])] for r in expected]);error=float(abs(mean-reference).max());assert error<1e-4,error
report={'strict_checkpoint_load':True,'candidate_rows':len(rows),'max_abs_log10_replay_error':error,'tolerance':1e-4,'passed':True,'python':sys.version,'torch':torch.__version__,'numpy':np.__version__}
(root/'results/replay_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rr=list(csv.DictReader((root/'results/evaluation_predictions.csv').open()));test=[r for r in rr if r['split']=='test']
fig,axs=plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
for ax,target in zip(axs,['kon','koff']):
    yy=np.array([float(r['measured_log10_'+target]) for r in test]);pp=np.array([float(r['predicted_log10_'+target]) for r in test]);ax.scatter(yy,pp,s=12,alpha=.45);lo=min(yy.min(),pp.min());hi=max(yy.max(),pp.max());ax.plot([lo,hi],[lo,hi],color='gray',ls='--');ax.set(xlabel='Measured log10 '+target,ylabel='Predicted log10 '+target,title='Held-out groups: '+target)
fig.savefig(root/'results/test_parity.png',dpi=600);fig.savefig(root/'results/test_parity.pdf');plt.close(fig)
