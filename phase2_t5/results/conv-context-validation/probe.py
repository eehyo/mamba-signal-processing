import csv
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
from evaluate import evaluation_data, load_checkpoint

root=Path("phase2_t5")
out=root/"results/conv-context-validation"
out.mkdir(exist_ok=True)
rows=[]
scans=["raster","snake","random","blockwise","spiral"]
with torch.inference_mode():
 for scan in scans:
  for width,folder in [(4,"checkpoints"),(1,"checkpoints-dconv1")]:
   for seed in range(3):
    model,c=load_checkpoint(root/folder/scan/f"seed_{seed}/best.pt","cuda")
    x,y=evaluation_data(c,"mamba_starter/data/fashion")
    block=model.layers[0];mx=block.mixer
    w=mx.conv1d.weight[:,0,:]
    sums=torch.zeros(2,device="cuda",dtype=torch.float64)
    for batch in torch.from_numpy(x).split(128):
     u=mx.in_proj(block.norm(model.input_proj(batch.cuda()))).chunk(2,-1)[0]
     actual=mx.conv1d(u.transpose(1,2))[:,:,:196].transpose(1,2)[:,3:]
     flat=u[:,3:]*w.sum(-1)+mx.conv1d.bias
     sums+=torch.stack([(actual-flat).square().sum(dtype=torch.float64),actual.square().sum(dtype=torch.float64)])
    val=100*float((sums[0]/sums[1]).sqrt())
    rows.append((scan,width,seed,val))
    print(scan,width,seed,round(val,3),flush=True)
with (out/'context_change.csv').open('w') as f:
 writer=csv.writer(f);writer.writerow(['scan','d_conv','seed','relative_rms_change_pct']);writer.writerows(rows)
fig,ax=plt.subplots(figsize=(7.2,3.7),layout='constrained')
for i,scan in enumerate(scans):
 vals=[v for s,k,_,v in rows if s==scan and k==4]
 ax.bar(i,np.mean(vals),color='#315BDD' if scan=='random' else '#a4b5de',width=.62)
 ax.scatter([i-.07,i,i+.07],vals,s=18,c='#25344a',zorder=3)
 print(scan,np.mean(vals),np.std(vals,ddof=1))
ax.set_xticks(range(5),[s.title() for s in scans]);ax.set_ylabel('Relative RMS change (%)');ax.set_title('First convolution response to replacing past pixels');ax.set_ylim(bottom=0);ax.spines[['right','top']].set_visible(False)
fig.savefig(out/'context_change.png',dpi=180)
