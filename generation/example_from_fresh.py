"""We reconstruct Figure 1 from the new paired images, scores and local key."""
from pathlib import Path
import json,os,sys,hashlib,argparse
import pandas as pd
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--work',type=Path,required=True)
p.add_argument('--robin',type=Path,required=True)
p.add_argument('--out', type=Path,required=True)
a=p.parse_args()
run=a.work.resolve()/'run'
if not (run/'verified.json').is_file() or not (run.parent/'src/engine.py').is_file():
    p.error('Incomplete study workspace')
if not (a.robin/'ckpts/optimized_r5_15_step10.pt').is_file():
    p.error('Missing ROBIN checkpoint')
os.environ['P3_ROBIN']=str(a.robin.resolve())
sys.path.insert(0,str(run.parent/'src'))
dest=a.out.resolve()
dest.mkdir(exist_ok=False,parents=True)
os.chdir(dest)
from external import require,json_bytes

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def load(f):
    return json.loads(f.read_bytes())
def read(f):
    return pd.read_csv(f,float_precision="round_trip")
def example(root,dest):
    from engine import trkey,CKPT,get_watermarking_mask,wmargs,torch
    sealed=load(root/'sealed.json')
    require(sha(CKPT)==sealed['robin/ckpts/optimized_r5_15_step10.pt'],'Wrong ROBIN key')
    k=torch.load(CKPT,map_location='cpu',weights_only=True)['opt_wm']
    m=get_watermarking_mask(k,wmargs,'cpu')
    t,u=trkey()
    kk=[(k,m),(t,u)]
    pairs=[]
    for (key,mask),n in zip(kk,[628,317]):
        w=key[0,3].detach().cpu().numpy()
        region=mask[0,3].cpu().numpy()
        require(region.sum()==n and region[14:49,15:50].sum()==n,'Key not shown completely')
        pairs.append(np.where(region,np.log1p(abs(w)),np.nan)[14:49,15:50])
    # We use the same held-out subject and prompt ID as in Figure 1.
    pid=262
    plan=read(root/'plan.csv')
    require((plan.loc[plan.prompt_id==pid,'split']=='test').all(),'Illustration entered calibration')
    images=[]
    audit={}
    for kind in ('clean','robin','tree'):
        path=root/f'images/seed_0/{kind}/{pid:06}.jpg'
        record=load(root/f'parts/generation/0_{kind}_{pid//10*10:04}.json')
        require(sha(path)==record['sha256'][pid%10] and record['seal']==sha(root/'sealed.json'),'Example mismatch')
        audit[kind]=sha(path)
        images.append(Image.open(path).convert('RGB'))
    labels=['Control','ROBIN','Tree-Ring','ROBIN key','Tree-Ring key']
    fig=plt.figure(figsize=(7.2,2.95),facecolor='white')
    color=matplotlib.colormaps['viridis'].copy()
    color.set_bad('#f4f6f8')
    norm=Normalize(min(np.nanmin(w) for w in pairs),max(np.nanmax(w) for w in pairs))
    for j,label in enumerate(labels):
        x=.011+j*.186
        ax=fig.add_axes([x,.472,.172,.42])
        ax.set_axis_off()
        ax.set_title(label,fontsize=8.2,fontweight='bold',pad=4,color='#102b47')
        if j<3:
            ax.imshow(images[j])
        else:
            tile=ax.imshow(pairs[j-3],cmap=color,norm=norm,interpolation='nearest')
    cb=fig.colorbar(tile,cax=fig.add_axes([.944,.472,.010,.42]))
    cb.ax.tick_params(labelsize=6.3,length=2,pad=1)
    cb.outline.set_visible(False)
    fig.text(.011,.373,'ROBIN decisions for the same pair',fontsize=8.4,color='#102b47',weight='bold')
    scores=read(root/'main.csv')
    v=scores[(scores.seed==0)&(scores.prompt_id==pid)].pivot(index='attack_id',columns='label',values='score_z')
    tau=sorted(scores[(scores.seed==0)&(scores.attack_id=='none')&(scores.label==0)&scores.prompt_id.isin(plan[plan.split=='cal'].prompt_id)].score_z)[475]
    fig.text(.989,.373,f'Seed 0    /    prompt 262    /    M3 cutoff {tau:.3f}',ha='right',fontsize=7.6,color='#314c61')
    cells=[['Processing','Control score','Decision','ROBIN score','Decision']]
    for a,label in [('none','Unmodified'),('jpeg_q50','JPEG 50'),('noise_s005','Noise 0.05'),('rotation','Rotation 10°')]:
        x,y=v.loc[a]
        cells.append([label,f'{x:.3f}','Positive' if x>tau else 'Negative',f'{y:.3f}','Positive' if y>tau else 'Negative'])
    ax=fig.add_axes([.01,.006,.98,.332])
    ax.axis('off')
    tbl=ax.table(cellText=cells,cellLoc='center',colWidths=[.24,.20,.18,.20,.18],bbox=[0,0,1,1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.2)
    for (i,j),cell in tbl.get_celld().items():
        cell.set_linewidth(0)
        cell.set_facecolor('#183d5a' if not i else '#eaf1f4' if i%2 else '#f9fafb')
        txt=cell.get_text()
        txt.set_color('white' if not i else '#913b18' if (j==2 and cells[i][j]=='Positive') or (j==4 and cells[i][j]=='Negative') else '#183d5a')
        if i==0: txt.set_weight('bold')
    fig.savefig(dest/'example.pdf',dpi=340,metadata={'CreationDate':None})
    plt.close(fig)
    (dest/'example.tex').write_text(r"""\begin{figure*}[width=\FullWidth,pos=t]
\centering
\includegraphics[width=.99\FullWidth]{example.pdf}
\caption{We generate three images from a common held-out prompt and initial latent draw.
We plot both channel-3 Fourier keys on a common
$\log(1+|w|)$ scale in the central $35\times35$ window. In the lower panel,
we compare the unrounded control and ROBIN scores
with the seed-0 cutoff at $\alpha=0.05$.}
\label{fig:flow}
\end{figure*}
""",encoding='utf8')
    return dict(source_sha256=audit,cutoff=float(tau),table=cells)


if __name__=='__main__':
    report=example(run,dest)
    (dest/'example.json').write_bytes(json_bytes(report))
