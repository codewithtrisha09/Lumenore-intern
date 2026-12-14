import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CLASSES = ['bar', 'line', 'pie', 'scatter', 'table_kpi']

def generate(n=300):
    rng = np.random.default_rng(42)
    for label in CLASSES:
        folder = Path('dataset/synthetic') / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            with plt.style.context(rng.choice(['default','ggplot','dark_background','bmh','seaborn-v0_8-whitegrid'])):
                fig, ax = plt.subplots(figsize=(rng.uniform(3,7),rng.uniform(2.5,5)))
                k = int(rng.integers(4,10)); x = np.arange(k); y = rng.uniform(5,100,k)
                color = rng.choice(['tab:blue','tab:orange','tab:green','tab:red','tab:purple','teal'])
                if label == 'bar':
                    if rng.random()<.3: ax.barh(x,y,color=color)
                    else: ax.bar(x,y,color=color,width=rng.uniform(.4,.9))
                elif label == 'line': ax.plot(x,y,color=color,marker=rng.choice(['o','None','s']),linewidth=rng.uniform(1,3))
                elif label == 'pie': ax.pie(y, labels=[str(j) for j in x] if rng.random()<.5 else None, startangle=rng.uniform(0,360), wedgeprops={'width': .45 if rng.random()<.25 else 1})
                elif label == 'scatter':
                    a=rng.uniform(0,100,50); ax.scatter(a,a*rng.uniform(-1,1)+rng.normal(0,20,50),s=rng.uniform(8,60),color=color,alpha=.8)
                else:
                    ax.axis('off')
                    if i%2: ax.text(.5,.65,rng.choice(['Revenue','Total sales','Customers']),ha='center',transform=ax.transAxes,fontsize=14); ax.text(.5,.35,f'{rng.integers(100,99999):,}',ha='center',transform=ax.transAxes,fontsize=32,fontweight='bold')
                    else:
                        t=ax.table(cellText=rng.integers(1,999,(k,3)),colLabels=['Item','Sales','Total'],loc='center',cellLoc='center'); t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1,1.3)
                if label!='table_kpi' and rng.random()<.7: ax.set_title(rng.choice(['Monthly report','Performance','Sales overview','Summary']))
                fig.tight_layout(); fig.savefig(folder/f'{i:05}.png',dpi=int(rng.integers(75,125))); plt.close(fig)
        print(label, n)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--count',type=int,default=300); generate(p.parse_args().count)