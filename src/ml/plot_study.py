"""Render saved validation learning curves; never trains models or loads test labels.

Run with: uv run --locked --with matplotlib python -m src.ml.plot_study ARTIFACT_DIR
"""
import argparse
import json
from pathlib import Path


def plot_study(artifact_dir,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=json.loads((artifact_dir/'phase5/learning_curves.json').read_text())
    output.parent.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(15,4.9),layout='constrained')
    colors={'eu_only':'#1b6ca8','all_regions':'#c85a19'}
    labels={'eu_only':'EU-only','all_regions':'EU + NA + KR'}
    for variant in ('eu_only','all_regions'):
        rows=sorted([r for r in data['curves'] if r['variant']==variant],key=lambda r:r['training_n'])
        for model,style,marker in (('calibrated_engine','-','o'),('residual_candidate','--','s')):
            valid=[r for r in rows if model in r['metrics']]
            if not valid:continue
            for ax,key,title in zip(axes,('logloss','brier','ece'),('Logloss ↓','Brier ↓','ECE ↓')):
                ax.plot([r['training_n'] for r in valid],[r['metrics'][model][key] for r in valid],
                    style,marker=marker,color=colors[variant],label=labels[variant]+(' · math' if model=='calibrated_engine' else ' · + ML'))
                ax.set_title(title);ax.set_xlabel('Downstream training matches');ax.grid(alpha=.2)
                ax.ticklabel_format(axis='y',style='plain',useOffset=False)
    axes[0].legend(fontsize=8,loc='best')
    n=data['curves'][0]['validation_n']
    fig.suptitle(f'Learning curves · shared EU validation (n={n}) · fixed older matrices\nFinal blind test is not used for these curves',fontsize=13)
    reliable=all(r['player_clusters']['inference_reliable'] for r in data['curves'])
    caption='Player-cluster intervals are stored in learning_curves.json.' if reliable else 'Player clusters are too concentrated for reliable intervals; points shown without confidence bands.'
    fig.supxlabel(caption,fontsize=9)
    for suffix in ('.png','.svg','.pdf'):
        fig.savefig(output.with_suffix(suffix),dpi=180,facecolor='white')
    plt.close(fig)
    return output.with_suffix('.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifact_dir',type=Path)
    parser.add_argument('--output',type=Path,default=Path('docs/assets/phase5-40000-learning-curves'))
    args=parser.parse_args();print(plot_study(args.artifact_dir,args.output))
