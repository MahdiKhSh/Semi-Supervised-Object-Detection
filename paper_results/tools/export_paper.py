#!/usr/bin/env python3
"""Read-only export of the running CoRe-SSOD v2 experiment tree. No torch/GPU use."""
import argparse, csv, datetime as dt, json, math, re, shutil, subprocess, statistics
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

METHODS=['warmup','supervised','mean_teacher','soft_teacher','consistent_teacher','core_ssod']
NAMES=dict(zip(METHODS,['Warmup','Supervised','Mean Teacher','Soft Teacher','Consistent Teacher','CoRe-SSOD']))
COLORS=dict(zip(METHODS,['#808080','#65778a','#0072b2','#e69f00','#009e73','#b23a48']))
METRICS=['AP','AP50','AP75','AP_small','AP_medium','AP_large']
GROUP=re.compile(r'^(\d+pct_s\d+)[_/](\w+)$')
WEIGHT_EXT={'.pth','.pt','.ckpt','.safetensors','.bin'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'axes.axisbelow':True,'grid.alpha':.2,'pdf.fonttype':42,'svg.fonttype':'none','savefig.bbox':'tight'})

def label(m): return NAMES.get(m,m.replace('_',' '))
def color(m): return COLORS.get(m,'#7a5195')
def number(x):
    try:
        x=float(x); return x if math.isfinite(x) else None
    except (ValueError,TypeError): return None

def truth(v): return str(v).lower()=='true'
def group_parts(g):
    a,b=g.split('_s'); return int(a[:-3]),int(b)
def write_csv(path,rows,fields=None):
    rows=list(rows); path.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    if not fields: return
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
def read_json_lines(path):
    with path.open(encoding='utf-8',errors='replace') as f:
        for line in f:
            line=line.strip(); kind='train'
            for prefix in ('EVAL','CONFORMAL'):
                if line.startswith(prefix+' '): kind=prefix.lower(); line=line[len(prefix):].strip(); break
            if not line.startswith('{'): continue
            try: d=json.loads(line)
            except json.JSONDecodeError: continue
            if isinstance(d,dict) and 'step' in d: yield kind,d

def mdtable(rows,fields):
    def esc(v): return str(v).replace('|','\\|').replace('\n',' ')
    return '| '+' | '.join(fields)+' |\n| '+' | '.join(['---']*len(fields))+' |\n'+'\n'.join('| '+' | '.join(esc(r.get(k,'')) for k in fields)+' |' for r in rows)
def latex(path,rows,fields):
    def esc(s): return str(s).replace('\\',r'\textbackslash{}').replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('#',r'\#').replace('±',r'$\pm$')
    path.write_text('\\begin{tabular}{'+ 'l'+'r'*(len(fields)-1)+'}\n\\toprule\n'+' & '.join(map(esc,fields))+r' \\'+'\n\\midrule\n'+'\n'.join(' & '.join(esc(r.get(k,'')) for k in fields)+r' \\' for r in rows)+'\n\\bottomrule\n\\end{tabular}\n',encoding='utf-8')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--code',type=Path); a=p.parse_args()
    src=a.source.resolve(); out=a.output.resolve()
    if not (src/'logs').is_dir(): raise SystemExit('Missing logs directory: '+str(src))
    if out.exists() and any(out.iterdir()): raise SystemExit('Output must be empty (use a new snapshot directory).')
    for d in ['figures','tables','logs','metadata','run_artifacts']: (out/d).mkdir(parents=True,exist_ok=True)
    warnings=[]; figures=[]; train=[]; ev=[]; risk=[]; finals=[]; inventory=[]
    def save(fig,name,caption):
        for ext in ['png','pdf','svg']: fig.savefig(out/'figures'/f'{name}.{ext}',dpi=300)
        plt.close(fig); figures.append({'name':name,'caption':caption})
    def lineplot(rows,keys,name,caption,ylabel,series='method',x='step'):
        present=False; fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained')
        buckets=defaultdict(list)
        for r in rows: buckets[r.get(series,'')].append(r)
        for m,rs in sorted(buckets.items()):
            rs=sorted(rs,key=lambda r:r[x])
            for k in keys:
                pts=[(r[x],number(r.get(k))) for r in rs]; pts=[(xx,yy) for xx,yy in pts if yy is not None]
                if not pts: continue
                present=True; ax.plot(*zip(*pts),label=(label(m) if len(keys)==1 else f'{label(m)} / {k}'),lw=1.5,marker='o' if len(pts)<15 else None,color=color(m) if len(keys)==1 and series=='method' else None)
        if not present: plt.close(fig); return
        ax.set(xlabel=x.replace('_',' ').capitalize(),ylabel=ylabel); ax.legend(fontsize=8,ncol=2); save(fig,name,caption)
    # Freeze final-results CSV first. Logs can advance while snapshot is being made.
    final_path=src/'results_paper.csv'
    if final_path.exists():
        shutil.copyfile(final_path,out/'tables'/'results_paper_original.csv')
        with (out/'tables'/'results_paper_original.csv').open() as f:
            for r in csv.DictReader(f):
                match=GROUP.fullmatch(r.get('experiment',''))
                if not match or not truth(r.get('complete')) or truth(r.get('partial_validation')) or number(r.get('images'))!=10000: continue
                g,m=match.groups(); step=number(r.get('step')); target=3000 if m=='warmup' else 12000
                if step!=target or any(number(r.get(k)) is None for k in METRICS): continue
                frac,seed=group_parts(g)
                finals.append({'group':g,'fraction_pct':frac,'seed':seed,'method':m,'step':int(step),'images':10000,'eval_key':r.get('eval_key',''),'eval_seconds':number(r.get('seconds')),**{k:100*float(r[k]) for k in METRICS}})
    finals=list({(r['group'],r['method']):r for r in finals}.values())
    final_keys={(r['group'],r['method']) for r in finals}
    groups=sorted({r['group'] for r in finals})
    # Copy only the experiment logs and reproducibility metadata, never images or credentials.
    for path in sorted((src/'logs').glob('*.log')):
        if path.is_symlink(): continue
        if path.stat().st_size>45*1024**2: warnings.append(f'Log exceeds 45 MiB and was not copied: {path.name}'); continue
        dst=out/'logs'/path.name; shutil.copyfile(path,dst)
        match=GROUP.fullmatch(path.stem)
        if not match: continue
        g,m=match.groups(); frac,seed=group_parts(g); base={'group':g,'fraction_pct':frac,'seed':seed,'method':m}
        for kind,d in read_json_lines(dst):
            if kind=='train':
                if 'loss' not in d: continue
                row={**base,**{k:v for k,v in d.items() if isinstance(v,(int,float)) and math.isfinite(v)}}
                if number(row.get('candidates')) and number(row.get('accepted')) is not None: row['acceptance_pct']=100*row['accepted']/row['candidates']
                train.append(row)
            elif kind=='eval':
                row={**base,'step':d['step'],'images':d.get('images'),'complete':d.get('complete'),'partial_validation':d.get('partial_validation'),'eval_seconds':d.get('seconds'),'eval_key':d.get('eval_key')}
                row.update({k:100*float(d[k]) for k in METRICS if number(d.get(k)) is not None}); ev.append(row)
            else:
                for regime,values in d.get('regimes',{}).items():
                    if not isinstance(values,dict): continue
                    risk.append({**base,'step':d['step'],'regime':regime,**{k:v for k,v in d.items() if isinstance(v,(str,int,float,bool))},**{k:v for k,v in values.items() if isinstance(v,(str,int,float,bool))},'pava_precision':json.dumps(values.get('pava_precision',[]))})
    def dedup(rows,fields): return list({tuple(r.get(k) for k in fields):r for r in rows}.values())
    train=dedup(train,['group','method','step']); ev=dedup(ev,['group','method','step','eval_key']); risk=dedup(risk,['group','method','step','regime'])
    for name,rows in [('final_metrics_percent',finals),('training_steps',train),('evaluations_percent',ev),('conformal',risk)]: write_csv(out/'tables'/f'{name}.csv',rows)
    for name in ['experiment_plan.json']:
        path=src/name
        if path.is_file() and not path.is_symlink() and path.stat().st_size<45*1024**2: shutil.copyfile(path,out/'metadata'/name)
    for name in ['run_v2_paper.py']:
        path=Path('/data/projects')/name
        if src==Path('/data/outputs/CORE_SSOD_V2_FULL_PAPER') and path.is_file() and not path.is_symlink() and path.stat().st_size<1024**2: shutil.copyfile(path,out/'metadata'/name)
    if a.code:
        try: (out/'metadata'/'training_commit.txt').write_text(subprocess.check_output(['git','-C',str(a.code),'rev-parse','HEAD'],text=True))
        except Exception as e: warnings.append(f'Could not read code commit: {e}')
    split_meta=[]
    for g in groups:
        base=src/'splits'/g
        if not base.is_dir(): continue
        for path in sorted(base.rglob('*')):
            if not path.is_file() or path.is_symlink(): continue
            if any(k in path.name.lower() for k in ('manifest','fingerprint','summary','metadata','audit','split_info')) and path.suffix.lower() in {'.json','.txt','.csv'} and path.stat().st_size<1024**2:
                dest=out/'metadata'/'splits'/g/path.relative_to(base); dest.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(path,dest)
                split_meta.append(str(dest.relative_to(out)))
    # Existing lightweight run outputs, including class metrics / curves if the trainer saved them.
    total=0
    for r in finals:
        base=src/'runs'/r['group']/r['method']
        if not base.is_dir(): continue
        for path in sorted(base.rglob('*')):
            if not path.is_file() or path.is_symlink(): continue
            rel=path.relative_to(src/'runs'); size=path.stat().st_size
            if path.suffix.lower() in WEIGHT_EXT: inventory.append({'run':f"{r['group']}/{r['method']}",'path':rel.as_posix(),'bytes':size,'type':'checkpoint'}); continue
            copied=False
            if path.suffix.lower() in {'.json','.jsonl','.csv','.tsv','.txt','.log','.png','.jpg','.jpeg','.svg','.pdf','.npz','.npy'} and size<=15*1024**2 and total+size<=250*1024**2:
                dest=out/'run_artifacts'/rel; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(path,dest); total+=size; copied=True
            inventory.append({'run':f"{r['group']}/{r['method']}",'path':rel.as_posix(),'bytes':size,'type':'copied' if copied else 'not_copied'})
    write_csv(out/'metadata'/'run_file_inventory.csv',inventory)
    # Per-group endpoint metrics, learning curves and diagnostics.
    allgroups=sorted(set(groups)|{r['group'] for r in train+ev+risk})
    full_ev=[r for r in ev if truth(r.get('complete')) and not truth(r.get('partial_validation')) and number(r.get('images'))==10000]
    for g in allgroups:
        fs=sorted([r for r in finals if r['group']==g and r['method']!='warmup'],key=lambda r:METHODS.index(r['method']) if r['method'] in METHODS else 99)
        tr=[r for r in train if r['group']==g]; er=[r for r in full_ev if r['group']==g and r['method']!='warmup']; rr=[r for r in risk if r['group']==g]
        if fs:
            fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained'); ax.barh([label(r['method']) for r in fs],[r['AP'] for r in fs],color=[color(r['method']) for r in fs]); ax.invert_yaxis(); ax.bar_label(ax.containers[0],fmt='%.3f',padding=3); ax.set(xlabel='Final COCO AP (%)',xlim=(0,max(r['AP'] for r in fs)*1.18)); save(fig,f'{g}_final_ap',f'{g}: completed endpoint AP; missing runs omitted.')
            fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained'); x=np.arange(len(METRICS)); w=.8/len(fs)
            for i,r in enumerate(fs): ax.bar(x+(i-(len(fs)-1)/2)*w,[r[k] for k in METRICS],w,label=label(r['method']),color=color(r['method']))
            ax.set(xticks=x,xticklabels=['AP','AP50','AP75','AP-S','AP-M','AP-L'],ylabel='Metric (%)'); ax.legend(ncol=2,fontsize=8); save(fig,f'{g}_all_metrics',f'{g}: six final COCO metrics.')
        for key in METRICS:
            lineplot(er,[key],f'{g}_eval_{key}',f'{g}: {key} on full validation; recorded evaluation points only.',key+' (%)')
        for key,desc in [('loss','Training loss'),('sup','Supervised loss'),('unsup','Unsupervised loss'),('stability','Stability loss'),('lr','Learning rate'),('acceptance_pct','Accepted candidates (%)'),('candidates','Pseudo-label candidates'),('accepted','Accepted pseudo-labels'),('zone1_count','Zone 1 count'),('zone2_count','Zone 2 count'),('degradation_mean','Mean degradation'),('suppressed_bg','Suppressed background'),('quality_sum','Quality sum')]:
            data=[r for r in tr if r['method']!='warmup'] if key!='loss' else tr
            lineplot(data,[key],f'{g}_{key}',f'{g}: {desc}; raw logged values (no interpolation).',desc)
        for m in sorted({r['method'] for r in rr}):
            d=[r for r in rr if r['method']==m]
            for regime in sorted({r['regime'] for r in d}):
                z=[r for r in d if r['regime']==regime]
                for keys,tag,y in [(['tau_high','tau_low'],'thresholds','Threshold'),(['empirical_weighted_risk','conformal_upper_bound','alpha_strict'],'risk','Risk / target'),(['pooled_empirical_fdr','pooled_empirical_recall'],'fdr_recall','Fraction'),(['n_eff'],'effective_n','Effective sample size')]:
                    lineplot(z,keys,f'{g}_{m}_{regime}_{tag}',f'{g}, {m}, {regime}: {tag}. Risk-target violations are retained.',y,series='regime')
    # Aggregate ONLY complete paired seeds for the five primary methods.
    primary=[m for m in METHODS if m!='warmup']; aggregates=[]; paired=[]; display=[]
    for frac in sorted({r['fraction_pct'] for r in finals}):
        rows=[r for r in finals if r['fraction_pct']==frac]; seeds=sorted({r['seed'] for r in rows if all(any(q['seed']==r['seed'] and q['method']==m for q in rows) for m in primary)})
        if not seeds: continue
        idx={(r['seed'],r['method']):r for r in rows}; summary=[]
        for m in primary:
            arow={'fraction_pct':frac,'method':m,'n':len(seeds),'seeds':';'.join(map(str,seeds))}; drow={'Labeled %':frac,'Method':label(m),'n':len(seeds)}
            for k in METRICS:
                vals=[idx[s,m][k] for s in seeds]; mean=statistics.mean(vals); sd=statistics.stdev(vals) if len(vals)>1 else None
                arow[k+'_mean']=mean; arow[k+'_sd']=sd; drow[k]=f'{mean:.3f} ± {sd:.3f}' if sd is not None else f'{mean:.3f} (SD n/a)'
            aggregates.append(arow); summary.append(arow); display.append(drow)
        fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained'); xs=np.arange(len(primary)); ax.bar(xs,[r['AP_mean'] for r in summary],yerr=[r['AP_sd'] or 0 for r in summary],capsize=4,color=[color(m) for m in primary],alpha=.86)
        for i,m in enumerate(primary): ax.scatter([i]*len(seeds),[idx[s,m]['AP'] for s in seeds],c='black',s=16,zorder=5)
        ax.set(xticks=xs,xticklabels=[label(m) for m in primary],ylabel='Final COCO AP (%)'); ax.tick_params(axis='x',rotation=20); save(fig,f'{frac:02d}pct_paired_mean_sd',f'{frac}% labeled: mean ± sample SD of {len(seeds)} complete paired seeds (black dots); SD unavailable if n=1.')
        fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained'); x=np.arange(len(METRICS)); w=.8/len(primary)
        for i,(m,r) in enumerate(zip(primary,summary)):
            ax.bar(x+(i-(len(primary)-1)/2)*w,[r[k+'_mean'] for k in METRICS],w,yerr=[r[k+'_sd'] or 0 for k in METRICS],capsize=2,label=label(m),color=color(m))
        ax.set(xticks=x,xticklabels=['AP','AP50','AP75','AP-S','AP-M','AP-L'],ylabel='Metric (%)'); ax.legend(ncol=2,fontsize=8); save(fig,f'{frac:02d}pct_paired_all_metrics',f'{frac}% labeled: paired mean and sample SD across all six metrics; n={len(seeds)}.')
        fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained')
        for m in primary[:-1]:
            vals=[idx[s,'core_ssod']['AP']-idx[s,m]['AP'] for s in seeds]
            for s,v in zip(seeds,vals): paired.append({'fraction_pct':frac,'seed':s,'baseline':m,'delta_AP_pp':v})
            ax.plot([str(s) for s in seeds],vals,'o-',label=label(m),color=color(m))
        ax.axhline(0,color='black',lw=1); ax.set(xlabel='Seed',ylabel='CoRe-SSOD − baseline (AP points)'); ax.legend(fontsize=8); save(fig,f'{frac:02d}pct_paired_gains',f'{frac}% labeled: paired final AP differences; no significance claim.')
    write_csv(out/'tables'/'paired_aggregate_mean_sd.csv',aggregates); write_csv(out/'tables'/'paired_gains.csv',paired)
    if display:
        fields=['Labeled %','Method','n']+METRICS; (out/'tables'/'paper_mean_sd.md').write_text(mdtable(display,fields)+'\n'); latex(out/'tables'/'paper_mean_sd.tex',display,fields)
    endpoint=[{'Group':r['group'],'Method':label(r['method']),**{k:f'{r[k]:.3f}' for k in METRICS}} for r in sorted(finals,key=lambda r:(r['group'],-r['AP']))]
    if endpoint:
        fields=['Group','Method']+METRICS; (out/'tables'/'paper_final.md').write_text(mdtable(endpoint,fields)+'\n'); latex(out/'tables'/'paper_final.tex',endpoint,fields)
    # Completion grid and observed runtime (reported trainer seconds, not evaluation seconds).
    planned=[f'{f:02d}pct_s{s}' for f in [10,5] for s in [42,123,2026]]; latest={(r['group'],r['method']):r for r in sorted(train,key=lambda r:r['step'])}; progress=[]
    for g in planned:
        for m in METHODS:
            t=3000 if m=='warmup' else 12000; done=(g,m) in final_keys; row=latest.get((g,m),{}); step=t if done else min(t,int(row.get('step',0))); progress.append({'group':g,'method':m,'step':step,'target':t,'complete':done,'trainer_seconds':row.get('seconds'),'seconds_per_step_observed':row.get('seconds',0)/step if step and row.get('seconds') else None})
    write_csv(out/'tables'/'progress.csv',progress)
    fig,ax=plt.subplots(figsize=(9,4.4),layout='constrained'); mat=np.array([r['step']/r['target']*100 for r in progress]).reshape(len(planned),len(METHODS)); im=ax.imshow(mat,vmin=0,vmax=100,cmap='Blues',aspect='auto'); ax.set(xticks=np.arange(len(METHODS)),xticklabels=[label(m) for m in METHODS],yticks=np.arange(len(planned)),yticklabels=planned); ax.tick_params(axis='x',rotation=25)
    for i in range(len(planned)):
        for j in range(len(METHODS)): ax.text(j,i,f'{mat[i,j]:.0f}%',ha='center',va='center',color='white' if mat[i,j]>60 else 'black')
    fig.colorbar(im,ax=ax,label='Optimizer steps (%)'); save(fig,'experiment_progress','Progress from final CSV and last logged step; not a wall-clock estimate.')
    runtime=[r for r in progress if r['complete'] and number(r.get('trainer_seconds')) is not None]
    if runtime:
        fig,ax=plt.subplots(figsize=(8,max(4,len(runtime)*.28)),layout='constrained'); ax.barh([r['group']+' / '+label(r['method']) for r in runtime],[r['trainer_seconds']/3600 for r in runtime],color=[color(r['method']) for r in runtime]); ax.invert_yaxis(); ax.set(xlabel='Reported trainer elapsed time (h)'); save(fig,'observed_runtime','Trainer-reported elapsed time; not GPU kernel timing or isolated benchmark.')
    # Select actual final checkpoint per fraction and method; no inference about best.pth semantics.
    selected=[]
    for frac,m in sorted({(r['fraction_pct'],r['method']) for r in finals if r['method']!='warmup'}):
        candidates=sorted([r for r in finals if r['fraction_pct']==frac and r['method']==m],key=lambda r:(-r['AP'],r['seed']))
        r=candidates[0]; rel=f"{r['group']}/{m}/last.pth"; ok=(src/'runs'/rel).is_file() and (src/'runs'/r['group']/m/'paper_complete.json').is_file()
        selected.append({'fraction_pct':frac,'method':m,'seed':r['seed'],'final_AP_pct':r['AP'],'path':rel,'available':ok,'selection':'highest measured final AP among completed seeds; last.pth, not best intermediate checkpoint'})
    (out/'metadata'/'selected_checkpoints.json').write_text(json.dumps(selected,indent=2)+'\n')
    write_csv(out/'tables'/'selected_checkpoints.csv',selected)
    (out/'metadata'/'figures.json').write_text(json.dumps(figures,indent=2)+'\n'); (out/'metadata'/'warnings.json').write_text(json.dumps(warnings,indent=2)+'\n')
    now=dt.datetime.now(dt.timezone.utc).isoformat(); commit=(out/'metadata'/'training_commit.txt').read_text().strip() if (out/'metadata'/'training_commit.txt').exists() else 'not verified'
    report=f'''# CoRe-SSOD v2 | Research artifact snapshot

> Work in progress — automatically generated {now}. Not a final paper or a claim of state of the art.

## Research objective

Semi-supervised object detection on BDD100K under scarce labels. The proposed method is compared with supervised learning, Mean Teacher, Soft Teacher and Consistent Teacher as implemented in this codebase; these are not claimed to be reproduced official external benchmark scores. CoRe-SSOD uses a conformal-inspired pseudo-label risk controller, visibility/degradation-aware processing, three-zone supervision and NWD-related components. Consult the pinned source for exact equations and implementation.

## Experimental protocol

| Item | Configured primary protocol |
|---|---|
| Training source commit | `{commit}` |
| Dataset | BDD100K legacy 2018 converted labels; 70,000 train / 10,000 validation expected |
| Labeled fractions | 5%, 10% |
| Seeds | 42, 123, 2026 |
| Detector | Faster R-CNN v2 / ResNet-50 FPN |
| Batch | 16 × 2 gradient accumulation (effective 32) |
| Input max side | 800 |
| Precision | BF16 |
| Warmup / main optimizer steps | 3,000 / 12,000 |
| Learning rate | 0.01; warmup-constant / warmup-cosine |
| Main EMA / pseudo threshold | 0.9985 / 0.7 |
| Main evaluation | steps 6,000 and 12,000; all 10,000 validation images |
| CoRe calibration interval | 500 optimizer steps |
| Primary schedule | 36 trainings (including 6 warmups) |
| Planned additional experiments | 12 (CaRe and ablations), not automatically scheduled by this exporter |

Protocol above is the intended v2 configuration; inspect `metadata/experiment_plan.json` and raw logs for actual invocation differences. No dataset images are exported. Access the dataset under its original terms.

## Status

- Completed final results in CSV: **{len(finals)}** (primary: {sum((r['group'] in planned and r['method'] in METHODS) for r in finals)}/36).
- Recorded primary optimizer steps: {sum(r['step'] for r in progress):,} / {sum(r['target'] for r in progress):,}.
- Raw logs can be newer than the frozen final CSV. Active runs never count as completed endpoint results.
- All AP values in derived tables are multiplied by 100; differences are percentage points. Original CSV keeps the original units.

## Final endpoint results

{mdtable(endpoint,['Group','Method']+METRICS) if endpoint else 'No validated final rows yet.'}

## Paired-seed comparison (mean ± sample SD)

{mdtable(display,['Labeled %','Method','n']+METRICS) if display else 'No complete paired seed groups yet.'}

Aggregation uses only seeds for which all five primary comparison methods have valid final records. SD is sample SD (n−1); unavailable for n=1. No hypothesis-test significance is claimed with this small sample. See `tables/paired_gains.csv` for paired differences. Missing results are not imputed. Mid-training evaluations are not used to select the reported final metric.

## Figures

![Experiment progress](figures/experiment_progress.png)

{chr(10).join('- ['+x['name']+'](figures/'+x['name']+'.pdf): '+x['caption'] for x in figures)}

Each figure is provided as 300 DPI PNG, vector PDF and SVG. Source values are in CSV. Curves are actual logged observations, not invented values. No precision–recall curve, confusion matrix, per-class AP, qualitative detections or environment-specific detection AP is inferred from aggregate COCO metrics. If such artifacts exist in the original run directories, the lightweight artifact inventory records and copies eligible files.

## Reproduce and inspect

- `tables/`: original results, derived metrics, full evaluation history, training diagnostics, paired mean/SD, LaTeX and Markdown tables.
- `logs/`: snapshot of experiment logs; `metadata/`: plan, source commit, warnings, figure index, checkpoint selections, file inventory.
- `run_artifacts/`: existing lightweight outputs from completed runs (size-limited; see inventory).
- `tools/`: export, publish and selective checkpoint download scripts.
- `metadata/selected_checkpoints.json`: best observed **final** AP seed per method and labeled fraction. These are final checkpoints, not automatically best intermediate checkpoints. Selection is for distribution, not paper statistics.
- `metadata/weights_manifest.json`: upload status, release asset names, checksums and selection flags, when publisher has run. See GitHub Releases tag `core-ssod-v2-paper-weights`. Do not load checkpoints from untrusted parties.

## Limitations and reporting checklist

The present snapshot is incomplete. Do not claim statistical superiority, state-of-the-art performance, or formal conformal risk guarantees. Report failures of `bound_satisfied` for the degraded regime, the exact calibration split and whether any warmup or baseline has seen calibration labels; audit fairness of label budgets, dataset leakage and splits, identical evaluation settings, and model selection before submission. Additional ablations, 5% results, per-class/environment AP and qualitative examples require evidence. Earlier 500-image pilot experiments used different training/evaluation protocols and are not directly comparable. Training speed depends on concurrent workloads; trainer seconds and COCO evaluation seconds are distinct.

## Citation and license

Manuscript title, authors, DOI, venue and license to be supplied by the authors. No publication or acceptance is implied. Redistribution of weights and derived artifacts must comply with institutional and dataset policies. Preserve the original code license and baseline attributions.
'''
    (out/'README.md').write_text(report,encoding='utf-8'); print(f'Exported {len(finals)} finals, {len(train)} training rows, {len(ev)} evaluations, {len(risk)} calibration rows, {len(figures)} figures × 3 formats to {out}')
if __name__=='__main__': main()
