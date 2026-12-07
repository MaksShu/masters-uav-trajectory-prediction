"""Reproducible, partial-safe text tables and scientific figures from saved runs.

This module never trains, selects on test, or computes accuracy for unchecked
random weights. All values are read from recorded evaluations and training logs.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np

VOLATILE = {'seed','evaluated_at_unix','training_executed','failures','run_id','checkpoint_path','output_dir','fit_id','shared_fit_reference'}


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _write_table(path, rows):
    keys = sorted(set().union(*(row.keys() for row in rows))) if rows else ['status']
    for suffix, delimiter in (('.csv',','),('.tsv','\t'),('.txt','\t')):
        with path.with_suffix(suffix).open('w',newline='',encoding='utf-8') as handle:
            writer=csv.DictWriter(handle,fieldnames=keys,delimiter=delimiter)
            writer.writeheader()
            writer.writerows({k:json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()} for row in rows)


def _number(value):
    return isinstance(value,(int,float)) and math.isfinite(value)


def _identity(meta):
    # Include every substantive setting, even nested augmentation and loss options.
    return json.dumps({k:v for k,v in meta.items() if k not in VOLATILE},sort_keys=True,ensure_ascii=False)


def _flatten(value, prefix=''):
    if isinstance(value,dict):
        for key,item in value.items():
            yield from _flatten(item, prefix+'.'+str(key) if prefix else str(key))
    elif isinstance(value,list):
        for key,item in enumerate(value):
            yield from _flatten(item,f'{prefix}[{key}]')
    else:
        yield prefix,value


def _export_predictions(path, target):
    if target.exists() and target.stat().st_mtime >= path.stat().st_mtime:
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    with np.load(path,allow_pickle=False) as data, gzip.open(target,'wt',newline='',encoding='utf-8') as handle:
        actual,predicted=data['actual'],data['predicted']
        ids=data['window_ids'].astype(str); groups=data['groups'].astype(str)
        writer=csv.writer(handle)
        writer.writerow(['window_id','source_group_id','step','actual_x_normalized','actual_y_normalized','predicted_x_normalized','predicted_y_normalized','status'])
        for i in range(len(actual)):
            for k in range(actual.shape[1]):
                pred=predicted[i,k]
                writer.writerow([ids[i],groups[i],k+1,*actual[i,k],*(float(v) if np.isfinite(v) else '' for v in pred),'ok' if np.isfinite(pred).all() else 'failed'])


def generate_publication(results_root, output_dir, export_predictions=True):
    root,output=Path(results_root).resolve(),Path(output_dir).resolve()
    if root == output:
        raise ValueError('Publication output must differ from results_root')
    output.mkdir(parents=True,exist_ok=True)
    warnings=[]; evaluations=[]; long_metrics=[]; statuses=[]; histories=[]; curves=[]; predictions=[]
    for path in sorted(root.rglob('status.json')):
        if output in path.parents: continue
        try:
            status=_read(path); config=_read(path.parent/'config.json') if (path.parent/'config.json').exists() else {}
            statuses.append(dict(run=str(path.parent.relative_to(root)),**config,**status))
        except (OSError,ValueError) as error:
            warnings.append(f'{path}: {error}')
    for path in sorted(root.rglob('history.csv')):
        if output in path.parents: continue
        try:
            with path.open(newline='',encoding='utf-8') as handle:
                histories.extend(dict(run=str(path.parent.relative_to(root)),**row) for row in csv.DictReader(handle))
        except (OSError,ValueError) as error: warnings.append(f'{path}: {error}')
    for path in sorted(root.rglob('metrics.json')):
        if output in path.parents: continue
        try:
            data=_read(path); meta=dict(data.get('metadata',{})); run=str(path.parent.relative_to(root))
            # Exclude explicit forward-only checks and random-weight diagnostics.
            if meta.get('random_weights') or meta.get('forward_only') or meta.get('status')=='forward_only_passed':
                warnings.append(f'Пропущено діагностику випадкових ваг: {run}'); continue
            diagonal=data.get('diagonal',{})
            row=dict(meta,run=run,config_key=_identity(meta),n_total=data.get('n_total'),n_valid=data.get('n_valid'),coverage=data.get('coverage'))
            for key in ('ADE','FDE','RMSE','macro_ADE','macro_FDE','macro_RMSE','p90_euclidean'):
                row['diagonal_'+key]=diagonal.get(key)
            ci=diagonal.get('bootstrap_macro_ADE_95') or [None,None]
            row['diagonal_macro_ADE_ci_low'],row['diagonal_macro_ADE_ci_high']=ci
            latency={}
            for name in ('latency.json','timings.json'):
                if (path.parent/name).exists(): latency.update(_read(path.parent/name))
            for key in ('parameters','latency_ms_p50','latency_ms_p95','latency_ms_mean'):
                row[key]=latency.get(key)
            evaluations.append(row)
            long_metrics.extend({'run':run,'field':field,'value':value} for field,value in _flatten(data))
            hz=meta.get('model_hz',30)
            curves.extend({'run':run,'step':k+1,'time_s':(k+1)/hz,'E_k_diagonal':value} for k,value in enumerate(diagonal.get('E_k',[])))
            archive=path.parent/'predictions.npz'
            if export_predictions and archive.exists():
                target=output/'predictions'/run/'predictions.csv.gz'
                _export_predictions(archive,target)
                predictions.append({'run':run,'file':str(target.relative_to(output)),'coordinate_units':'normalized_xy','rows':int(data.get('n_total',0))*int(meta.get('H',len(data.get('E_k',[]))))})
        except (OSError,ValueError,KeyError,TypeError) as error: warnings.append(f'{path}: {error}')
    buckets=defaultdict(list)
    for row in evaluations: buckets[row['config_key']].append(row)
    aggregates=[]
    for key,items in buckets.items():
        row=json.loads(key); row['config_key']=key
        row['n_runs']=len(items); row['n_seeds']=len({item.get('seed') for item in items})
        for metric in ('diagonal_macro_ADE','diagonal_macro_FDE','diagonal_RMSE','diagonal_p90_euclidean','coverage','parameters','latency_ms_p50','latency_ms_p95'):
            values=[item[metric] for item in items if _number(item.get(metric))]
            row[metric+'_mean']=float(np.mean(values)) if values else None
            row[metric+'_std']=float(np.std(values,ddof=1)) if len(values)>1 else None
        aggregates.append(row)
    # Pair runs with the same seed and settings except for the ablated component.
    ablations=[]
    for row in evaluations:
        if row.get('experiment')!='ablation' or row.get('variant')=='full': continue
        references=[r for r in evaluations if r.get('experiment')=='ablation' and r.get('variant')=='full' and all(r.get(k)==row.get(k) for k in ('seed','L','H','split','dataset_sha256','input_source','corruption','model'))]
        if len(references)==1 and _number(row.get('diagonal_macro_ADE')) and _number(references[0].get('diagonal_macro_ADE')):
            ablations.append(dict(run=row['run'],reference=references[0]['run'],variant=row.get('variant'),seed=row.get('seed'),L=row.get('L'),H=row.get('H'),split=row.get('split'),dataset_sha256=row.get('dataset_sha256'),input_source=row.get('input_source'),corruption=row.get('corruption'),model=row.get('model'),delta_macro_ADE=row['diagonal_macro_ADE']-references[0]['diagonal_macro_ADE']))
    # Search ranking is validation-only, independently for model/L/H/source protocol.
    search=[]
    for row in aggregates:
        if row.get('experiment')=='search' and row.get('split')=='validation' and _number(row.get('diagonal_macro_ADE_mean')):
            search.append(dict(row))
    search.sort(key=lambda r:r['diagonal_macro_ADE_mean'])
    ranks=defaultdict(int)
    for row in search:
        key=tuple(str(row.get(k)) for k in ('model','L','H','dataset_sha256','input_source','corruption'))
        ranks[key]+=1; row['validation_rank_in_protocol']=ranks[key]
    tables={'evaluations':evaluations,'seed_aggregates':aggregates,'statuses':statuses,'history':histories,'metrics_long':long_metrics,'horizon':curves,'prediction_files':predictions,'ablations':ablations,'hyperparameter_search_validation':search,'architectures':[r for r in aggregates if r.get('experiment')=='architecture']}
    for name,rows in tables.items():
        _write_table(output/name,rows)
        if name in {'evaluations','seed_aggregates','ablations','architectures','hyperparameter_search_validation','statuses'}:
            preferred=['experiment','variant','model','seed','L','H','split','n_seeds','diagonal_macro_ADE','diagonal_macro_ADE_mean','diagonal_macro_FDE_mean','coverage_mean','delta_macro_ADE','status','validation_rank_in_protocol']
            columns=[key for key in preferred if any(key in row for row in rows)]
            text=['| '+' | '.join(columns)+' |','| '+' | '.join('---' for _ in columns)+' |'] if columns else ['Поки немає збережених результатів.']
            for row in rows:
                text.append('| '+' | '.join(str(row.get(key,'')) if row.get(key) is not None else '—' for key in columns)+' |')
            (output/(name+'.md')).write_text('\n'.join(text)+'\n',encoding='utf-8')
    figures=_plots(output,aggregates,ablations,histories,search,warnings,evaluations)
    counts={state:sum(s.get('status')==state for s in statuses) for state in ('completed','failed','running','pending')}
    # Count planned configurations separately from completed runs.
    planned=set(); observed=set()
    for s in statuses:
        observed.add(str(s['run']).split('/')[-1])
    from .suites import run_id
    for path in root.rglob('*.json'):
        if output in path.parents or path.name in {'metrics.json','status.json'}: continue
        try:
            data=_read(path)
            if isinstance(data,list):
                for c in data:
                    if isinstance(c,dict) and all(k in c for k in ('experiment','variant','L','H','seed')): planned.add(run_id(c))
        except (OSError,ValueError,TypeError): pass
    counts['planned_not_started']=len(planned-observed)
    report={'evaluations':len(evaluations),'training_status_counts':counts,'prediction_exports':len(predictions),'prediction_export_enabled':bool(export_predictions),'figures':figures,'warnings':warnings,'primary_metric':'macro ADE, fraction_frame_diagonal','search_selection_split':'validation'}
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# Результати експериментів','',f'Збережених оцінювань: {len(evaluations)}. Навчальних запусків завершено: {counts["completed"]}; помилок: {counts["failed"]}; активних: {counts["running"]}; запланованих без запуску: {counts["planned_not_started"]}.','', 'Основна метрика — ADE, усереднена спочатку за вікнами кожного джерела, потім за джерелами; одиниці — частка діагоналі кадру. Менше — краще. Покриття подано окремо; відмови не прирівнюються до нульової похибки.','', 'Результати різних L, H, джерел входу, пошкоджень, частин датасету та інших налаштувань не об’єднуються. Середні та стандартні відхилення між seed не є довірчими інтервалами. Інтервали окремих оцінювань отримані кластерним bootstrap за незалежними джерелами; за малої кількості джерел вони мають попередній характер.','', 'Підбір гіперпараметрів ранжується лише за validation. Test-оцінки не використовуються для вибору. Незавершені серії не підтверджують перевагу методу.','', '| Файл | Зміст |','| --- | --- |','| seed_aggregates.csv | Середні та розкид між seed за повністю однакових конфігурацій |','| evaluations.csv | Кожен запуск, метрики, покриття та bootstrap-інтервали |','| ablations.csv | Парні за seed зміни ADE відносно full |','| hyperparameter_search_validation.csv | Ранжування пошуку лише на validation |','| history.csv | Усі збережені епохи навчання |','| metrics_long.csv | Усі поля вихідних метрик у текстовому вигляді |','| prediction_files.csv | Розташування покрокових прогнозів CSV.gz |','', 'Таблиці також збережено у TSV і TXT. Якщо експорт прогнозів увімкнений, CSV.gz містять текстові координати та статус кожного кроку; NPZ не потрібен для читання цих результатів.','']
    if figures: lines+=['## Графіки','']+[f'- [{Path(f).name}]({f})' for f in figures]+['']
    if warnings: lines+=['## Попередження','']+[f'- {w}' for w in warnings]
    (output/'summary.uk.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return report


def _plots(output, aggregates, ablations, histories, search, warnings, evaluations):
    try:
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
    except ImportError:
        warnings.append('Matplotlib недоступний; текстові результати збережено без графіків.')
        return []
    folder=output/'figures'; folder.mkdir(exist_ok=True); saved=[]
    def save(fig,name):
        fig.tight_layout(); target=folder/(name+'.png'); fig.savefig(target,dpi=150); plt.close(fig)
        saved.append(str(target.relative_to(output)))
    def digest(key): return hashlib.sha256(key.encode()).hexdigest()[:12]
    # Heatmaps aggregate seeds, retaining every other substantive setting.
    heat=defaultdict(list)
    for row in aggregates:
        if row.get('experiment') not in {'lh','classical'}: continue
        config=json.loads(row['config_key'])
        key=json.dumps({k:v for k,v in config.items() if k not in {'L','H','variant'}},sort_keys=True)
        heat[key].append(row)
    for key,rows in heat.items():
        ls=sorted({r['L'] for r in rows}); hs=sorted({r['H'] for r in rows})
        grid=np.full((len(ls),len(hs)),np.nan)
        for r in rows:
            if _number(r.get('diagonal_macro_ADE_mean')): grid[ls.index(r['L']),hs.index(r['H'])]=r['diagonal_macro_ADE_mean']
        if not np.isfinite(grid).any(): continue
        fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(np.ma.masked_invalid(grid),aspect='auto')
        for i in range(len(ls)):
            for j in range(len(hs)):
                if np.isfinite(grid[i,j]): ax.text(j,i,f'{grid[i,j]:.4g}',ha='center',va='center',fontsize=8)
        cfg=json.loads(key); ax.set(xticks=range(len(hs)),xticklabels=hs,yticks=range(len(ls)),yticklabels=ls,xlabel='H (steps)',ylabel='L (observations)',title=f"{cfg.get('model')} / {cfg.get('split')} / {cfg.get('experiment')}\nMean over available seeds; missing cells blank")
        fig.colorbar(im,ax=ax,label='Macro ADE / frame diagonal'); save(fig,'lh_'+digest(key))
    comparisons=defaultdict(list)
    for r in aggregates:
        if r.get('experiment') in {'baseline','classical'}:
            key=json.dumps({k:r.get(k) for k in ('L','H','split','dataset_sha256','input_source','corruption','model_hz')},sort_keys=True)
            comparisons[key].append(r)
    for key,rows in comparisons.items():
        rows=[r for r in rows if _number(r.get('diagonal_macro_ADE_mean'))]
        if not rows: continue
        fig,ax=plt.subplots(figsize=(max(7,len(rows)*1.1),5))
        ax.bar(range(len(rows)),[r['diagonal_macro_ADE_mean'] for r in rows])
        # These error bars show standard deviation across seeds.
        for i,r in enumerate(rows):
            sd=r.get('diagonal_macro_ADE_std')
            if _number(sd): ax.errorbar(i,r['diagonal_macro_ADE_mean'],yerr=sd,color='black',capsize=3)
        ax.set_xticks(range(len(rows))); ax.set_xticklabels([f"{r.get('model')}/{r.get('variant')}\n{digest(r['config_key'])[:6]}; n={r['n_seeds']} seeds" for r in rows],rotation=30,ha='right')
        ctx=json.loads(key); ax.set_ylabel('Macro ADE / frame diagonal (bars: seed mean; whiskers: SD)')
        ax.set_title(f"L={ctx['L']}, H={ctx['H']}, {ctx['split']}; {ctx.get('input_source')}")
        save(fig,'models_'+digest(key))
    ci_groups=defaultdict(list)
    for r in evaluations:
        if r.get('experiment') not in {'baseline','classical'}: continue
        context=tuple(str(r.get(k)) for k in ('L','H','split','dataset_sha256','input_source','corruption','model_hz'))
        if _number(r.get('diagonal_macro_ADE')): ci_groups[context].append(r)
    for context,rows in ci_groups.items():
        fig,ax=plt.subplots(figsize=(max(7,len(rows)*.8),5))
        for i,r in enumerate(rows):
            value=r['diagonal_macro_ADE']; ax.scatter(i,value,color='tab:blue')
            low,high=r.get('diagonal_macro_ADE_ci_low'),r.get('diagonal_macro_ADE_ci_high')
            if _number(low) and _number(high): ax.vlines(i,low,high,color='black')
        ax.set_xticks(range(len(rows)));ax.set_xticklabels([f"{r.get('model')} / {r.get('variant')}\ns={r.get('seed')}; {digest(r['config_key'])[:6]}" for r in rows],rotation=35,ha='right')
        ax.set_ylabel('Macro ADE / frame diagonal; source-cluster bootstrap 95% CI')
        ax.set_title(f'Individual runs: L={context[0]}, H={context[1]}, {context[2]}')
        save(fig,'source_ci_'+digest(str(context)))
    abl_groups=defaultdict(list)
    for row in ablations: abl_groups[tuple(str(row.get(k)) for k in ('L','H','split','dataset_sha256','input_source','corruption','model'))].append(row)
    for context,rows in abl_groups.items():
        variants=sorted({r['variant'] for r in rows}); values=[[r['delta_macro_ADE'] for r in rows if r['variant']==v] for v in variants]
        fig,ax=plt.subplots(figsize=(max(7,len(variants)),5)); ax.bar(range(len(variants)),[np.mean(v) for v in values])
        for i,v in enumerate(values):
            if len(v)>1: ax.errorbar(i,np.mean(v),yerr=np.std(v,ddof=1),color='black',capsize=3)
        ax.axhline(0,color='black',linewidth=.7); ax.set_xticks(range(len(variants)));ax.set_xticklabels(variants,rotation=35,ha='right')
        ax.set_ylabel('Paired seed Δ macro ADE vs full (mean ± SD)'); ax.set_title(f'Ablations: L={context[0]}, H={context[1]}, {context[2]}')
        save(fig,'ablations_'+digest(str(context)))
    architecture_groups=defaultdict(list)
    for row in aggregates:
        if row.get('experiment')=='architecture':
            context=tuple(str(row.get(k)) for k in ('model','L','H','split','dataset_sha256','input_source','corruption'))
            architecture_groups[context].append(row)
    for context,rows in architecture_groups.items():
        for axis,label in [('parameters_mean','Parameters'),('latency_ms_p50_mean','Latency p50 (ms)')]:
            eligible=[r for r in rows if _number(r.get(axis)) and _number(r.get('diagonal_macro_ADE_mean'))]
            if not eligible: continue
            fig,ax=plt.subplots(figsize=(7,5))
            for r in eligible:
                ax.scatter(r[axis],r['diagonal_macro_ADE_mean']);ax.annotate(str(r.get('variant')), (r[axis],r['diagonal_macro_ADE_mean']),fontsize=7)
            ax.set(xlabel=label,ylabel='Macro ADE / frame diagonal',title=f'Architecture: {context[0]}, L={context[1]}, H={context[2]}, {context[3]}')
            save(fig,'architecture_'+axis+'_'+digest(str(context)))
    hist_groups=defaultdict(list)
    for row in histories: hist_groups[row['run']].append(row)
    for run,rows in hist_groups.items():
        eligible=[r for r in rows if r.get('epoch') and r.get('validation_macro_ade')]
        if not eligible: continue
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        axes[0].plot([float(r['epoch']) for r in eligible],[float(r['train_loss']) for r in eligible]); axes[0].set(xlabel='Epoch',ylabel='Training objective (configured representation)')
        axes[1].plot([float(r['epoch']) for r in eligible],[float(r['validation_macro_ade']) for r in eligible]);axes[1].set(xlabel='Epoch',ylabel='Validation macro ADE / frame diagonal')
        fig.suptitle(run,fontsize=8);save(fig,'training_'+digest(run))
    # Search plots partition protocols, never mix model families or horizons.
    search_groups=defaultdict(list)
    for r in search:
        context=tuple(str(r.get(k)) for k in ('model','L','H','dataset_sha256','input_source','corruption'))
        search_groups[context].append(r)
    for context,rows in search_groups.items():
        fig,ax=plt.subplots(figsize=(8,4)); ax.scatter(range(1,len(rows)+1),[r['diagonal_macro_ADE_mean'] for r in rows])
        ax.set(xlabel='Validation rank within protocol',ylabel='Validation macro ADE / frame diagonal',title=f'Hyperparameter search: {context[0]}, L={context[1]}, H={context[2]}')
        save(fig,'search_'+digest(str(context)))
    return saved


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--no-predictions',action='store_true',help='Skip large prediction CSV.gz export for interim reports')
    args=parser.parse_args();print(json.dumps(generate_publication(args.results,args.output,export_predictions=not args.no_predictions),ensure_ascii=False,indent=2))
