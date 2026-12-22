"""We compiled the tables from stored or recalculated results using the Python standard library."""
from pathlib import Path
import csv
import json
import math
from statistics import mean

def records(root, name):
    with (root / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def save(path, rows):
    if not rows:
        raise ValueError('Empty table ' + str(path))
    with path.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def probability(x):
    x = float(x)
    return '<0.0001' if x < .0001 else f'{x:.4f}'

def make(root, results, out):
    attacks = json.loads((root / 'inputs/attacks.json').read_bytes())['attacks']
    order = [x['attack_id'] for x in records(out, 'table03')]
    recipes = {x['id']: x['stages'] for x in attacks}
    if len(attacks) != 17 or set(recipes) != set(order):
        raise ValueError('Condition and input manifests differ')
    save(out/'table01.csv', [dict(attack_id=a, stages=len(recipes[a]),
        ordered_operations=json.dumps(recipes[a], sort_keys=True, separators=(',', ':')))
        for a in order])
    select = lambda name: records(results, name)
    rates = select('main/rates')
    split = select('main/resplits')
    data = []
    for pct in [1,5,10]:
        t, = [r for r in rates if r['method']=='M3' and float(r['alpha'])==pct/100 and r['attack_id']=='none']
        s, = [r for r in split if r['attack_id']=='none' and float(r['alpha'])==pct/100 and int(r['n_splits'])==2000]
        data.append(dict(alpha_pct=pct,k=math.ceil(501*(100-pct)/100),
                         mean_fpr_pct='%.2f'%(100*float(t['fpr'])),
                         seed_sd_fpr_pp='%.2f'%(100*float(t['fpr_sd'])),
                         mean_tpr_pct='%.2f'%(100*float(t['tpr'])),percentile='%.2f'%float(s['pct_le'])))
    save(out/'table02.csv',data)
    t3 = records(out,'table03')
    totals = select('main/rates_seed')
    all_rules=[]
    for a,row in zip(order,t3):
        for m in ['M1','M2','M3']:
            r, = [v for v in rates if v['attack_id']==a and v['method']==m and float(v['alpha'])==.05]
            group=[v for v in totals if v['attack_id']==a and v['method']==m and float(v['alpha'])==.05]
            fp,tp=[sum(int(v[f]) for v in group) for f in ('fp','tp')]
            if len(group)!=5 or row[m+'_fpr_pct']!='%.2f'%(fp/25) or row[m+'_tpr_pct']!='%.2f'%(tp/25):
                raise ValueError('Five-seed table consistency ' + a + m)
            all_rules.append(dict(attack_id=a,method=m,n_per_label=2500,fp=fp,tp=tp,
                                  fpr_pct=row[m+'_fpr_pct'],tpr_pct=row[m+'_tpr_pct'],
                                  fpr_vs_none_pp='%.2f'%float(r['fpr_vs_none_pp']),
                                  tpr_vs_none_pp='%.2f'%float(r['tpr_vs_none_pp']),
                                  support_at_5pct=row['support'] if m=='M3' else 'not tested'))
    save(out/'table03_counts_and_changes.csv',all_rules)
    data=[]
    for r in select('secondary/order'):
        data.append(dict(alpha_pct=round(float(r['alpha'])*100),metric=r['metric'],
              delta_pp='%+.2f'%float(r['delta_pp']),lo_pp='%.3f'%float(r['ci_lo_pp']),
              hi_pp='%.3f'%float(r['ci_hi_pp']),holm_p=probability(r['p_holm'])))
    save(out/'table05.csv',data)
    data=[]
    records6=select('main/calibration_size')
    for n in (30,50,100,200,500):
        rows=[r for r in records6 if float(r['alpha'])==.05 and int(r['n_cal'])==n]
        if len(rows)!=5: raise ValueError('Calibration subset rows')
        def vals(k):
            return [100*float(r[k]) for r in rows]
        data.append(dict(n=n,k=int(float(rows[0]['rank'])),clean_fpr_pct='%.2f'%mean(vals('none_fpr')),
            sd_min_pp='%.2f'%min(vals('none_sd')),sd_max_pp='%.2f'%max(vals('none_sd')),
            mixed_fpr_pct='%.2f'%mean(vals('pooled_fpr'))))
    save(out/'table06.csv',data)
    data=[]
    for group,key,names in [('probe_changes','probe',['rb15','rb50','tr15','tr50']),
                 ('probe_contrasts','contrast',['depth_robin','depth_tree','key_at_15','key_at_50','interaction'])]:
        block=select('mechanism/'+group)
        for name in names:
            line=dict(contrast=name)
            for a in ['noise_s003','noise_s005','noise_s008','blurring+noise']:
                r,=[r for r in block if r[key]==name and r['attack_id']==a]
                p=probability(r['p_holm']) if r['valid']=='True' else '-'
                line[a+'_delta_pp']='%+.2f'%float(r['delta_pp'])
                line[a+'_p_holm']=p
            data.append(line)
    save(out/'table08.csv',data)
    data=[]
    for r in select('mechanism/bridge_contrasts'):
        data.append(dict(contrast=r['contrast'],metric=r['metric'],
            from_pct='%.2f'%(100*float(r['baseline_rate'])),to_pct='%.2f'%(100*float(r['comparison_rate'])),
            delta_pp='%+.2f'%float(r['delta_pp']),lo_pp='%.2f'%float(r['pointwise_95_lo_pp']),
            hi_pp='%.2f'%float(r['pointwise_95_hi_pp']),holm_p=probability(r['p_holm']),
            changed_clusters=r['n_nonzero_clusters'],gain=r['gain'],loss=r['loss']))
    save(out/'table09.csv',data)
    if [len(records(out,'table%02d'%k)) for k in range(1,11)] != [17,3,17,3,6,5,6,9,4,17]:
        raise ValueError('Table sizes differ from the manuscript')
    print('All ten table views created. Table 1 expands the recipes into 17 rows.')
