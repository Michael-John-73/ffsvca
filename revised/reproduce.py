"""We reanalyzed stored watermark scores on the CPU at fixed thresholds."""
from pathlib import Path
import argparse, csv, hashlib, json, math, os, platform, shutil, subprocess, sys, tempfile
from collections import Counter
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
S = ROOT / 'supplement'
V = ROOT / 'validation'
GROUPS = ('main','secondary','mechanism','matched','external','learned')
EXTRA = ('threshold_stability.csv','bootstrap_sensitivity.csv','bootstrap_direct.csv','operating_map_5pct.csv')
def digest(f):
    with f.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def require(ok, label):
    if not ok: raise ValueError(label)

def load(f):
    return json.loads(f.read_bytes())

def write(f,o):
    f.write_bytes((json.dumps(o,indent=2,ensure_ascii=False)+'\n').encode('utf8'))

def rows(f):
    with f.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)

def verify_list(root):
    listing=(root/'SHA256SUMS').read_text(encoding='utf8').splitlines()
    for ln in listing:
        expected,key=ln.split('  ',1)
        f=(root/key).resolve()
        require(f.is_relative_to(root) and f.is_file() and digest(f)==expected,'Checksum mismatch: '+key)
    return len(listing)

def subprocess_py(f,*args):
    subprocess.run([sys.executable,'-s','-B','-X','utf8',str(f),*map(str,args)],cwd=ROOT,check=True)

def verify_sources():
    n=verify_list(ROOT)
    require(verify_list(S)==76,'Analysis file count')
    records=load(S/'source_hashes.json')['inputs_and_records_sha256']
    for key,h in records.items():
        if key.startswith('src/'):
            # We recorded the generation code hashes separately from the CPU analysis.
            continue
        if key.startswith('inputs/'):
            f=S/key
        else:
            rel=key.removeprefix('run/')
            f=S/'scores'/rel if (S/'scores'/rel).is_file() else V/rel
        require(f.resolve().is_relative_to(ROOT) and digest(f)==h,'Recorded source changed: '+key)
    audit=load(V/'trajectory_check.json')
    require(audit['batch']==20 and audit['max_difference']==0,'Reference path record')
    lat=list(rows(V/'latent_hashes.csv'))
    plan=list(rows(S/'scores/plan.csv'))
    cols=['seed','prompt_id','split','latent_seed']
    require(len(lat)==len(plan)==len({v['latent_sha256'] for v in lat})==5000 and
            all(all(a[c]==b[c] for c in cols) for a,b in zip(lat,plan)),'Latent record')
    require(all(int(v['latent_seed'])==100000000+1000000*int(v['seed'])+int(v['prompt_id']) and
                int(v['attack_seed'])==10000000+1000000*int(v['seed'])+int(v['prompt_id']) for v in plan),'Seed rules')
    cal={int(x['prompt_id']) for x in plan if x['seed']=='0' and x['split']=='cal'}
    require(sorted(cal)==load(S/'inputs/calibration_ids.json') and 262 not in cal,'Fixed split and example')
    reg=list(rows(V/'regen_plan.csv'))
    keys=['seed','prompt_id','label','strength','rep','noise_seed']
    regkeys=lambda rs:{tuple(r[k] for k in keys) for r in rs}
    require(len(reg)==len(regkeys(reg))==7200 and regkeys(reg)==regkeys(rows(S/'scores/regen.csv')),'Regeneration plan')
    require({x['noise_seed'] for x in reg}=={x['noise_seed'] for x in rows(V/'regenerated_hashes.csv')},'Regeneration draws')
    require([r['image_id'] for r in rows(V/'coco_plan.csv')]==load(S/'inputs/coco_ids.json'),'COCO selection')
    ex=load(V/'example_scores.json')
    subset=[r for r in rows(S/'scores/main.csv') if r['seed']=='0']
    clean={int(r['prompt_id']):float(r['score_z']) for r in subset if r['label']=='0' and r['attack_id']=='none'}
    require(clean=={int(r['prompt_id']):float(r['score_z']) for r in rows(V/'s0_clean.csv')},'Early control scores')
    cutoff=sorted(clean[i] for i in cal)[475]
    require(cutoff==ex['cutoff'],'Figure 1 threshold')
    for a,printed in zip(['none','jpeg_q50','noise_s005','rotation'],ex['table'][1:],strict=True):
        vals=sorted((r['label'],float(r['score_z']))for r in subset if int(r['prompt_id'])==262 and r['attack_id']==a)
        require([item for _,x in vals for item in (f'{x:.3f}','Positive' if x>cutoff else 'Negative')]==printed[1:],'Figure 1 '+a)
    print(f'Checked {n} files, the prompt split, score records and Figure 1 decisions.',flush=True)
    return n

def compare_csv(f, ref, strict):
    """We checked byte equality and numerical agreement separately."""
    if digest(f)==digest(ref): return 'byte-identical'
    require(not strict,'Strict byte comparison failed for '+f.name)
    with f.open(encoding='utf-8',newline='') as a, ref.open(encoding='utf-8',newline='') as b:
        for line,(xs,ys) in enumerate(zip(csv.reader(a),csv.reader(b),strict=True),1):
            for col,(x,y) in enumerate(zip(xs,ys,strict=True),1):
                if x==y: continue
                ok=False
                if line>1 and any(c in x+y for c in ('.','e','E')):
                    try:
                        ok=math.isclose(float(x),float(y),rel_tol=1e-12,abs_tol=1e-14)
                    except ValueError:
                        pass
                require(ok,f'{f.name} line {line}, column {col}: {x!r} vs {y!r}')
    return 'numerically equivalent'

def full(out,strict):
    import importlib.metadata as md
    try:
        versions={k:md.version(k)for k in ['numpy','pandas','scipy','pillow','matplotlib']}
    except md.PackageNotFoundError as e:
        raise ValueError('Full replay requires the packages in requirements.txt for Python 3.12.') from e
    print('CPU environment',versions,flush=True)
    sys.path[:0]=[str(S),str(S/'src')]
    import replay_scores as rp
    import early, figures
    ex=rp.ex
    report={}
    with tempfile.TemporaryDirectory(prefix='scores-') as temp:
        run=Path(temp)/'run'
        shutil.copytree(S/'scores',run)
        for k in ['coco_plan.csv','s0_clean.csv']:shutil.copyfile(V/k,run/k)
        results=run/'results'
        print('Replaying the primary grid, resampling and paired tests ...',flush=True)
        rp.analyse_main.run(run)
        rp.secondary.run(run)
        rp.mechanism.run(run)
        early.run(run,['e7','e9'])
        cal,test,latent=ex.read_plan(run)
        robin=ex.scores_by_method(run,'main.csv',range(5),ex.CONDITIONS)
        tree=ex.scores_by_method(run,'tree.csv',range(3),ex.CONDITIONS)
        dwt=ex.scores_by_method(run,'e9.csv',(0,),ex.DWT)
        tables={'e7':ex.evaluate_coco(run/'coco.csv',robin,cal),
                'e8':ex.evaluate_regen(run/'regen.csv',robin,cal,test,latent),
                **ex.compare_detectors(robin,tree,dwt,cal,test)}
        for name,frame in tables.items():
            ex.save(results/'external'/(name+'.csv'),ex.csv_bytes(frame))
        wam=ex.scores_by_method(run,'learned.csv',(0,),rp.learned.CONDITIONS)
        ex.save(results/'learned/wam.csv',ex.csv_bytes(rp.learned.summarize(wam,cal,test)))
        # We retained the records linking the scores to their summaries.
        for group in ('external','learned'):
            shutil.copy2(S/group/'summary.json',results/group/'summary.json')
        rp.matched_analysis.analyze(run)
        rp.recount(run,results/'matched')
        rp.threshold_stability(run,results)
        rp.finite_bootstrap(run,results)
        rp.bootstrap_checks.generate(run,results,results,write=True)
        pairs=[(ref,ref.relative_to(S)) for group in GROUPS for ref in sorted((S/group).glob('*.csv'))]
        pairs.extend((S/n,Path(n)) for n in EXTRA)
        require(len(pairs)==44,'Expected 44 reference CSVs')
        pairs.extend((V/'results/early'/n,Path('early')/n)for n in ('e7.csv','e9.csv'))
        for ref,rel in pairs:
            f=results/rel
            report[rel.as_posix()]=compare_csv(f,ref,strict)
            target=out/'recomputed'/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(f,target)
        print('CSV checks',dict(Counter(report.values())),flush=True)
        figs=out/'figures'
        figs.mkdir()
        figures.figure(figures.Results(run),figs/'primary_map.pdf')
        subprocess_py(S/'src/plot_regeneration.py','--root',results,'--output',figs/'ext_regen.pdf')
        expected=load(V/'figure_hashes.json')
        matches={k:digest(figs/k)==expected[k] for k in ('primary_map.pdf','ext_regen.pdf')}
        print('Redrawn figure PDF byte matches',matches,flush=True)
        if strict: require(all(matches.values()),'Figure byte differences under strict mode')
        return dict(versions=versions,files=report,figure_byte_match=matches)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['quick','full'],default='quick')
    p.add_argument('--strict',action='store_true',help='Byte comparison for all CSVs and redrawn PDFs.')
    p.add_argument('--out',type=Path,help='New output folder. Defaults to a new timestamped folder in results/.')
    a=p.parse_args()
    require(sys.version_info>=(3,11),'Quick checks require Python 3.11 or later. We used Python 3.12 for full replay.')
    if a.strict and a.mode!='full':p.error('--strict requires --mode full')
    out=(a.out or (ROOT/'results'/(a.mode+'-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f')))).resolve()
    require(not out.exists() and not out.is_relative_to(S) and not out.is_relative_to(V),'The output directory has to be new and outside supplement/ and validation/.')
    os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',
                      MPLBACKEND='Agg',HF_HUB_OFFLINE='1',PYTHONUTF8='1')
    manifest=verify_sources()
    out.mkdir(parents=True)
    print('Results directory',out,flush=True)
    report=dict(mode=a.mode,strict=a.strict,python=platform.python_version(),platform=platform.platform(),
                verified_files=manifest,score_manifest_sha256=digest(S/'source_hashes.json'),utc=datetime.now(timezone.utc).isoformat())
    from display_tables import make
    import paper_tables
    subprocess_py(S/'recount_matched.py')
    subprocess_py(S/'src/verify_details.py','--root',S)
    subprocess_py(S/'src/bootstrap_checks.py','--root',S)
    if a.mode=='full':
        report['replay']=full(out,a.strict)
    paper_tables.run(S,out/'tables')
    make(S,out/'recomputed' if a.mode=='full' else S,out/'tables')
    if a.mode=='full':
        paired={r['attack_id']:r for r in rows(out/'recomputed/early/e7.csv')}
        for row in rows(out/'tables/table07.csv'):
            key=row['attack_id']
            if row['p_holm_four']:
                require(math.isclose(float(row['p_holm_four']),float(paired[key]['p_holm_four']),abs_tol=1e-14),'Independent photo test '+key)
    for name in ['details.json','operating_map_5pct.csv','bootstrap_direct.csv']:
        source=(out/'recomputed'/name if a.mode=='full' and name.endswith('.csv') else S/name)
        shutil.copyfile(source,out/name)
    data=list(rows(out/'operating_map_5pct.csv'))
    changes=[dict(alpha=float(r['alpha']),attack_id=r['attack_id'],
                  monte_carlo_holm=float(r['p_boot_holm']),direct_holm=float(r['p_direct_holm']))
             for r in rows(out/'tables/table04_sensitivity.csv') if r['changed']=='True']
    summary=dict(budget_pct=5,above_seed=sum(int(r['above_seeds']) for r in data),
                 above_mean=sum(int(r['fp'])>125 for r in data),
                 supported=[r['attack_id'] for r in data if r['status']=='both_support'],
                 monte_carlo_sensitive=changes,
                 table_count=sum((out/'tables'/f'table{k:02d}.csv').is_file() for k in range(1,11)),models_executed=False)
    require(summary['supported']==['noise_s003','noise_s005','noise_s008','blurring+noise']
            and summary['above_seed']==35 and summary['above_mean']==7 and summary['table_count']==10
            and [(r['alpha'],r['attack_id']) for r in changes]==[(.01,'noise_s005')],'Primary and secondary checks')
    report.update(summary)
    report['status']='PASS'
    write(out/'verification.json',report)
    print('PASS |',a.mode,'| 35/85 above, 7/17 means above, 4 supported at 5% |',out,flush=True)

if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print('FAILED:',exc,file=sys.stderr)
        raise
