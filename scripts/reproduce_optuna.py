"""Controlled HAT v3/v4 reproduction. Run with --data pointing to original PaySim CSV."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import pandas as pd
import river
from river import tree

from fraudstream.datasets import CONFIGS, load_paysim
from fraudstream.labels import add_protocol_labels, protocol_delay, protocol_splits, segment
from fraudstream.evaluation import prequential, precision_recall_at_k

VARIANTS = {'info_gain': ('info_gain','nba'), 'gini': ('gini','mc'), 'hellinger': ('hellinger','nba')}
DEFAULT = {'grace_period':200, 'delta':1e-7, 'tau':0.05, 'nb_threshold':0}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('data/paysim.csv'))
    p.add_argument('--output',type=Path,default=Path('reproduction_results'))
    p.add_argument('--variant',choices=['all',*VARIANTS],default='gini')
    p.add_argument('--mode',choices=['defaults','best','both'],default='defaults')
    p.add_argument('--fraction',type=float,default=1.0)
    p.add_argument('--track-memory',action='store_true')
    a=p.parse_args()
    if not a.data.is_file(): p.error(f'PaySim CSV not found: {a.data}')
    if not 0 < a.fraction <= 1: p.error('--fraction must be in (0,1]')
    a.output.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256()
    with a.data.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''): digest.update(block)
    csv_hash=digest.hexdigest()
    print('PaySim SHA256:',csv_hash,flush=True)
    expected='16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b'
    if csv_hash != expected: print('WARNING: original PaySim hash differs from user-provided hash.',flush=True)
    df,features=load_paysim(str(a.data))
    df=df.iloc[:int(len(df)*a.fraction)].copy()
    delay=protocol_delay(df)
    splits=protocol_splits(df)
    print('Rows:',len(df),'delay:',delay,'cutoffs:',splits,flush=True)
    variants=list(VARIANTS) if a.variant=='all' else [a.variant]
    jobs=[]
    for variant in variants:
        if a.mode in ('defaults','both'):
            for seed in (42,0):
                for share in (0.99,1.0):
                    jobs.append((variant,'default',seed,share,dict(DEFAULT)))
        if a.mode in ('best','both'):
            for version in ('ties_v3','v4'):
                repo_root = Path(__file__).resolve().parent.parent
                reference_dir = repo_root / "optuna_reproduction"

                j = json.loads(
                    (reference_dir / f"{version}_{variant}.json").read_text(
                        encoding="utf-8"
                    )
                )
                hp={k:j['model_params'][k] for k in DEFAULT}
                seed=42 if version=='ties_v3' else 0
                share=0.99 if version=='ties_v3' else 1.0
                jobs.append((variant,'best_'+version,seed,share,hp))
    # Construct labels once per label seed. Models never share learned state.
    labeled={}
    for seed in sorted({job[2] for job in jobs}):
        labeled[seed]=add_protocol_labels(df,delay,seed=seed)
    output_file=a.output/'results.csv'
    done=set()
    if output_file.exists():
        existing=pd.read_csv(output_file)
        done=set(existing['job_id'].astype(str))
    metadata={'csv_sha256':csv_hash,'rows':len(df),'delay':str(delay),'splits':{k:str(getattr(splits,k)) for k in ('start','t20','t0','end')},'features':features,'river_version':river.__version__,'fraction':a.fraction,'track_memory':a.track_memory,'mode':a.mode}
    meta_file=a.output/'metadata.json'
    if meta_file.exists() and json.loads(meta_file.read_text())!=metadata:
        p.error('Existing output metadata differs. Choose another --output directory.')
    meta_file.write_text(json.dumps(metadata,indent=2))
    for index,(variant,kind,label_seed,share,hp) in enumerate(jobs,1):
        job_id=f'{variant}_{kind}_labels{label_seed}_share{share}'
        if job_id in done:
            print(f'[{index}/{len(jobs)}] SKIP {job_id}',flush=True);continue
        print(f'[{index}/{len(jobs)}] RUN {job_id}',flush=True)
        labeled_df=labeled[label_seed]
        prefix=segment(labeled_df,splits,'prefix')
        rate=float(prefix['TX_FRAUD'].mean())
        criterion,leaf=VARIANTS[variant]
        params=dict(hp,split_criterion=criterion,leaf_prediction=leaf,seed=42,max_share_to_split=share,memory_estimate_period=len(prefix)+1)
        model=tree.HoeffdingAdaptiveTreeClassifier(**params)
        t=time.perf_counter()
        records=prequential(prefix,model,features,track_memory=a.track_memory)
        dev=segment(records,splits,'dev')
        chunks=precision_recall_at_k(dev,CONFIGS['paysim'].chunk,rate,alpha=1.0,drop_partial=True)
        if chunks.empty: raise RuntimeError('No dev chunks. Run with --fraction 1.')
        chunks.to_csv(a.output/f'{job_id}_chunks.csv',index_label='chunk_start')
        row={'job_id':job_id,'variant':variant,'kind':kind,'label_seed':label_seed,'hat_seed':42,'max_share_to_split':share,**hp,'precision_at_k':float(chunks.precision.mean()),'recall_at_k':float(chunks.recall.mean()),'n_chunks':len(chunks),'ci_reliable':len(chunks)>=10,'n_leaves':int(model.n_leaves),'height':int(model.height),'labels_learned':int(records.attrs['labels_learned']),'fraud_labels_learned':int(records.attrs['fraud_labels_learned']),'elapsed_s':float(records.attrs['elapsed_s']),'wall_s':time.perf_counter()-t,'peak_memory_mb':records.attrs.get('peak_memory_mb')}
        pd.DataFrame([row]).to_csv(output_file,mode='a',header=not output_file.exists(),index=False)
        print(f"  Pr@k={row['precision_at_k']:.6f} chunks={len(chunks)} leaves={row['n_leaves']} elapsed={row['elapsed_s']:.1f}s",flush=True)
    print('Finished. Results:',output_file.resolve(),flush=True)

if __name__=='__main__': main()
