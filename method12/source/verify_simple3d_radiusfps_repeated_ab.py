"""Validate and summarize the four-pass native-vs-RadiusFPS capsule benchmark."""
import csv
import json
import statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE/'results/radiusfps_repeated_ab_capsule_20261130'
SEQUENCE=((1,'native'),(1,'radius'),(2,'radius'),(2,'native'))


def load(path):return json.loads(path.read_text())


def rows(path):
    with path.open(newline='') as stream:return list(csv.DictReader(stream))


def stage(folder,count):
    return next(float(r['mean_ms']) for r in rows(folder/'stage_summary.csv')
                if r['phase']=='test' and r['stage']=='fps'
                and f'output_count={count}' in r['detail'])


def main():
    folders={(repeat,variant):ROOT/f'run_{repeat:02d}_{variant}'/'gpu_kdtree/minishift/capsule'
             for repeat,variant in SEQUENCE}
    summaries={key:load(folder/'summary.json') for key,folder in folders.items()}
    envs={key:load(folder/'environment.json') for key,folder in folders.items()}
    first=folders[(1,'native')]
    manifest=load(first/'manifest.json')
    bank_hash=envs[(1,'native')]['memory_bank']['sha256']
    table=[]
    sample_data={}
    for key in SEQUENCE:
        repeat,variant=key
        folder=folders[key];summary=summaries[key];env=envs[key]
        assert summary['status']=='complete'
        assert summary['train_count']==54 and summary['test_count']==130
        assert load(folder/'manifest.json')==manifest
        assert env['args']==envs[(1,'native')]['args']
        assert env['source_sha256']==envs[(1,'native')]['source_sha256']
        assert env['memory_bank']['sha256']==bank_hash
        assert summary['metrics']==summaries[(1,'native')]['metrics']
        if variant=='native':assert env['fps']['variant']=='hybrid'
        else:assert env['fps']['smoothing_sampler']=='RadiusFPS spherical voxel pruning plus point skip'
        tests=rows(folder/'test_timings.csv')
        assert len(tests)==130
        sample_data[key]=tests
        table.append(dict(order=len(table)+1,repeat=repeat,variant=variant,
            train_count=54,test_count=130,
            inference_mean_ms=summary['inference_mean_ms'],
            inference_median_ms=summary['inference_median_ms'],
            feature_mean_ms=1000*statistics.mean(float(r['feature_s']) for r in tests),
            score_mean_ms=1000*statistics.mean(float(r['score_s']) for r in tests),
            feature_fps_mean_ms=stage(folder,4096),
            smoothing_fps_mean_ms=stage(folder,1024)))
    reference=[r['path'] for r in sample_data[(1,'native')]]
    assert all([r['path'] for r in sample_data[key]]==reference for key in SEQUENCE)
    paired=[]
    for i,path in enumerate(reference):
        values={key:1000*float(sample_data[key][i]['inference_s']) for key in SEQUENCE}
        a=(values[(1,'native')]+values[(2,'native')])/2
        b=(values[(1,'radius')]+values[(2,'radius')])/2
        paired.append(dict(index=i,path=path,native_mean_ms=a,radius_mean_ms=b,
                           radius_minus_native_ms=b-a))
    with (ROOT/'runs.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    with (ROOT/'paired_samples.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(paired[0]));writer.writeheader();writer.writerows(paired)
    averages={variant:{name:statistics.mean(row[name] for row in table if row['variant']==variant)
                       for name in ('inference_mean_ms','feature_mean_ms','score_mean_ms',
                                    'feature_fps_mean_ms','smoothing_fps_mean_ms')}
              for variant in ('native','radius')}
    difference={name:averages['radius'][name]-averages['native'][name]
                for name in averages['native']}
    result=dict(status='verified',order='native-radius-radius-native',
        same_manifest=True,same_bank_sha256=bank_hash,same_source_and_args=True,
        same_all_metrics=True,same_test_order=True,passes=table,
        average_ms=averages,radius_minus_native_ms=difference,
        paired_sample_delta_median_ms=statistics.median(r['radius_minus_native_ms'] for r in paired),
        caveat='Two full repetitions per condition, one ABBA sequence; not a statistical confidence bound.')
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2))
    (ROOT/'progress.json').write_text(json.dumps(dict(status='verified'),indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
