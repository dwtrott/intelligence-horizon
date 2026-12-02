"""Verify downloaded metadata artifact against earlier scored-file audit; no network."""
import hashlib,json,sys,zipfile
from pathlib import Path
COVER='085901f259efc6a6b4e1e440dfef23a2291658f42aff87f8745ad484f451a453'
PAIR='9484af034058afdb4048cf8330626d3267f517fc78034f782783c33e7b775887'
def load(path,sha,name):
    b=Path(path).read_bytes(); assert hashlib.sha256(b).hexdigest()==sha
    with zipfile.ZipFile(path) as z: return json.loads(z.read(name))
def verify(a,b):
    c=load(a,COVER,'ada_raw_coverage.json'); p=load(b,PAIR,'ada_item_moment.json')
    assert c['coverage_gate_passed'] and not c['missing'] and not c['invalid'] and c['revision']==p['revision']
    files={e['path']:e for e in c['files']}; assert len(files)==len(c['files'])==106
    summary={s:{'files':sum(e['split']==s for e in files.values()),'known_bytes':sum(e['metadata']['bytes'] for e in files.values() if e['split']==s)} for s in ('train','test')}
    assert summary==c['summary'] and summary['train']['files']==54 and summary['test']['files']==52
    matches={}
    for step in ('250','300'):
        e=files[f'grpo_n8/minerva_math/global_step_{step}/merged_data_score.jsonl']; m=e['metadata']; q=p['checkpoints'][step]
        assert e['split']=='train' and m['bytes']==q['bytes'] and m['lfs_sha256']==q['sha256']
        matches[step]={'bytes':m['bytes'],'sha256':m['lfs_sha256'],'matches_prior_download':True}
    return {'coverage_artifact_sha256':COVER,'pair_artifact_sha256':PAIR,'revision':c['revision'],'source_manifest_sha256':c['source_manifest_sha256'],'summary':summary,'matched_prior_training_files':matches,'missing':0,'invalid':0,'warning':'Metadata coverage is complete; only two scored-file content hashes independently corroborated by prior audit. No new held-out scores read; grading discrepancy unresolved.'}
if __name__=='__main__':
    Path(sys.argv[3]).write_text(json.dumps(verify(*sys.argv[1:3]),indent=2,sort_keys=True)+'\n')
