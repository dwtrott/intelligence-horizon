"""Reproduce score-blind logging geometry and Ada provenance discrepancies."""
import collections, hashlib, json, math, pathlib, sys, zipfile

SOURCES = {
    'olmo': ('olmo-rl-math-coordinates.zip', '3725e64e8366e9ede995ffd80bab49df5001f8f4b4fde4366455456ff2287e12', 'olmo_rl_math_coordinates.json'),
    'ada': ('ada-item-moment.zip', '4240f3d13bff7fd9359586c9d4706cd5ad72e076458f90a2681a45695bc43564', 'ada_item_moment.json'),
}
def load(root, name):
    fn, digest, member = SOURCES[name]
    p = root / fn
    assert hashlib.sha256(p.read_bytes()).hexdigest() == digest
    with zipfile.ZipFile(p) as z:
        return json.loads(z.read(member))
def olmo(d):
    out = []
    for r in d['runs']:
        m = r['metrics']
        control = m['train_objective']['3000']['steps']
        stride = math.gcd(*control)
        assert stride > 1 and control == m['policy_loss']['3000']['steps'] == m['validation_tokens']['3000']['steps']
        keys = ['aime24', 'aime25'] + (['math500'] if 'math500' in m else [])
        buckets = []
        row = {'run': r['run'], 'control_stride_gcd': stride, 'control_count': len(control), 'max_control_step': max(control), 'benchmarks': {}}
        for k in keys:
            a = m[k]['3000']['steps']
            assert a == m[k]['500']['steps'] == m[k+'_n']['3000']['steps']
            c = collections.Counter(s//stride for s in a)
            buckets.append(set(c))
            row['benchmarks'][k] = dict(events=len(a), distinct_logging_buckets=len(c), max_events_in_bucket=max(c.values()), duplicate_bucket_count=sum(v>1 for v in c.values()), nonzero_remainder=sum(s%stride!=0 for s in a), max_remainder=max(s%stride for s in a), events_after_last_control=sum(s>max(control) for s in a), bucket_counts=sorted(c.items()))
        row['common_logging_buckets'] = sorted(set.intersection(*buckets))
        row['common_buckets_unique_for_every_metric'] = [b for b in row['common_logging_buckets'] if all(dict(row['benchmarks'][k]['bucket_counts'])[b]==1 for k in keys)]
        out.append(row)
    return out

def ada(d):
    assert d['identities_equal'] and d['matched_items']==272 and not d['estimator_matches']
    out = {}
    for step, c in d['checkpoints'].items():
        N,n = c['items'],c['responses_per_item']
        a = c['item_counts_histogram']; assert len(a)==n+1 and sum(a)==N
        raw1 = sum(i*h for i,h in enumerate(a)); raw2 = sum(i*(i-1)*h for i,h in enumerate(a))
        p1,p2 = c['published']; x,y = p1*N*n,(2*p1-p2)*N*n*(n-1)
        pub1,pub2 = round(x),round(y); assert abs(x-pub1)<1e-8 and abs(y-pub2)<1e-8
        assert abs(raw1/(N*n)-c['pass1'])<1e-12
        assert abs(2*raw1/(N*n)-raw2/(N*n*(n-1))-c['pass2'])<1e-12
        # Conditional lower bounds only: if response identities and denominators match.
        min_flips = max(abs(pub1-raw1), math.ceil(abs(pub2-raw2)/(2*(n-1))))
        out[step]=dict(items=N,responses=N*n,raw_successes=raw1,published_implied_successes=pub1,raw_ordered_success_pairs=raw2,published_implied_ordered_success_pairs=pub2,minimum_disagreeing_labels_if_matched=min_flips,minimum_fraction_if_matched=min_flips/(N*n),raw_pass1=c['pass1'],published_pass1=p1,raw_pass2=c['pass2'],published_pass2=p2)
    out['raw_pass1_change']=out['300']['raw_pass1']-out['250']['raw_pass1']
    out['published_pass1_change']=out['300']['published_pass1']-out['250']['published_pass1']
    return out

def main(root, output):
    obj={'scope':'retrospective provenance diagnostics; logging buckets are not checkpoint identities; label disagreement bound conditional on identical response identities; no new forecasts', 'sources':SOURCES, 'olmo':olmo(load(root,'olmo')), 'ada':ada(load(root,'ada'))}
    output.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
if __name__=='__main__': main(pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2]))
