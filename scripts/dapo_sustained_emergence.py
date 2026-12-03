"""Descriptive sustained-event audit; original forecast rows, no classifier."""
import hashlib
import json
import sys
from pathlib import Path

RAW_SHA = '13cc9fc7f5bc17fca75c2f182bd4e37c711ceec7d0cc64a6d2b0b1c3c81c353c'
RESULT_SHA = 'afa27b1828cfe00a6e99e2a148bbd5fb87ed10b24865fa2ef0526a9b1b6f6a41'

def audit(raw, panel, h, cadence):
    y = {int(t): v for t, v in raw['y'].items()}
    ts = sorted(y)
    assert ts == list(range(ts[0], ts[-1]+1, cadence))
    assert h % cadence == 0 and all(0 <= v <= 1 for v in y.values())
    def window(a, b):
        return list(range(a, b+1, cadence))
    def test(times, pred):
        if any(t in y and not pred(y[t]) for t in times):
            return 'fail'
        return 'pass' if all(t in y for t in times) else 'censored'
    out = {}
    for q in (.4, .5):
        episodes = []
        i = 0
        while i < len(ts):
            if y[ts[i]] < q:
                i += 1
                continue
            j = i+1
            while j < len(ts) and y[ts[j]] >= q:
                j += 1
            episodes.append(dict(onset=ts[i], last_above=ts[j-1], duration=ts[j-1]-ts[i], left_censored=i==0, right_censored=j==len(ts)))
            i = j
        original = set()
        for t in ts:
            if t+h not in y or y[t] >= q:
                continue
            for j, s in enumerate(ts[:-1]):
                if t < s <= t+h and y[s] >= q and y[ts[j+1]] >= q and (j==0 or y[ts[j-1]] < q):
                    original.add(s)
                    break
        confirmed = []
        for s in sorted(original):
            pre = test(window(s-h, s-cadence), lambda p: p <= q-.02)
            post = test(window(s, s+h), lambda p: p >= q+.02)
            hysteresis = 'fail' if 'fail' in (pre, post) else 'censored' if 'censored' in (pre, post) else 'pass'
            confirmed.append(dict(onset=s, dwell_h=test(window(s,s+h),lambda p:p>=q), dwell_2h=test(window(s,s+2*h),lambda p:p>=q), hysteresis=hysteresis))
        starts = [e['onset'] for e in episodes if not e['left_censored'] and test(window(e['onset'],e['onset']+h),lambda p:p>=q)=='pass']
        first_test = min((r['t'] for r in panel if r['split']=='test'),default=None)
        labels = {}
        for split in ('train','test'):
            counts = dict(original_rows=0, not_at_risk=0, censored=0, purged=0, eligible=0, positives=0, unique_onsets=[], disjoint_n=0, disjoint_positives=0)
            rows = []
            for r in sorted(panel,key=lambda r:r['t']):
                if r['split'] != split:
                    continue
                t = r['t']; counts['original_rows'] += 1
                assert r['dest']==t+h
                if test(window(t-h,t),lambda p:p<q) != 'pass':
                    counts['not_at_risk'] += 1; continue
                if any(s not in y for s in window(t,t+2*h)):
                    counts['censored'] += 1; continue
                if split=='train' and first_test is not None and t+2*h >= first_test-h:
                    counts['purged'] += 1; continue
                events = [s for s in starts if t<s<=t+h]
                rows.append(dict(origin=t, event_onsets=events))
            counts['eligible'] = len(rows)
            counts['positives'] = sum(bool(r['event_onsets']) for r in rows)
            counts['unique_onsets'] = sorted({s for r in rows for s in r['event_onsets']})
            last = -float('inf')
            for r in rows:
                t = r['origin']
                if t-h > last:
                    counts['disjoint_n'] += 1
                    counts['disjoint_positives'] += bool(r['event_onsets'])
                    last = t+2*h
            counts['rows'] = rows
            assert counts['original_rows']==sum(counts[k] for k in ('not_at_risk','censored','purged','eligible'))
            labels[split] = counts
        out[str(q)] = dict(episodes=episodes,original_confirmed=confirmed,labels=labels)
    return out

def main(rawpath,resultpath,outpath):
    a,b = Path(rawpath).read_bytes(),Path(resultpath).read_bytes()
    assert hashlib.sha256(a).hexdigest()==RAW_SHA
    assert hashlib.sha256(b).hexdigest()==RESULT_SHA
    raw,previous = json.loads(a),json.loads(b)
    specs={'vai3lh0e':('cross_task',20,5),'0qjd0wap':('target_shape',40,5),'ow47vvon':('target_shape',40,10),'2tm54kh5':('target_shape',40,10)}
    out = {}
    for run,(name,h,cadence) in specs.items():
        panel=[r for split in ('train','test') for r in previous[name][split] if r['run']==run]
        out[run]=audit(raw[run],panel,h,cadence)
        for q in ('.4','.5'):
            k=str(float(q))
            assert [r['onset'] for r in out[run][k]['original_confirmed']]==previous[name]['emergence'][run][k]['confirmed_crossings']
    gates={}
    for q in ('0.4','0.5'):
        train=sum(len(v[q]['labels']['train']['unique_onsets']) for v in out.values())
        test_runs=sum(bool(v[q]['labels']['test']['unique_onsets']) for v in out.values())
        gates[q]=dict(training_onsets=train,positive_test_runs_upper_bound_on_independent_lineages=test_runs,fit_allowed=False if train<10 or test_runs<3 else None)
    result=dict(raw_sha256=RAW_SHA,previous_results_sha256=RESULT_SHA,runs=out,gates=gates)
    Path(outpath).write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':
    main(*sys.argv[1:])
