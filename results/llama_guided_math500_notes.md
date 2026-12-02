# Llama MATH-500 target-only external diagnostic — 2026-12-02

Protocol d7222b91679d1abd1dfe715803d8edc22d810a17 fixed before scoring, after viewing published tables. Code 0874d43ed65624bc4c3bc563dbc7af3351ac319c; full JSON dd27cb44a11ba47d0b220db1836f98856fb17a80. Both fetched back from branch; script blob ffaa96f54cbe66cf7dfd812d1694aa360d48286a; JSON blob 6b455c7656d40828389ef697480373435f8a8e0a. Reproduce with `node scripts/llama_guided_math500_baselines.mjs > /tmp/llama.json`; compare to results JSON. Two direct JavaScript executions matched exactly; separately executed NumPy least-squares reconstruction of 14 pooled scores agreed within 3.34e-16 and produced byte-identical verification JSON twice (SHA256 ecfa82db32ebdac986e7bc4a0b8299366e0d9f44b36b8bbdea372d8cf559e1cb). Initial Python verification serialized mixed int/string keys incorrectly; fixed to string keys; no prediction changes. Verification reconstructs from same table counts, not raw records.

Ten Llama-3.2-1B-Instruct guided-RL training trajectories (one seed per reward/donor configuration), 13 points each, 500 questions per checkpoint. Four sources listed in script; same base revision, deduplicated 64/512 inverted rows. Donor label count is NOT parameter scale. 130 checkpoint scores, not 65,000 independent observations; repeated questions and related runs.

| Model | 25-step log loss (80) | 50-step log loss (70) | 50-step ECE |
|---|---:|---:|---:|
| Persistence | .560014092 | .562176664 | .005885714 |
| Last 3 mean | .559873565 | .562245379 | .005961905 |
| Last 5 mean | .560471200 | .563111710 | .013354286 |
| Linear extrapolation | .560712980 | .564012015 | .014531429 |
| Quadratic extrapolation | .561960898 | .576371658 | .031902857 |
| Endpoint drift | .560495282 | .563640071 | .012785714 |
| Half endpoint drift | .560158834 | .562494427 | .007421429 |

All origin histories precede the destination. No parameters fitted across runs. At 25 steps, mean3 improves persistence by .000140527, squared error .000165472 vs .000214650 (22.91% reduction); ECE .003591667 vs .002825. Leave-reward-group-out improvement range [.000104029,.000171661]; leave-donor-out [.000068912,.000173851]. Disjoint 20 forecasts (origin 100 and 250 per run): mean3 improves by .000206684. At 50 steps mean3 loses by .000068715; leave-donor-out [-.000093114,-.000055579], leave-reward-out [-.000146141,+.000022486]. Disjoint 10 first origins: mean3 loses by .000976164. Quadratic 50-step squared error .004015637 vs persistence .000206514 (19.45x). These sensitivity extrema are descriptive, not population CIs. Polynomial forecasts are target-only extrapolators, not fitted prerequisite models; cannot infer prerequisite derivative validity.

All ten initial scores of the same base vary .120-.150, sample SD .0094493, mean .1318. This is empirical between-execution variability at W0, not an iid measurement-error variance estimate. Step 25 gains .006-.152. Frozen emergence rule (five scores <=.10, next two >=.50) has zero eligible origins; no trajectory attains two adjacent scores >=.50. Not an emergence classifier.

## Format-mediated apparent emergence

N256 inverted reward source: https://huggingface.co/JaeWooShin/Llama-3.2-1B-few-gt-N256-u1-lam5-inverted-wronglabel (published card). Despite rewarding wrong boxed answers, strict MATH-500 accuracy rose .134 to .298 while boxed-answer coverage rose .544 to .950. Let observed correct-and-boxed fraction y=c*q, c boxed fraction, q correct conditional on boxing. Then q0=.2463235294, q1=.3136842105. Symmetric exact accounting decomposition:
`delta y = delta c * (q0+q1)/2 + delta q * (c0+c1)/2 = .1136815712 + .0503184288 = .164`.
Coverage term is 69.32% of observed gain. This is accounting, not causal attribution: conditioning set changes, and values are card aggregates. If unboxed correctness is entirely unknown, format-neutral answer accuracy is bounded [y,y+1-c], i.e. [.134,.590] and [.298,.348]; difference bounded [-.292,+.214]. No conclusion about sign of latent change from these aggregates alone. For future emergence forecasts, measure format coverage separately, independently regrade all answers including unboxed outputs, and require a sustained advance on fixed format-neutral targets. Avoid derivative estimates of format-sensitive score as direct competence signals.

## Raw acquisition and next gate

Verified the public inverted/validation directory lists 13 JSONL files, 14.9 MB total: https://huggingface.co/JaeWooShin/Llama-3.2-1B-few-gt-N256-u1-lam5-inverted-wronglabel/tree/main/inverted/validation . Revision eb00a9ccc69a7e4b9370a8c60027771e2c4a5ec0. Endpoint redirect ETags (git blobs) 186c20c9886ba6e0027bb7af6509f9499340da5c and f2c357d2ba3c4b283292ee0886b284160b786d4f. Viewed raw snippets containing input/output/gts/step/reward/acc; not full records. Direct local DNS and download failed. Committed pinned two-endpoint CPU acquisition workflow 780581a13c8be76b9ee7caea773c2cd71d06c74a (no execution yet visible). It checks git blobs, 500 records each, true accuracy counts, matched input+gold hashes and literal box marker transitions. A literal marker is not a parsed box. Need check CI before claiming raw verification. No paid compute.

Additional candidate SimpleRL-Zoo https://github.com/hkust-nlp/simpleRL-reason documents ten trained models, including Llama/Mistral/Qwen and free-response math, but inspected public table is endpoints; repeated multi-benchmark raw histories not established. Need acquire those or another family's repeated harder+easier benchmarks, actual compute and comparable loss before the central derivative hypothesis can be tested on a genuinely independent advanced-math cohort. Do not infer temporal derivatives from endpoints or use adversarial reward as a precursor. No changes to earlier frozen tests.

## Raw endpoint execution follow-up

First workflow https://github.com/dwtrott/intelligence-horizon/actions/runs/46874471180 failed at the final exact-prompt-set assertion, after both pinned git blob, 500-row, step, boolean accuracy and correct-count assertions passed (67/500 and 149/500). Raw examples show the system prompt date changed from 23 Sep to 24 Sep 2026. This is a genuine evaluation-context change; the strict prompt identity is not established. Commit 15d47c040e50a898c626c06e9b59f904fbdd2a2b normalizes only the explicitly observed Today Date line in the system prefix, retains exact prompt match counts and date distributions, and requires equality of all other prompt and gold bytes before paired transition accounting. Retry https://github.com/dwtrott/intelligence-horizon/actions/runs/46874723607 was queued when last checked. Do not claim normalized matching or paired transitions until successful. Existing PR workflows also retriggered on commits; no paid runner was requested.
