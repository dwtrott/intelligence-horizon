"""Metadata-only gate for Signal and Noise, before any new scores are inspected.

Download https://huggingface.co/datasets/allenai/signal-and-noise/resolve/main/data/core-00000-of-00001.parquet
and pass its path. Upstream published SHA256 is pinned below; fail closed on change.
Only two named OLMo2 checkpoint families, not DataDecide or unrelated endpoints.
No score, metric dictionary, or logits column is read. A model revision is not
assumed to be a training coordinate until the metadata audit establishes it.
"""
import hashlib, json, sys
import pyarrow.parquet as pq

SHA = "546f4086b360c99dd839e0aa9ad22ccac871f9a6dc5581a372d06d72a126550b"
MODELS = ["allenai/OLMo-2-1124-7B","allenai/OLMo-2-1124-13B"]
COLS = ["model_path","model_revision","model","model_type","task","primary_metric","num_instances","step","model_params","model_tokens","flops"]
def main():
    path=sys.argv[1]
    with open(path,"rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==SHA
    t=pq.read_table(path,columns=COLS,filters=[("model_path","in",MODELS)])
    rows=t.to_pylist()
    assert all(r["model_path"] in MODELS for r in rows)
    # Preserve duplicates and nulls; no silent averaging, interpolation, or
    # interpretation of FLOPs as measured compute.
    rows.sort(key=lambda r:tuple(str(r[k]) for k in COLS))
    print(json.dumps({"sha256":SHA,"columns":COLS,"records":rows},sort_keys=True,indent=2,allow_nan=False))
if __name__=="__main__":
    main()
