"""Evaluate frozen ranking checkpoints on additional primary-source projects."""
import json
import time

import mlx.core as mx
from mlx_lm import load

from rank_rl import MODEL, REVISION, ROOT, evaluate, make_tokens, restore, values


def main():
    mx.set_cache_limit(200_000_000)
    source=ROOT/"private-challenge.json"
    rows=json.loads(source.read_text())
    candidates=json.loads((ROOT/"unseen-projects.json").read_text())
    net,tokenizer=load(MODEL,revision=REVISION,adapter_path=str(ROOT/"supervised"))
    choices=mx.array([tokenizer.encode(k,add_special_tokens=False)[0] for k in "ABC"])
    challenge_tokens=make_tokens(tokenizer,rows)
    benchmark_tokens=make_tokens(tokenizer,candidates)*3
    report={}
    for model,path in [("supervised", ROOT/"supervised"),("rl",ROOT/"adapter")]:
        restore(net,path)
        predictions=values(net,challenge_tokens,choices)
        start=time.monotonic()
        scores=values(net,benchmark_tokens,choices)
        elapsed=time.monotonic()-start
        ranked=[dict(row,score=score) for row,score in zip(rows,predictions)]
        ranked.sort(key=lambda row:-row["score"])
        report[model]={
            "challenge":evaluate(rows,predictions,0.5),
            "ranked":ranked,
            "benchmark":{
                "candidate_evaluations":len(scores),"seconds":round(elapsed,2),
                "candidates_per_second":round(len(scores)/elapsed,2),
                "scope":"Local scoring only, with warm model. Excludes search, downloads and verification."
            },
        }
        print(model,report[model]["challenge"],report[model]["benchmark"],flush=True)
    (ROOT/"challenge-results.json").write_text(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
