"""Fine-tune Qwen with rewards for choosing useful leads from a candidate pool."""
import argparse
import json
import math
from pathlib import Path
import random
from collections import defaultdict

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm import load

ROOT = Path(__file__).resolve().parent
from train import MODEL, REVISION, make_tokens, pack, scores, save_adapter, restore


def groups(rows, rng, size):
    by_seller = defaultdict(list)
    for index, row in enumerate(rows):
        by_seller[row["seller"]].append(index)
    batches = []
    for indices in by_seller.values():
        rng.shuffle(indices)
        batches.extend(indices[i:i+size] for i in range(0, len(indices), size))
    rng.shuffle(batches)
    return batches


def candidate_score(logits):
    # The relative odds of Pursue, plus partial credit for an opportunity to verify.
    return mx.logaddexp(logits[:, 0], logits[:, 1] + math.log(0.4)) - logits[:, 2]


def ranking_policy(net, batch, choices):
    logits = candidate_score(scores(net, batch, choices))
    # Give the policy an explicit action for withholding the whole batch.
    with_abstain = mx.concatenate([logits, mx.array([0.0])])
    return with_abstain - mx.logsumexp(with_abstain)


def values(net, tokens, choices):
    results = []
    for i in range(0, len(tokens), 6):
        batch = pack(tokens[i:i+6])
        results.extend(candidate_score(scores(net, batch, choices)).tolist())
    return results


def evaluate(rows, probabilities, top_fraction=0.25):
    by_seller = defaultdict(list)
    for row, value in zip(rows, probabilities):
        by_seller[row["seller"]].append((value, row))
    selected = []
    for group in by_seller.values():
        group.sort(key=lambda pair: -pair[0])
        selected.extend(row for _, row in group[:max(1, math.ceil(len(group)*top_fraction))])
    useful = sum(row["label"] in "AB" for row in selected)
    useful_total = sum(row["label"] in "AB" for row in rows)
    opened = sum(row["label"] == "A" for row in selected)
    open_total = sum(row["label"] == "A" for row in rows)
    return {
        "candidates": len(rows), "published": len(selected), "useful": useful,
        "false_positives": len(selected)-useful, "open": opened, "total_open": open_total,
        "precision": round(useful/len(selected), 4),
        "recall": round(useful/useful_total, 4) if useful_total else None,
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("reproduction"))
    args=parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    mx.random.seed(312)
    mx.set_cache_limit(200_000_000)
    rng=random.Random(312)
    data=json.loads((ROOT/"dataset.json").read_text())
    data["unseen"] = json.loads((ROOT/"unseen-projects.json").read_text())
    original = ROOT/"supervised"
    net,tokenizer=load(MODEL,revision=REVISION,adapter_path=str(original))
    net.freeze()
    trainable = [name for name, _ in flatten(net.parameters()) if ".lora_" in name]
    if not trainable:
        raise RuntimeError("No LoRA weights loaded.")
    net.unfreeze(keys=[key.split(".")[-1] for key in trainable], strict=False)
    choices=mx.array([tokenizer.encode(k,add_special_tokens=False)[0] for k in "ABC"])
    tokens={k:make_tokens(tokenizer,rows) for k,rows in data.items()}
    train=data["train"]
    rewards={"A":1.0,"B":0.4,"C":-1.5}
    before=evaluate(data["validation"],values(net,tokens["validation"],choices))
    print("Supervised validation",before,flush=True)

    def loss(net,batch,actions,advantage,reference):
        current=ranking_policy(net,batch,choices)
        kl=mx.sum(mx.exp(current)*(current-reference))
        return -mx.mean(current[actions]*advantage)+0.07*kl

    gradient=nn.value_and_grad(net,loss)
    optimizer=optim.Adam(learning_rate=1.2e-5)
    history=[]
    best=(-1.,-1)
    for epoch in range(1,args.epochs+1):
        for indices in groups(train,rng,8):
            batch=pack([tokens["train"][i] for i in indices])
            labeled=mx.array([rewards[train[i]["label"]] for i in indices]+[0.0])
            reference=mx.stop_gradient(ranking_policy(net,batch,choices))
            actions=mx.random.categorical(reference,num_samples=16)
            sampled=labeled[actions]
            advantage=(sampled-mx.mean(sampled))/(mx.std(sampled)+1e-5)
            mx.eval(reference,actions,advantage)
            objective, grads=gradient(net,batch,actions,advantage,reference)
            grads, _=optim.clip_grad_norm(grads,1.0)
            optimizer.update(net,grads)
            mx.eval(net.trainable_parameters(),optimizer.state,objective)
        result=evaluate(data["validation"],values(net,tokens["validation"],choices))
        history.append(dict(epoch=epoch,**result))
        print(history[-1],flush=True)
        objective=(result["precision"],result["open"])
        if objective>best:
            best=objective
            save_adapter(net,output/"adapter")

    report={"history":history,"supervised_validation":before}
    for name, path in (("supervised",original), ("rl",output/"adapter")):
        restore(net,path)
        report[name]={}
        for split in ("test","unseen","private_test"):
            row_scores=values(net,tokens[split],choices)
            report[name][split]=evaluate(data[split],row_scores)
            if split == "unseen":
                ranked=[dict(row,score=score) for row,score in zip(data[split],row_scores)]
                ranked.sort(key=lambda row:-row["score"])
                (output/f"{name}-unseen-scores.json").write_text(json.dumps(ranked,indent=2,ensure_ascii=False))
        print(name,report[name],flush=True)
    (output/"results.json").write_text(json.dumps(report,indent=2))


from mlx.utils import tree_flatten as flatten

if __name__=="__main__":
    main()
