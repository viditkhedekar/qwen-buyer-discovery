"""Train Qwen3 LoRA on real buyer records and evaluate held-out buyers."""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

MODEL = "mlx-community/Qwen3-0.6B-4bit"
REVISION = "73e3e38d981303bc594367cd910ea6eb48349da8"
CONFIG = dict(fine_tune_type="lora", num_layers=8, lora_parameters=dict(
    rank=8, scale=2.0, dropout=0.0, keys=["self_attn.q_proj","self_attn.v_proj"]))
LABELS = "ABC"
GUIDE = """Qualify a buyer project for this seller.
A: Pursue. The work matches and bids or quotes are open as of the record date.
B: Verify. The work is relevant but timing or supplier selection is unclear.
C: Skip. The work is unrelated, completed, cancelled, closed or awarded.
Return only A, B or C."""


def prompt(seller, record):
    return f"{GUIDE}\nSeller services: {seller}\nBuyer record: {record}"


def make_tokens(tokenizer, rows):
    return [tokenizer.apply_chat_template(
        [{"role":"user","content":prompt(row["seller"],row["record"])}],
        add_generation_prompt=True, enable_thinking=False, tokenize=True
    ) for row in rows]


def pack(tokens):
    last = [len(row)-1 for row in tokens]
    width = max(last)+1
    return mx.array([row+[0]*(width-len(row)) for row in tokens]),mx.array(last)


def scores(net, batch, choices):
    tokens, last = batch
    final_hidden = net.model(tokens)[mx.arange(len(last)), last]
    head = net.model.embed_tokens.as_linear if net.args.tie_word_embeddings else net.lm_head
    return head(final_hidden)[:,choices].astype(mx.float32)


def log_policy(net, batch, choices):
    logits = scores(net,batch,choices)/1.25
    return logits-mx.logsumexp(logits,axis=1,keepdims=True)


def print_metrics(rows, predictions):
    labels = [row["label"] for row in rows]
    correct = sum(a==b for a,b in zip(labels,predictions))
    matrix = [[sum(a==x and b==y for a,b in zip(labels,predictions)) for y in LABELS] for x in LABELS]
    recalls = [row[i]/sum(row) for i,row in enumerate(matrix) if sum(row)]
    predicted_a = sum(row[0] for row in matrix)
    return {
        "correct":correct, "total":len(labels), "accuracy":correct/len(labels),
        "balanced_accuracy":sum(recalls)/len(recalls),
        "pursue_precision":matrix[0][0]/predicted_a if predicted_a else None,
        "pursue_recall":matrix[0][0]/sum(matrix[0]) if sum(matrix[0]) else None,
        "confusion_matrix_ABC":matrix,
    }


def save_adapter(net, path):
    path.mkdir(parents=True,exist_ok=True)
    (path/"adapter_config.json").write_text(json.dumps(CONFIG,indent=2))
    mx.save_safetensors(str(path/"adapters.safetensors"),dict(tree_flatten(net.trainable_parameters())))


def restore(net, path):
    net.load_weights(str(path/"adapters.safetensors"),strict=False)


def predict(net, tokens, choices):
    answers=[]
    for i in range(0,len(tokens),8):
        picks=mx.argmax(scores(net,pack(tokens[i:i+8]),choices),axis=1).tolist()
        answers.extend(LABELS[pick] for pick in picks)
    return answers


def shuffled_batches(length, size, rng):
    order=list(range(length))
    rng.shuffle(order)
    return [order[i:i+size] for i in range(0,length,size)]


def train(args):
    randomizer=random.Random(args.seed)
    mx.random.seed(args.seed)
    data_bytes=Path("dataset.json").read_bytes()
    data=json.loads(data_bytes)
    net,tokenizer=load(MODEL,revision=REVISION)
    choices=mx.array([tokenizer.encode(letter,add_special_tokens=False)[0] for letter in LABELS])
    tokens={split:make_tokens(tokenizer,rows) for split,rows in data.items()}
    train_rows=data["train"]
    targets=[LABELS.index(row["label"]) for row in train_rows]
    weights={label:len(targets)/(3*count) for label,count in Counter(targets).items()}
    validation_tokens=tokens["validation"]
    print("Base validation",print_metrics(data["validation"],predict(net,validation_tokens,choices)),flush=True)
    net.freeze()
    linear_to_lora_layers(net,CONFIG["num_layers"],CONFIG["lora_parameters"])

    def supervised(model,batch,labels,class_weights):
        losses=nn.losses.cross_entropy(scores(model,batch,choices),labels)
        return mx.mean(losses*class_weights)

    def reinforcement(model,batch,actions,advantages,reference):
        current=log_policy(model,batch,choices)
        picked=mx.take_along_axis(current,actions,axis=1)
        kl=mx.sum(mx.exp(current)*(current-reference),axis=1)
        return -mx.mean(picked*advantages)+.04*mx.mean(kl)

    def batches():
        return shuffled_batches(len(train_rows),args.batch_size,randomizer)

    def update(optimizer,loss,gradients):
        gradients,_=optim.clip_grad_norm(gradients,1.0)
        optimizer.update(net,gradients)
        mx.eval(net.trainable_parameters(),optimizer.state,loss)

    out=Path(args.output)
    amp=nn.value_and_grad(net,supervised)
    optimizer=optim.Adam(learning_rate=8e-5)
    history=[]
    best=float("-inf")
    for epoch in range(args.supervised_epochs):
        for iteration, indices in enumerate(batches(),1):
            batch=pack([tokens["train"][i] for i in indices])
            labels=[targets[i] for i in indices]
            loss,gradients=amp(net,batch,mx.array(labels),mx.array([weights[l] for l in labels]))
            update(optimizer,loss,gradients)
            if iteration%25==0:
                print(f"SFT {epoch+1} step {iteration} loss {loss.item():.3f}",flush=True)
        metric=print_metrics(data["validation"],predict(net,validation_tokens,choices))
        history.append(dict(phase="sft",epoch=epoch+1,metrics=metric))
        print(history[-1],flush=True)
        if metric["balanced_accuracy"]>best:
            best=metric["balanced_accuracy"]
            save_adapter(net,out/"supervised")

    restore(net,out/"supervised")
    reference=[]
    for offset in range(0,len(train_rows),8):
        reference.extend(log_policy(net,pack(tokens["train"][offset:offset+8]),choices).tolist())

    policy_gradient=nn.value_and_grad(net,reinforcement)
    optimizer=optim.Adam(learning_rate=2e-5)
    best=float("-inf")
    for epoch in range(args.rl_epochs):
        for iteration, indices in enumerate(batches(),1):
            batch=pack([tokens["train"][i] for i in indices])
            labels=mx.array([targets[i] for i in indices])[:,None]
            actions=mx.random.categorical(log_policy(net,batch,choices),num_samples=16)
            rewards=mx.where(actions==labels,1.,mx.where(actions==0,-2.,-1.))
            advantages=(rewards-mx.mean(rewards,axis=1,keepdims=True))/(mx.std(rewards,axis=1,keepdims=True)+1e-5)
            mx.eval(actions,advantages)
            loss,gradients=policy_gradient(net,batch,actions,advantages,mx.array([reference[i] for i in indices]))
            update(optimizer,loss,gradients)
            if iteration%25==0:
                print(f"RL {epoch+1} step {iteration} loss {loss.item():.3f}",flush=True)
        metric=print_metrics(data["validation"],predict(net,validation_tokens,choices))
        history.append(dict(phase="rl",epoch=epoch+1,metrics=metric))
        print(history[-1],flush=True)
        if metric["balanced_accuracy"]>best:
            best=metric["balanced_accuracy"]
            save_adapter(net,out/"rl")

    del net
    report={"model":MODEL,"revision":REVISION,"dataset_sha256":hashlib.sha256(data_bytes).hexdigest(),
            "history":history,"metrics":{}}
    comparisons={}
    for mode in ("base","supervised","rl"):
        adapter_path=None if mode=="base" else str(out/mode)
        model,_=load(MODEL,revision=REVISION,adapter_path=adapter_path)
        comparisons[mode]={split:predict(model,tokens[split],choices) for split in ("test","private_test")}
        report["metrics"][mode]={split:print_metrics(data[split],answers) for split,answers in comparisons[mode].items()}
        print(mode,report["metrics"][mode],flush=True)
        del model
    for split in ("test","private_test"):
        rows=[]
        for i,row in enumerate(data[split]):
            rows.append(dict(row, predictions={mode:predictions[split][i] for mode,predictions in comparisons.items()}))
        (out/f"{split}_predictions.json").write_text(json.dumps(rows,indent=2,ensure_ascii=False))
    (out/"results.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default="run-01")
    parser.add_argument("--batch-size",type=int,default=4)
    parser.add_argument("--supervised-epochs",type=int,default=3)
    parser.add_argument("--rl-epochs",type=int,default=2)
    parser.add_argument("--seed",type=int,default=19)
    train(parser.parse_args())
