import json, re, sys, statistics as st
from collections import defaultdict
d = sys.argv[1]
src = {}
for l in open(d+"/source_info.jsonl", encoding="utf-8"):
    o = json.loads(l); src[o["source_id"]] = o
resp = [json.loads(l) for l in open(d+"/response.jsonl", encoding="utf-8")]
train = [r for r in resp if r["split"]=="train"]
train_src = {r["source_id"] for r in train}
splitter = re.compile(r'(?<=[.!?])\s+|\n+')
def words(s): return len(s.split())
def q(xs):
    xs = sorted(xs); n=len(xs)
    return dict(mean=round(st.mean(xs),1), median=xs[n//2], p90=xs[int(.9*n)], p99=xs[int(.99*n)], max=xs[-1])
by = defaultdict(lambda: defaultdict(list))
for r in train:
    t = src[r["source_id"]]["task_type"]
    sents = [s for s in splitter.split(r["response"]) if s.strip()]
    for k,v in (("resp_words",words(r["response"])),("resp_sents",len(sents))):
        by[t][k].append(v); by["ALL"][k].append(v)
for sid in train_src:
    s = src[sid]; t = s["task_type"]
    ctx = s["source_info"] if isinstance(s["source_info"], str) else json.dumps(s["source_info"], ensure_ascii=False)
    w = words(ctx) + words(s.get("prompt","") or "")*0  # context only
    by[t]["ctx_words"].append(words(ctx)); by["ALL"]["ctx_words"].append(words(ctx))
for t in by:
    print(t, {k: q(v) for k,v in by[t].items()}, "n_resp=",len(by[t]["resp_words"]), "n_src=",len(by[t]["ctx_words"]))
tot_s = sum(by["ALL"]["resp_sents"]); print("TOTAL train sentences (naive splitter):", tot_s, "responses:", len(train))
# group check: are source_ids disjoint across splits
test_src = {r["source_id"] for r in resp if r["split"]=="test"}
print("source overlap train/test:", len(train_src & test_src))
# shared prompts? count distinct prompts across train sources and overlap with test prompts by exact text
def ctxtext(sid):
    s=src[sid]; return s["source_info"] if isinstance(s["source_info"],str) else json.dumps(s["source_info"],sort_keys=True)
tr_ctx = {ctxtext(s) for s in train_src}; te_ctx={ctxtext(s) for s in test_src}
print("exact context-text overlap train/test:", len(tr_ctx & te_ctx), "distinct train contexts:", len(tr_ctx), "of", len(train_src))
