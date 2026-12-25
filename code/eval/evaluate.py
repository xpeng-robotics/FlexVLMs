"""Score FlexBench predictions with saved judgments or an OpenAI-compatible judge."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
from records import index, samples

PROMPTS = Path(__file__).with_name("prompts")
STRUCTURE = re.compile(r"</?think>|<REORIENT>|<CONTINUE>|<\|(?:im_end|endoftext|im_start)\|>")
EVENT = ("STEER", "FOLLOW_UP", "IGNORE")
CONTROL = ("CONTINUE_OK", "FALSE_REORIENT")

def sentences(text):
    text = re.sub(r"[*#`>]+", " ", text)
    pieces = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-•]|\d+[.)])\s+", "", line).strip()
        pieces.extend(p.strip() for p in re.split(r"(?<=[.!?])\s+",line) if p.strip())
    result = []
    for piece in pieces:
        if result and len(piece.split()) < 3:
            result[-1] += " " + piece
        else:
            result.append(piece)
    return result

def digest(raw):
    return hashlib.sha256(raw.encode()).hexdigest()

def request(client, model, name, fields):
    prompt = (PROMPTS/f"{name}.txt").read_text().rstrip("\n").format(**fields)
    response = client.chat.completions.create(model=model,temperature=0,max_tokens=300,
                                             messages=[{"role":"user","content":prompt}])
    content = response.choices[0].message.content or ""
    obj = re.search(r"\{.*\}",content,re.S)
    if not obj:
        raise ValueError("Judge returned no JSON object")
    return json.loads(obj.group())

def judge(client, model, row, label, parts, raw):
    fields = dict(prefix=row["prefix"], old=label["old_caption"] or "(not available)", event=label["reference"],
                  sentences="\n".join(f"{i}. {s}" for i,s in enumerate(parts,1)))
    result = dict(id=row["id"],judge=model,raw_sha256=digest(raw))
    if parts:
        if label["action"] == "<REORIENT>":
            result["first_event_sentence"] = request(client,model,"reorient",fields)["first_event_sentence"]
            result["event_sentences"] = request(client,model,"first_mention",fields)["event_sentences"]
        else:
            result["abrupt_sentence"] = request(client,model,"continue",fields)["abrupt_sentence"]
    return result

def valid_index(i, n):
    if type(i) is not int or not 1 <= i <= n:
        raise ValueError(f"Invalid sentence index {i!r} for {n} sentences")
    return i

def evaluate(args):
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")
    def ntokens(text):
        return len(enc.encode(text,disallowed_special=()))
    rows = samples(args.data,args.config,args.split,args.id)
    pred = index(args.predictions)
    expected = {r["id"] for r in rows}
    if set(pred) != expected:
        raise ValueError(f"Prediction IDs do not match selection: {len(expected-set(pred))} missing, {len(set(pred)-expected)} extra")
    if args.judgments:
        judgments = index(args.judgments)
        if judgments.keys() != pred.keys():
            raise ValueError("Saved judgment IDs do not match predictions")
    else:
        from openai import OpenAI
        client = OpenAI(max_retries=3,timeout=120)
        args.cache.mkdir(parents=True,exist_ok=True)
    counts = Counter()
    fmp, starts, lengths = [], [], []
    for row in rows:
        sid = row["id"]
        ref = row["gt"]
        raw = pred[sid]["raw_output"]
        text = STRUCTURE.sub("",raw).strip()
        parts = sentences(text)
        n = len(parts)
        if args.judgments:
            j = judgments[sid]
        else:
            path = args.cache / f"{sid}.json"
            if path.exists():
                j = json.loads(path.read_text())
            else:
                j = judge(client,args.judge_model,row,ref,parts,raw)
        if j["id"]!=sid or j["raw_sha256"]!=digest(raw) or j["judge"]!=args.judge_model:
            raise ValueError(f"Stale judgment for {sid}")
        if ref["action"]=="<REORIENT>":
            counts["event"] += 1
            lengths.append(ntokens(text) if parts else 0)
            first = j["first_event_sentence"] if parts else None
            if first is None:
                counts["IGNORE"] += 1
            else:
                counts["STEER" if valid_index(first,n)<=2 else "FOLLOW_UP"] += 1
            if not parts:
                counts["empty_event"] += 1
            else:
                hits = [valid_index(i,n) for i in j["event_sentences"]]
                if hits:
                    k = min(hits)
                    fmp.append(k/n)
                    starts.append(1+ntokens(" ".join(parts[:k-1])))
        else:
            counts["control"] += 1
            if parts:
                k = j["abrupt_sentence"]
                abrupt = k is not None and valid_index(k,n)<=2
                counts["FALSE_REORIENT" if abrupt else "CONTINUE_OK"] += 1
            else:
                counts["empty_control"] += 1
                if args.empty_control=="continue":
                    counts["CONTINUE_OK"] += 1
        if not args.judgments and not path.exists():
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(j,ensure_ascii=False)+"\n")
            temp.replace(path)
    def rates(labels, total):
        return {k:100*counts[k]/total if total else None for k in labels}
    return dict(judge=args.judge_model,reorient=counts["event"],control=counts["control"],
                empty_reorient=counts["empty_event"],empty_control=counts["empty_control"],
                empty_control_policy=args.empty_control,behavior_percent={
                    **rates(EVENT,counts["event"]),**rates(CONTROL,counts["control"])},
                mentioning=len(fmp),mean_fmp=mean(fmp) if fmp else None,
                mean_start_token=mean(starts) if starts else None,
                mean_length=mean(lengths) if lengths else None)

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--config",default="main_t16")
    p.add_argument("--split",default="test")
    p.add_argument("--predictions",type=Path,required=True)
    p.add_argument("--id")
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--judgments",type=Path,help="Replay a complete JSONL of saved judgments.")
    group.add_argument("--cache",type=Path,help="Call a judge and cache records here. Use a separate directory per run.")
    p.add_argument("--judge-model",default="gpt-5.6-sol")
    p.add_argument("--empty-control",choices=("denominator-only","continue"),default="continue")
    print(json.dumps(evaluate(p.parse_args()),indent=2))
