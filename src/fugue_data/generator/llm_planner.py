"""The form planner as a decision model: a small LLM (Qwen3-4B, LoRA) that reads
the state of the piece (key areas so far, the current area, the elements in
it, what the music sounds like) and writes the next decision (decisions.py).

    # imitation: Bach's trajectories (labelled fugues, train split)
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -m fugue_data.generator.llm_planner train
    # held-out decisions (validation split)
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -m fugue_data.generator.llm_planner eval

Qwen3 has a thinking mode. Imitation has no reasoning to imitate, so training
targets carry an empty <think></think> block; the slot is there for later
training from the owner's preferences (RL), where the model may learn to use it.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from .decisions import Timeline, fmt, load_trajectories, parse, replay

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "data" / "models" / "llm" / "Qwen3-4B"
OUT = ROOT / "data" / "models" / "planner_llm_v1"

SYSTEM = """You plan Bach-style fugues one decision at a time. A fugue is a series of key areas; each area holds entries of the subject, episodes, cadences and pedals. Reply with exactly one decision line:
LENGTH <bars> | AREA <key numeral> | ENTRY v=<voice> kind=subject|answer|inverted|stretto [d=<beats> iv=<interval>] | EPISODE bars=<n> seq=yes|no rest=<voice>|none | CADENCE PAC|IAC|HC | PEDAL tonic|dominant bars=<n> | CODA bars=<n>
Voices are numbered from the top (v1 = highest). An answer is the subject at the area's fifth (a tonicization, not a new area). A stretto overlaps the previous entry, d beats after it, at interval iv semitones. AREA starts a new key area; the coda follows a final entry in the home key."""


def messages(state: str):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": state}]


def load_tok_model(adapter: Path | None = None, dev="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).to(dev)
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return tok, model


def encode_example(tok, state: str, target: str, max_len=1536):
    prompt = tok.apply_chat_template(messages(state), tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    full = prompt + target + "<|im_end|>\n"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if len(f_ids) > max_len:
        return None
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return f_ids, labels


def dataset(split):
    trs = load_trajectories(split)
    ex = []
    for t in trs:
        pairs, _, _ = replay(t)
        for s, d in pairs:
            ex.append((t["piece_id"], s, d))
    return ex


def train(args):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    random.seed(0)
    dev = "cuda"
    tok, model = load_tok_model(None, dev)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    tr = dataset("train")
    va = dataset("validation")
    enc_tr = [e for e in (encode_example(tok, s, d) for _, s, d in tr) if e]
    enc_va = [e for e in (encode_example(tok, s, d) for _, s, d in va) if e]
    print(f"train {len(enc_tr)} decisions, validation {len(enc_va)}; "
          f"max len {max(len(e[0]) for e in enc_tr)}", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(enc_tr) / args.batch)
    total = steps_per_epoch * args.epochs
    sched = lambda s: args.lr * min(1.0, s / 30) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / total)))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = (out_dir / "train.log.jsonl").open("w")

    def batch_tensors(items):
        L = max(len(x[0]) for x in items)
        ids = torch.full((len(items), L), tok.pad_token_id, dtype=torch.long)
        lab = torch.full((len(items), L), -100, dtype=torch.long)
        att = torch.zeros((len(items), L), dtype=torch.long)
        for i, (a, b) in enumerate(items):
            ids[i, :len(a)] = torch.tensor(a)
            lab[i, :len(b)] = torch.tensor(b)
            att[i, :len(a)] = 1
        return ids.to(dev), lab.to(dev), att.to(dev)

    inner = model.base_model.model           # the CausalLM under the LoRA wrapper
    import torch.nn.functional as F

    def lm_loss(ids, lab, att):
        """Cross-entropy on the target tokens only: the head runs on those
        positions, not on all ~1k x 151k logits."""
        h = inner.model(input_ids=ids, attention_mask=att).last_hidden_state
        tgt = lab[:, 1:]
        sel = tgt != -100
        logits = inner.lm_head(h[:, :-1][sel]).float()
        return F.cross_entropy(logits, tgt[sel]), int(sel.sum())

    @torch.no_grad()
    def val_loss():
        model.eval()
        tot = n = 0.0
        for i in range(0, len(enc_va), 8):
            ids, lab, att = batch_tensors(enc_va[i:i + 8])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, k = lm_loss(ids, lab, att)
            tot += float(loss) * k
            n += k
        model.train()
        return tot / max(1, n)

    step, t0, best = 0, time.time(), float("inf")
    v = val_loss()
    print(json.dumps({"step": 0, "val_loss": round(v, 4)}), flush=True)
    model.train()
    for ep in range(args.epochs):
        order = list(range(len(enc_tr)))
        random.shuffle(order)
        # length-bucketed batches: less padding
        chunks = [order[i:i + args.batch * 16] for i in range(0, len(order), args.batch * 16)]
        batches = []
        for c in chunks:
            c = sorted(c, key=lambda j: len(enc_tr[j][0]))
            batches += [c[i:i + args.batch] for i in range(0, len(c), args.batch)]
        random.shuffle(batches)
        for b in batches:
            ids, lab, att = batch_tensors([enc_tr[j] for j in b])
            for g in opt.param_groups:
                g["lr"] = sched(step)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = lm_loss(ids, lab, att)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                rec = {"step": step, "epoch": ep, "loss": round(float(loss), 4), "lr": sched(step),
                       "t": round(time.time() - t0)}
                log.write(json.dumps(rec) + "\n"); log.flush()
                print(json.dumps(rec), flush=True)
            if step % args.eval_every == 0 or step == total:
                v = val_loss()
                rec = {"step": step, "val_loss": round(v, 4), "t": round(time.time() - t0)}
                log.write(json.dumps(rec) + "\n"); log.flush()
                print(json.dumps(rec), flush=True)
                if v < best:
                    best = v
                    model.save_pretrained(out_dir)
                    (out_dir / "best.json").write_text(json.dumps(rec))
    print("done; best val loss", best, flush=True)


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
class LLMPolicy:
    """decide(timeline, heard) -> decision dict, legal for the timeline."""

    def __init__(self, adapter: Path = OUT, dev="cuda", temperature=0.8, top_p=0.95, seed=0):
        self.tok, self.model = load_tok_model(adapter, dev)
        self.model.eval()
        self.dev, self.temperature, self.top_p = dev, temperature, top_p
        self.gen = torch.Generator(device=dev)
        self.seed(seed)
        self.log = []

    def seed(self, s):
        torch.manual_seed(s)
        self.gen.manual_seed(s)

    @torch.no_grad()
    def propose(self, state: str, n: int = 4) -> list[str]:
        prompt = self.tok.apply_chat_template(messages(state), tokenize=False, add_generation_prompt=True,
                                              enable_thinking=False)
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.dev)
        out = self.model.generate(**ids, max_new_tokens=24, do_sample=True, temperature=self.temperature,
                                  top_p=self.top_p, num_return_sequences=n,
                                  pad_token_id=self.tok.pad_token_id)
        L = ids["input_ids"].shape[1]
        return [self.tok.decode(o[L:], skip_special_tokens=True).strip() for o in out]

    def decide(self, tl: Timeline, heard: str | None = None, stretto_ok=True, fallback=None) -> dict:
        state = tl.state_text(heard)
        tried = []
        for n in (1, 4, 4):
            for line in self.propose(state, n):
                d = parse(line.split("</think>")[-1].strip())
                tried.append(line)
                if d is not None and tl.legal(d, stretto_ok) is None:
                    self.log.append({"state": state, "decision": fmt(d), "tried": len(tried)})
                    return d
        d = fallback(tl) if fallback else None
        self.log.append({"state": state, "decision": fmt(d) if d else None, "tried": tried, "fallback": True})
        return d


@torch.no_grad()
def evaluate(adapter: Path = OUT, split="validation", n_max=None):
    """Greedy next-decision accuracy on Bach's held-out trajectories: exact line,
    the operation (ENTRY / EPISODE / AREA ...), and for AREA the key."""
    tok, model = load_tok_model(adapter)
    model.eval()
    ex = dataset(split)[:n_max]
    ok = op_ok = 0
    per_op = {}
    for pid, s, d in ex:
        prompt = tok.apply_chat_template(messages(s), tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        out = model.generate(**ids, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id)
        pred = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        op = d.split()[0]
        po = pred.split()[0] if pred else ""
        r = per_op.setdefault(op, [0, 0, 0])
        r[0] += 1
        r[1] += pred == d
        r[2] += po == op
        ok += pred == d
        op_ok += po == op
    res = {"n": len(ex), "exact": ok / len(ex), "op": op_ok / len(ex),
           "per_op": {k: {"n": v[0], "exact": round(v[1] / v[0], 3), "op": round(v[2] / v[0], 3)} for k, v in per_op.items()}}
    print(json.dumps(res, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "data"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--out", default=str(OUT), help="adapter directory (train: written; eval: read)")
    args = ap.parse_args(argv)
    if args.cmd == "train":
        train(args)
    elif args.cmd == "eval":
        evaluate(Path(args.out))
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(BASE)
        tr = dataset("train")
        lens = [len(encode_example(tok, s, d, 10 ** 6)[0]) for _, s, d in tr]
        print(len(tr), "train decisions; tokens per example: median", int(np.median(lens)), "max", max(lens))
        print(tok.apply_chat_template(messages(tr[40][1]), tokenize=False, add_generation_prompt=True,
                                      enable_thinking=False) + tr[40][2])


if __name__ == "__main__":
    main()
