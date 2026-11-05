import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from config import Cfg
from data import load_tokenizer
from train import breakdown, prf, threshold_scan

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
KEEP = (0, 1, 2, 3, 4, 5)


def build_texts(split, cap):
    path = Path("cache/baseline") / f"{split}.pt"
    if path.exists():
        return torch.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tk = load_tokenizer(Cfg())
    out = []
    for s in torch.load(f"cache/titan/{split}.pt"):
        if s["V"] > cap:
            continue
        keep = sorted((i for i in range(s["V"]) if int(s["kind"][i]) in KEEP), key=lambda i: int(s["ord"][i]))
        out.append(
            {
                "name": s["name"],
                "fixed": bool(s["fixed"]),
                "V": s["V"],
                "vid": keep,
                "ids": [s["tok"][i, : int(s["tlen"][i])].tolist() for i in keep],
                "scored": [bool(s["scored"][i]) for i in keep],
                "y": [int(s["y"][i]) for i in keep],
            }
        )
    flat = [x for o in out for x in o["ids"]]
    texts = []
    for c in range(0, len(flat), 20000):
        texts += tk.decode_batch(flat[c : c + 20000])
    k = 0
    for o in out:
        n = len(o["ids"])
        o["lines"] = [t.strip() for t in texts[k : k + n]]
        k += n
        del o["ids"]
    torch.save(out, path)
    return out


def encode(funcs, tok, line_cap):
    for f in funcs:
        f["tok"] = [x[:line_cap] for x in tok(f["lines"], add_special_tokens=False)["input_ids"]]


def windows(f, max_len, nl, whole):
    wins, ids, li, lines = [], [], [], []
    for k, t in enumerate(f["tok"]):
        t = t[: max_len - 1]
        if ids and len(ids) + len(t) + 1 > max_len:
            if whole:
                break
            wins.append((ids, li, lines))
            ids, li, lines = [], [], []
        li += [len(lines)] * len(t) + [-1]
        ids += t + [nl]
        lines.append(k)
    if ids:
        wins.append((ids, li, lines))
    return wins


def batch_of(items, cls, sep, pad, dev):
    T = max(len(x[0]) for x in items) + 2
    ids = torch.full((len(items), T), pad, dtype=torch.long)
    li = torch.full((len(items), T), -1, dtype=torch.long)
    mask = torch.zeros(len(items), T, dtype=torch.long)
    for b, (a, l, _) in enumerate(items):
        n = len(a)
        ids[b, 0], ids[b, 1 : n + 1], ids[b, n + 1] = cls, torch.tensor(a), sep
        li[b, 1 : n + 1] = torch.tensor(l)
        mask[b, : n + 2] = 1
    return ids.to(dev), mask.to(dev), li.to(dev)


# >>>>>>>>>>>>>>>>>>>>
# Line vector of the per-line classifier: the mean of the last-layer vectors h_t of the tokens of the line l,
#   r_l = (1 / n_l) sum_{t in l} h_t ,   logit_l = w . r_l + b ,
# n_l the number of tokens of the line (a line without tokens has r_l = 0). Loss on the scored lines of a window:
#   L = - mean_l [ c y_l log sigma(logit_l) + (1 - y_l) log(1 - sigma(logit_l)) ] ,   c = pos_weight.
# The score of a line for the pooled F1 is log sigma(logit_l); the threshold is chosen on the validation set as for the graph model.
# <<<<<<<<<<<<<<<<<<<<
def pool_lines(h, li, nl):
    B, T, D = h.shape
    ok = li >= 0
    idx = (torch.arange(B, device=h.device).unsqueeze(1) * nl + li.clamp_min(0))[ok]
    sums = torch.zeros(B * nl, D, device=h.device).index_add_(0, idx, h[ok].float())
    cnt = torch.zeros(B * nl, device=h.device).index_add_(0, idx, torch.ones(len(idx), device=h.device))
    return (sums / cnt.clamp_min(1.0).unsqueeze(1)).view(B, nl, D)


class LineModel(nn.Module):
    def __init__(self, path, ckpt):
        super().__init__()
        self.enc = AutoModel.from_pretrained(path, add_pooling_layer=False)
        if ckpt:
            self.enc.gradient_checkpointing_enable()
        self.head = nn.Linear(self.enc.config.hidden_size, 1)

    def forward(self, ids, mask, li):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        nl = int(li.max().item()) + 1 if (li >= 0).any() else 1
        return self.head(pool_lines(h, li, nl)).squeeze(-1)


class FuncModel(nn.Module):
    def __init__(self, path, ckpt):
        super().__init__()
        self.enc = AutoModel.from_pretrained(path, add_pooling_layer=False, attn_implementation="eager")
        if ckpt:
            self.enc.gradient_checkpointing_enable()
        D = self.enc.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(D, D), nn.Tanh(), nn.Dropout(0.1), nn.Linear(D, 2))

    def forward(self, ids, mask, attn=False):
        out = self.enc(input_ids=ids, attention_mask=mask, output_attentions=attn)
        return self.head(out.last_hidden_state[:, 0]), (out.attentions[-1] if attn else None)


def lr_at(step, total, warm, lr):
    if step < warm:
        return lr * (step + 1) / warm
    return lr * max(0.0, (total - step) / max(1, total - warm))


def raw_of(funcs, scores):
    a, y, gid, fixed, size, names = [], [], [], [], [], []
    for j, (f, sc) in enumerate(zip(funcs, scores)):
        order = sorted((k for k in range(len(f["vid"])) if f["scored"][k]), key=lambda k: f["vid"][k])
        a += [sc[k] for k in order]
        y += [f["y"][k] for k in order]
        gid += [j] * len(order)
        fixed.append(f["fixed"])
        size.append(f["V"])
        names.append(f["name"])
    return {"a": torch.tensor(a, dtype=torch.float32), "y": torch.tensor(y, dtype=torch.float), "gid": torch.tensor(gid), "fixed": torch.tensor(fixed), "size": torch.tensor(size), "names": names, "glog": None}


def report(raw, t=None):
    scan = threshold_scan(raw["a"], raw["y"]) if t is None else prf(raw["a"], raw["y"], t)
    res = {"graphs": len(raw["names"]), "lines": len(raw["a"]), "positives": int(raw["y"].sum()), "gamma": 0.0}
    res.update(scan)
    res["detail"] = breakdown(raw["a"], raw["y"], raw["gid"], raw["fixed"], raw["size"], scan["t"], raw["names"], None)
    return res


@torch.no_grad()
def score_line(model, funcs, args, dev, ids_cls):
    model.eval()
    cls, sep, pad, nl = ids_cls
    items = []
    for fi, f in enumerate(funcs):
        for w in windows(f, args.max_len - 2, nl, False):
            items.append((fi, w))
    out = [[-30.0] * len(f["vid"]) for f in funcs]
    order = sorted(range(len(items)), key=lambda i: len(items[i][1][0]))
    for c in range(0, len(order), args.eval_batch):
        chunk = [items[i] for i in order[c : c + args.eval_batch]]
        ids, mask, li = batch_of([w for _, w in chunk], cls, sep, pad, dev)
        with torch.autocast("cuda", dtype=torch.float16):
            logit = model(ids, mask, li)
        lp = F.logsigmoid(logit.float()).cpu()
        for b, (fi, (_, _, lines)) in enumerate(chunk):
            for k, line in enumerate(lines):
                out[fi][line] = float(lp[b, k])
    return out


@torch.no_grad()
def score_linevul(model, funcs, args, dev, ids_cls):
    model.eval()
    cls, sep, pad, nl = ids_cls
    res = {"p": [], "cls": [], "recv": []}
    for c in range(0, len(funcs), args.eval_batch):
        chunk = funcs[c : c + args.eval_batch]
        items = [(windows(f, args.max_len - 2, nl, True) or [([], [], [])])[0] for f in chunk]
        ids, mask, li = batch_of(items, cls, sep, pad, dev)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, att = model(ids, mask, attn=True)
        p = torch.softmax(logits.float(), -1)[:, 1].cpu()
        att = att.float()
        w_cls = att[:, :, 0, :].mean(1)
        w_recv = (att * mask[:, None, :, None].float()).sum(2).mean(1) / mask.sum(1, keepdim=True).float()
        for b, f in enumerate(chunk):
            n = len(f["vid"])
            sc_cls, sc_recv = [0.0] * n, [0.0] * n
            lines = items[b][2]
            for t_ in range(li.shape[1]):
                l = int(li[b, t_])
                if l >= 0:
                    sc_cls[lines[l]] += float(w_cls[b, t_])
                    sc_recv[lines[l]] += float(w_recv[b, t_])
            res["p"].append(float(p[b]))
            res["cls"].append(sc_cls)
            res["recv"].append(sc_recv)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="ext/models/unixcoder-base")
    ap.add_argument("--variant", default="line")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--eval_batch", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--line_cap", type=int, default=128)
    ap.add_argument("--pos_weight", type=float, default=4.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip_test", default="false")
    ap.add_argument("--ckpt", default="true")
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    run = Path("runs") / args.name
    run.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    nl = tok.encode("\n", add_special_tokens=False)[0]
    ids_cls = (tok.cls_token_id, tok.sep_token_id, tok.pad_token_id, nl)
    data = {sp: build_texts(sp, 256) for sp in ("train", "valid", "test")}
    if args.limit:
        data = {sp: v[: args.limit] for sp, v in data.items()}
    for sp in data:
        encode(data[sp], tok, args.line_cap)
    print({sp: len(v) for sp, v in data.items()}, flush=True)
    whole = args.variant == "linevul"
    Model = FuncModel if whole else LineModel
    model = Model(args.model, args.ckpt == "true").to(dev)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, variant {args.variant}, model {args.model}", flush=True)
    train_items = []
    for fi, f in enumerate(data["train"]):
        for w in windows(f, args.max_len - 2, nl, whole):
            train_items.append((fi, w))
    steps_per_epoch = math.ceil(len(train_items) / args.batch)
    total = int(steps_per_epoch * args.epochs)
    print(f"training windows {len(train_items)}, steps {total}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler()
    step, t0, losses = 0, time.time(), []
    pw = torch.tensor(args.pos_weight, device=dev)
    while step < total:
        order = list(range(len(train_items)))
        random.shuffle(order)
        for c in range(0, len(order), args.batch):
            if step >= total:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, max(1, int(0.06 * total)), args.lr)
            chunk = [train_items[i] for i in order[c : c + args.batch]]
            ids, mask, li = batch_of([w for _, w in chunk], *ids_cls[:3], dev)
            model.train()
            with torch.autocast("cuda", dtype=torch.float16):
                if whole:
                    logits, _ = model(ids, mask)
                    y = torch.tensor([0 if data["train"][fi]["fixed"] else 1 for fi, _ in chunk], device=dev)
                    loss = F.cross_entropy(logits.float(), y)
                else:
                    logit = model(ids, mask, li).float()
                    nlw = logit.shape[1]
                    lab = torch.zeros(len(chunk), nlw, device=dev)
                    msk = torch.zeros(len(chunk), nlw, device=dev)
                    for b, (fi, (_, _, lines)) in enumerate(chunk):
                        f = data["train"][fi]
                        for k, line in enumerate(lines):
                            if f["scored"][line]:
                                msk[b, k] = 1.0
                                lab[b, k] = float(f["y"][line])
                    nll = -(pw * lab * F.logsigmoid(logit) + (1.0 - lab) * F.logsigmoid(-logit))
                    loss = (nll * msk).sum() / msk.sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
            step += 1
            if step % 100 == 0:
                print(f"  step {step}/{total} loss {sum(losses[-100:]) / 100:.4f} lr {opt.param_groups[0]['lr']:.2e} {time.time() - t0:.0f}s", flush=True)
    mins = (time.time() - t0) / 60
    print(f"training done in {mins:.1f} min", flush=True)

    out = {"step": step, "variant": args.variant, "model": args.model, "train_minutes": mins}
    scored = {}
    for sp in ("valid", "test"):
        if sp == "test" and args.skip_test == "true":
            continue
        funcs = data[sp]
        if whole:
            r = score_linevul(model, funcs, args, dev, ids_cls)
            scored[sp] = r
        else:
            scored[sp] = {"line": score_line(model, funcs, args, dev, ids_cls)}
    if whole:
        variants = {}
        for sp in scored:
            r = scored[sp]
            variants[sp] = {
                "attention of <s>": [list(map(float, s)) for s in r["cls"]],
                "attention received": [list(map(float, s)) for s in r["recv"]],
                "p x attention of <s>": [[r["p"][j] * x for x in s] for j, s in enumerate(r["cls"])],
                "p x attention received": [[r["p"][j] * x for x in s] for j, s in enumerate(r["recv"])],
            }
        best, best_f1 = None, -1.0
        for name in variants["valid"]:
            rr = raw_of(data["valid"], variants["valid"][name])
            rr["a"] = torch.log(rr["a"].clamp_min(1e-12))
            f1 = threshold_scan(rr["a"], rr["y"])["f1"]
            print(f"LineVul scoring '{name}': valid F1 {f1:.4f}", flush=True)
            if f1 > best_f1:
                best, best_f1 = name, f1
        out["scoring"] = best
        pv = torch.tensor(scored["valid"]["p"])
        fx = torch.tensor([f["fixed"] for f in data["valid"]])
        out["function_level"] = {
            "auc_p_vulnerable": ((pv[~fx].unsqueeze(1) > pv[fx].unsqueeze(0)).float().mean() + 0.5 * (pv[~fx].unsqueeze(1) == pv[fx].unsqueeze(0)).float().mean()).item(),
            "accuracy_at_0.5": (((pv > 0.5) == ~fx).float().mean()).item(),
        }
        per_split = {sp: variants[sp][best] for sp in variants}
    else:
        per_split = {sp: scored[sp]["line"] for sp in scored}
    t_valid = None
    for sp in per_split:
        raw = raw_of(data[sp], per_split[sp])
        if whole:
            raw["a"] = torch.log(raw["a"].clamp_min(1e-12))
        res = report(raw, t_valid)
        if sp == "valid":
            t_valid = res["t"]
            print(f"FULL valid set ({res['graphs']} graphs): F1 {res['f1']:.4f}  precision {res['precision']:.3f}  recall {res['recall']:.3f}", flush=True)
        else:
            print(f"test: F1 {res['f1']:.4f}  precision {res['precision']:.3f}  recall {res['recall']:.3f}", flush=True)
        torch.save(raw, run / f"{sp}_scores.pt")
        out[sp] = res
    (run / "results.json").write_text(json.dumps(out, indent=1))
    torch.save(model.state_dict(), run / "last.pt")


if __name__ == "__main__":
    main()
