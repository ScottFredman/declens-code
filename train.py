import csv
import json
import math
import random
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from config import from_dict, parse
from data import Table, add_align, add_edges, build_vocab, collate, delete_vertices, fetch_model, load_llm, make_batches, make_remap, to_device, union_sample, used_ids
from model import MC, Ensemble, Model, hop_dist, log_scores, tanh2_loss


# >>>>>>>>>>>>>>>>>>>>
# Threshold on |Delta| (S = tanh^2(Delta) is even in Delta, so the sign carries nothing).
# A line is marked when |Delta| >= t. Over all scored lines of the set:
#   TP(t) = #marked & y=1,  FP(t) = #marked & y=0,  FN(t) = #not marked & y=1,
#   precision = TP / (TP + FP),  recall = TP / (TP + FN),  F1 = 2 TP / (2 TP + FP + FN).
# threshold_scan sorts |Delta| in descending order, so that marking the first k lines gives
# TP, FP as cumulative sums; F1 is evaluated at the end of every group of equal scores and the
# best t is returned. prf evaluates one given t.
# <<<<<<<<<<<<<<<<<<<<
def threshold_scan(a, y):
    order = torch.argsort(a, descending=True)
    a, y = a[order], y[order]
    tp = torch.cumsum(y, 0)
    fp = torch.cumsum(1.0 - y, 0)
    fn = y.sum() - tp
    f1 = 2 * tp / (2 * tp + fp + fn).clamp_min(1.0)
    last = torch.ones_like(a, dtype=torch.bool)
    last[:-1] = a[:-1] != a[1:]
    f1 = torch.where(last, f1, torch.zeros_like(f1))
    i = int(torch.argmax(f1))
    return {
        "t": a[i].item(),
        "f1": f1[i].item(),
        "precision": (tp[i] / (tp[i] + fp[i]).clamp_min(1.0)).item(),
        "recall": (tp[i] / y.sum().clamp_min(1.0)).item(),
    }


def prf(a, y, t):
    mark = a >= t
    pos = y > 0.5
    tp = (mark & pos).sum().item()
    fp = (mark & ~pos).sum().item()
    fn = (~mark & pos).sum().item()
    return {
        "t": t,
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
    }


def twins(samples, idxs):
    pos = {}
    for j, i in enumerate(idxs):
        pos.setdefault(samples[i]["name"].rsplit(":", 1)[0], {})[samples[i]["fixed"]] = j
    return torch.tensor([[d[False], d[True]] for d in pos.values() if len(d) == 2], dtype=torch.long).reshape(-1, 2)


def epoch_pool(train, cfg, rng):
    if cfg.big_keep >= 1.0:
        return train
    keep, out = {}, []
    for s in train:
        if s["V"] <= cfg.small_v:
            out.append(s)
            continue
        k = s["name"].rsplit(":", 1)[0] if cfg.pair_w > 0 else id(s)
        if k not in keep:
            keep[k] = rng.random() < cfg.big_keep
        if keep[k]:
            out.append(s)
    return out


def edge_loss(model, batch, cfg):
    B, V = batch["vmask"].shape
    lab = torch.zeros(B, V, V, dtype=torch.long, device=batch["vmask"].device)
    keep = batch["ekind"] <= 2
    lab[batch["eb"][keep], batch["src"][keep], batch["dst"][keep]] = batch["ekind"][keep] + 1
    real = batch["vmask"].unsqueeze(2) & batch["vmask"].unsqueeze(1) & ~torch.eye(V, dtype=torch.bool, device=lab.device)
    logits = model.edge_head(model.last_pair.float())[real]
    w = torch.tensor([1.0, cfg.edge_cw, cfg.edge_cw, cfg.edge_cw], device=lab.device)
    return F.cross_entropy(logits, lab[real], weight=w)


def dist_loss(model, batch, cfg):
    B, V = batch["vmask"].shape
    adj = torch.zeros(B, V, V, device=batch["vmask"].device)
    keep = batch["ekind"] <= 2
    adj[batch["eb"][keep], batch["src"][keep], batch["dst"][keep]] = 1.0
    lab = hop_dist(adj, cfg.dist_k)
    real = batch["vmask"].unsqueeze(2) & batch["vmask"].unsqueeze(1) & ~torch.eye(V, dtype=torch.bool, device=lab.device)
    logits = model.dist_head(model.last_pair.float())[real]
    return F.cross_entropy(logits, lab[real])


# >>>>>>>>>>>>>>>>>>>>
# Twin separation (twin_sep = c > 0). For a pair of twins let h_v be the unit-RMS last-layer vector of the line v and v' its partner in the other version (add_align),
# d_v = mean_p (h_v - h_v')^2 . The lines of the fix region (y = 1 in the vulnerable graph) get the inverse-square repulsion of the energy
#   L_rep = mean_{v in region} 1 / (d_v + eps) ,
# which is large when the two copies of one line have the same vector and falls to 1/(d + eps) when they are apart (eps = sep_eps keeps it below 1/eps); the other matched
# lines are kept together,  L_att = mean_{v not in region} d_v .  The loss is  c (L_rep + L_att)  and asks the encoder to react to the fix where the label changes.
# <<<<<<<<<<<<<<<<<<<<
def sep_loss(model, batch, graphs, tw, cfg):
    h = model.last_hv
    rep, att = [], []
    for jb, ja in tw.tolist():
        gb = graphs[jb]
        if "align" not in gb:
            continue
        al = gb["align"].to(h.device)
        i = (al >= 0).nonzero().squeeze(-1)
        if len(i) == 0:
            continue
        d2 = (h[jb, i] - h[ja, al[i]]).pow(2).mean(-1)
        reg = batch["y"][jb, i] > 0.5
        rep.append(1.0 / (d2[reg] + cfg.sep_eps))
        att.append(d2[~reg])
    r = torch.cat(rep).mean() if rep and sum(len(x) for x in rep) else h.new_zeros(())
    a_ = torch.cat(att).mean() if att and sum(len(x) for x in att) else h.new_zeros(())
    return r + a_


# >>>>>>>>>>>>>>>>>>>>
# Soft F1 (f1_w > 0). The metric is one F1 over all scored lines, so a batch-level surrogate is added to the line loss. With S_v = tanh^2(Delta_v) as the soft decision of
# the line v, y_v the label and the sums over the scored lines of the batch,
#   TP = sum S_v y_v ,   FP = sum S_v (1 - y_v) ,   FN = sum (1 - S_v) y_v ,   L_F1 = 1 - 2 TP / (2 TP + FP + FN) ,
# which is 0 when every positive has S = 1 and every negative S = 0, and has the same count structure as the pooled F1 of the evaluation.
# <<<<<<<<<<<<<<<<<<<<
def soft_f1_loss(delta, y, scored):
    s = torch.exp(log_scores(delta, None)[0])
    m = scored.float()
    tp = (s * y * m).sum()
    fp = (s * (1.0 - y) * m).sum()
    fn = ((1.0 - s) * y * m).sum()
    return 1.0 - 2.0 * tp / (2.0 * tp + fp + fn + 1e-6)


def forward(model, batch, passes, cfg):
    if model.cfg.graph_w > 0:
        return model(batch, passes, graph=True)
    return model(batch, passes), None


def breakdown(a, y, gid, fixed, size, t, names, glog=None):
    line_fixed = fixed[gid]
    line_size = size[gid]
    mark = a >= t
    before = ~line_fixed
    gmax = torch.zeros(len(fixed)).scatter_reduce(0, gid, a, "amax", include_self=False)
    pos, neg = gmax[~fixed], gmax[fixed]
    auc = ((pos.unsqueeze(1) > neg.unsqueeze(0)).float().mean() + 0.5 * (pos.unsqueeze(1) == neg.unsqueeze(0)).float().mean()).item()
    out = {
        "before_graphs": prf(a[before], y[before], t),
        "marked_share_before": mark[before].float().mean().item(),
        "marked_share_after": mark[line_fixed].float().mean().item(),
        "graph_auc_max": auc,
        "by_size": {},
    }
    twin = {}
    for j, nm in enumerate(names):
        twin.setdefault(nm.rsplit(":", 1)[0], {})[bool(fixed[j])] = j
    both = [(d[False], d[True]) for d in twin.values() if len(d) == 2]
    if both:
        pb, pa = torch.tensor([p[0] for p in both]), torch.tensor([p[1] for p in both])
        out["pairs"] = len(both)
        out["pair_acc_max"] = ((gmax[pb] > gmax[pa]).float().mean() + 0.5 * (gmax[pb] == gmax[pa]).float().mean()).item()
        if glog is not None:
            out["pair_acc_g"] = (glog[pb] > glog[pa]).float().mean().item()
    if glog is not None:
        out["graph_auc_g"] = ((glog[~fixed].unsqueeze(1) > glog[fixed].unsqueeze(0)).float().mean() + 0.5 * (glog[~fixed].unsqueeze(1) == glog[fixed].unsqueeze(0)).float().mean()).item()
    for lo, hi in ((0, 48), (48, 96), (96, 160), (160, 10**6)):
        sel = (line_size > lo) & (line_size <= hi)
        if sel.any():
            out["by_size"][f"{lo}-{hi}"] = dict(prf(a[sel], y[sel], t), lines=int(sel.sum()))
    return out


def auc_binary(s, y):
    order = torch.argsort(s)
    ranks = torch.empty(len(s), dtype=torch.double)
    ranks[order] = torch.arange(1, len(s) + 1, dtype=torch.double)
    pos = y > 0.5
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return ((ranks[pos].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0)).item()


@torch.no_grad()
def run_eval(model, samples, cfg, dev, w, table, remap=None, t=None, gamma=None, detail=False, beta=None):
    model.eval()
    base, gate_lp, labels, gids, glog, fixed, sizes, names, total, n = [], [], [], [], [], [], [], [], 0.0, 0
    base_r = []
    hub_s, hub_y = [], []
    cwe_p, cwe_y = [], []
    for idxs in make_batches(samples, cfg, False):
        batch = to_device(collate([samples[i] for i in idxs], table, remap), dev)
        delta, g = forward(model, batch, cfg.n_passes, cfg)
        total += tanh2_loss(delta, batch["y"], batch["scored"], w, cfg.line_loss, g, batch["vuln"], cfg.graph_w, None, 0.0, model.cfg.gate).item() * len(idxs)
        sel = batch["scored"]
        B, V = sel.shape
        if getattr(model, "last_cwe", None) is not None and (batch["cwe"] >= 0).any():
            lab = batch["cwe"] >= 0
            cwe_p.append(model.last_cwe.float()[lab].argmax(1).cpu())
            cwe_y.append(batch["cwe"][lab].cpu())
        if hasattr(model, "last_hub") and batch["ishub"].any():
            hub_s.append(model.last_hub.float()[batch["ishub"]].cpu())
            hub_y.append(batch["hub"][batch["ishub"]].cpu())
        base.append(log_scores(delta, None)[0][sel].cpu())
        if cfg.region_w > 0:
            base_r.append(log_scores(model.last_region, None)[0][sel].cpu())
        if g is not None:
            gate_lp.append(F.logsigmoid(g.float()).unsqueeze(1).expand(B, V)[sel].cpu())
            glog.append(g.float().cpu())
        labels.append(batch["y"][sel].cpu())
        gids.append((torch.arange(B, device=sel.device).unsqueeze(1).expand(B, V)[sel] + n).cpu())
        fixed += [samples[i]["fixed"] for i in idxs]
        sizes += [samples[i]["V"] for i in idxs]
        names += [samples[i]["name"] for i in idxs]
        n += len(idxs)
    a0, y = torch.cat(base), torch.cat(labels)
    lp = torch.cat(gate_lp) if gate_lp else torch.zeros_like(a0)
    res = {"loss": total / max(1, n), "lines": len(a0), "positives": int(y.sum().item()), "graphs": n}
    ar = torch.cat(base_r) if base_r else torch.zeros_like(a0)
    if base_r:
        res["region_only_f1"] = threshold_scan(ar, y)["f1"]
    if gamma is None:
        cands = ([1.0] if model.cfg.gate else [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]) if gate_lp else [0.0]
        betas = [0.0, 0.25, 0.5, 1.0, 2.0] if base_r and beta is None else [0.0 if beta is None else beta]
        (scan, gamma), beta = max((((threshold_scan(a0 + gm * lp + bt * ar, y), gm), bt) for gm in cands for bt in betas), key=lambda r: r[0][0]["f1"])
    else:
        beta = 0.0 if beta is None else beta
        scan = threshold_scan(a0 + gamma * lp + beta * ar, y) if t is None else prf(a0 + gamma * lp + beta * ar, y, t)
    res.update(scan)
    res["gamma"] = gamma
    res["beta"] = beta
    a0 = a0 + beta * ar
    if hub_s:
        hs, hy = torch.cat(hub_s), torch.cat(hub_y)
        res["hub_auc"] = auc_binary(hs, hy)
        res["hub_positive_share"] = hy.mean().item()
    if cwe_y:
        cp, cy = torch.cat(cwe_p), torch.cat(cwe_y)
        res["cwe_acc"] = (cp == cy).float().mean().item()
        res["cwe_majority"] = torch.bincount(cy).max().item() / len(cy)
    if detail:
        res["detail"] = breakdown(a0 + gamma * lp, y, torch.cat(gids), torch.tensor(fixed), torch.tensor(sizes), res["t"], names, torch.cat(glog) if glog else None)
        res["_raw"] = {"a": a0 + gamma * lp, "y": y, "gid": torch.cat(gids), "fixed": torch.tensor(fixed), "size": torch.tensor(sizes), "names": names, "glog": torch.cat(glog) if glog else None}
    return res


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.n = 0
        self.shadow = [p.detach().clone() for p in model.parameters()]

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1.0 + self.n) / (10.0 + self.n))
        torch._foreach_mul_(self.shadow, d)
        torch._foreach_add_(self.shadow, [p.detach() for p in model.parameters()], alpha=1.0 - d)

    @contextmanager
    def applied(self, model, shadow=None):
        params = list(model.parameters())
        backup = [p.detach().clone() for p in params]
        with torch.no_grad():
            for p, s in zip(params, shadow or self.shadow):
                p.copy_(s)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, b in zip(params, backup):
                    p.copy_(b)


def load_member(path, table, meta, dev, amp):
    state = torch.load(path, map_location="cpu")
    mcfg = from_dict(state["cfg"])
    mcfg.amp = amp
    kept = state.get("vocab")
    model = Model(mcfg, table.shape[1], meta["rho"], 0 if kept is None else len(kept), state.get("sigma", 1.0)).to(dev)
    model.load_state_dict(state["model"])
    return model.eval(), (None if kept is None else make_remap(kept, table.shape[0])), state["step"]


def lr_at(step, p, cfg):
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    return cfg.lr * (cfg.lr_floor + (1.0 - cfg.lr_floor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p))))


def sample_of(samples, n, seed=1234):
    if not n or n >= len(samples):
        return samples
    return random.Random(seed).sample(samples, n)


def save_ckpt(path, model, cfg, meta, res, step, vocab=None, sigma=1.0):
    torch.save(
        {"cfg": asdict(cfg), "model": model.state_dict(), "threshold": res["t"], "thr_log": True, "gamma": res.get("gamma", 0.0), "val": res, "step": step, "meta": meta, "vocab": vocab, "sigma": sigma},
        path,
    )


@torch.no_grad()
def neg_scores(model, samples, cfg, dev, table, remap):
    model.eval()
    out = []
    for idxs in make_batches(samples, cfg, False):
        batch = to_device(collate([samples[i] for i in idxs], table, remap), dev)
        delta, _ = forward(model, batch, cfg.n_passes, cfg)
        out.append(log_scores(delta, None)[0][batch["scored"]].cpu())
    return torch.cat(out)


def marked_share(a, t):
    return {"lines": len(a), "marked_share": (a >= t).float().mean().item()}


def finish(model, cfg, dev, w, table, remap, cache, run, step):
    valid = sample_of([add_edges(s, cfg.edge_extra) for s in torch.load(Path(cfg.valid_cache) if cfg.valid_cache else cache / "valid.pt") if s["V"] <= cfg.eval_cap], cfg.final_n)
    val = run_eval(model, valid, cfg, dev, w, table, remap, detail=True)
    raw = val.pop("_raw")
    torch.save(raw, run / "valid_scores.pt")
    out = {"step": step, "n_passes": cfg.n_passes, "valid": val}
    print("valid", json.dumps(val), flush=True)
    print(f"FULL valid set ({val['graphs']} graphs): F1 {val['f1']:.4f}  precision {val['precision']:.3f}  recall {val['recall']:.3f}", flush=True)
    if cfg.neg_eval:
        a = neg_scores(model, torch.load(cache / f"{cfg.neg_eval}.pt"), cfg, dev, table, remap)
        torch.save(a, run / "neg_scores.pt")
        out["neg_eval"] = marked_share(a, val["t"])
        pos = raw["a"][raw["y"] > 0.5]
        thr = {str(r): torch.quantile(a.double(), 1.0 - r).item() for r in (0.05, 0.1, 0.2, 0.3)}
        out["neg_eval"]["alarm_thresholds"] = thr
        out["neg_eval"]["recall_at_alarm"] = {k: (pos >= t).float().mean().item() for k, t in thr.items()}
        val["alarm_thresholds"] = thr
        print("neg_eval", json.dumps(out["neg_eval"]), flush=True)
    if not cfg.skip_test:
        test = sample_of([add_edges(s, cfg.edge_extra) for s in torch.load(cache / "test.pt") if s["V"] <= cfg.eval_cap], cfg.final_n)
        out["test"] = run_eval(model, test, cfg, dev, w, table, remap, t=val["t"], gamma=val["gamma"], beta=val.get("beta"), detail=True)
        torch.save(out["test"].pop("_raw"), run / "test_scores.pt")
        print("test", json.dumps(out["test"]), flush=True)
    (run / "results.json").write_text(json.dumps(out, indent=1))
    return val


def main():
    cfg = parse()
    if cfg.hf:
        path = fetch_model(cfg.hf_repo, cfg.hf_file)
        if cfg.eval_only:
            cfg.ckpt = path
        else:
            cfg.init = path
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.amp = cfg.amp and dev.type == "cuda"
    cache = Path(cfg.cache)
    meta = json.loads((cache / "meta.json").read_text())
    w = cfg.pos_weight if cfg.pos_weight > 0 else meta["pos_weight"]
    run = Path(cfg.runs) / cfg.name
    run.mkdir(parents=True, exist_ok=True)
    _, table = load_llm(cfg)

    if cfg.eval_only:
        lists = [torch.load(cache / "valid.pt"), torch.load(cache / "test.pt")]
        if cfg.neg_eval:
            lists.append(torch.load(cache / f"{cfg.neg_eval}.pt"))
        table = Table(table, used_ids(lists, table.shape[0]), cfg.rand_table)
        if cfg.neg_only:
            state = torch.load(cfg.ckpt, map_location="cpu")
            model, remap, _ = load_member(cfg.ckpt, table, meta, dev, cfg.amp)
            a = neg_scores(model, torch.load(cache / f"{cfg.neg_eval}.pt"), cfg, dev, table, remap)
            torch.save(a, run / "neg_scores.pt")
            print(cfg.ckpt, "threshold log S", round(state["threshold"], 3), json.dumps(marked_share(a, state["threshold"])), flush=True)
            return
        members = [load_member(p, table, meta, dev, cfg.amp) for p in cfg.ckpt.split(",")]
        if cfg.mc > 0:
            members = [(MC(m, cfg.mc), r, st) for m, r, st in members]
        if len(members) == 1:
            model, remap, step = members[0]
        else:
            assert all(r is None for _, r, _ in members)
            model, remap, step = Ensemble([m for m, _, _ in members]), None, 0
        val = finish(model, cfg, dev, w, table, remap, cache, run, step)
        if len(members) > 1:
            (run / "ensemble.json").write_text(json.dumps({"ckpts": cfg.ckpt.split(","), "threshold": val["t"], "n_passes": cfg.n_passes}))
        return

    train = [add_edges(s, cfg.edge_extra) for s in torch.load(Path(cfg.train_cache) if cfg.train_cache else cache / "train.pt") if s["V"] <= cfg.train_cap]
    if cfg.train_frac < 1.0:
        keys = sorted({s["name"].rsplit(":", 1)[0] for s in train})
        random.Random(7).shuffle(keys)
        chosen = set(keys[: int(len(keys) * cfg.train_frac)])
        train = [s for s in train if s["name"].rsplit(":", 1)[0] in chosen]
    if cfg.twin_sep > 0:
        add_align(train)
    taken = {s["name"].rsplit(":", 1)[0] for s in train}
    for spec in filter(None, cfg.use_extra.split(",")):
        part, *opt = spec.split(":")
        cap = int(opt[0]) if opt and opt[0] else cfg.extra_cap
        until = float(opt[1]) if len(opt) > 1 else cfg.extra_until
        more = [s for s in torch.load(cache / f"{part}.pt") if s["V"] <= cfg.train_cap and s["name"].rsplit(":", 1)[0] not in taken]
        if cap and len(more) > cap:
            by = {}
            for s in more:
                by.setdefault(s["name"].rsplit(":", 1)[0], []).append(s)
            keys = sorted(by)
            random.Random(11).shuffle(keys)
            more, count = [], 0
            for k in keys:
                if count >= cap:
                    break
                more += by[k]
                count += len(by[k])
        taken |= {s["name"].rsplit(":", 1)[0] for s in more}
        for s in more:
            s["until"] = until
        print(f"extra {part}: {len(more)} graphs, used until p {until}", flush=True)
        train += more
    if cfg.safe_n > 0:
        safe = [s for s in torch.load(cache / "safe.pt") if s["V"] <= cfg.train_cap]
        train += random.Random(3).sample(safe, min(cfg.safe_n, len(safe)))
    valid = [add_edges(s, cfg.edge_extra) for s in torch.load(Path(cfg.valid_cache) if cfg.valid_cache else cache / "valid.pt") if s["V"] <= cfg.eval_cap]
    if cfg.overfit:
        train = [s for s in train if s["y"].sum() > 0][: cfg.overfit]
        valid = train
    valid_sub = sample_of(valid, cfg.eval_n)

    kept, remap, sigma = None, None, 1.0
    if cfg.tok_min_count > 0:
        kept = build_vocab(train, table.shape[0], cfg.tok_min_count)
        remap = make_remap(kept, table.shape[0])
        sigma = table[:50000].float().std().item()
    lists = [train, torch.load(cache / "valid.pt"), torch.load(cache / "test.pt")]
    if cfg.neg_eval:
        lists.append(torch.load(cache / f"{cfg.neg_eval}.pt"))
    table = Table(table, used_ids(lists, table.shape[0]), cfg.rand_table)
    print(f"token table: {len(table.rows)} used rows", flush=True)
    model = Model(cfg, table.shape[1], meta["rho"], 0 if kept is None else len(kept), sigma).to(dev)
    if cfg.init:
        own = model.state_dict()
        src = torch.load(cfg.init, map_location="cpu")["model"]
        take = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(take, strict=False)
        print(f"init from {cfg.init}: {len(take)} of {len(own)} tensors loaded, {len(src) - len(take)} left out", flush=True)
    ema = EMA(model, cfg.ema)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params {n_params / 1e6:.2f}M, device {dev}, amp {cfg.amp}, train graphs {len(train)}, valid graphs {len(valid)} (subset {len(valid_sub)}), w {w:.2f}", flush=True)
    (run / "config.json").write_text(json.dumps(asdict(cfg), indent=1))

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)
    if cfg.bench:
        for lo, hi, nb in ((30, 60, 12), (90, 120, 4), (180, 256, 1)):
            group = [s for s in train if lo <= s["V"] <= hi][: nb * 10]
            batches = [group[i : i + nb] for i in range(0, len(group) - nb + 1, nb)][:8]
            for rep in range(2):
                torch.cuda.synchronize()
                t0 = time.time()
                for b in batches:
                    batch = to_device(collate(b, table, remap), dev)
                    delta, g = forward(model, batch, (cfg.pass_min + cfg.n_passes) // 2 + 1, cfg)
                    loss = tanh2_loss(delta, batch["y"], batch["scored"], w, cfg.line_loss, g, batch["vuln"], cfg.graph_w, None, 0.0, cfg.gate)
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                torch.cuda.synchronize()
            print(f"bench V {lo}-{hi} B {nb}: {(time.time() - t0) / len(batches):.3f} s/step, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, params {n_params / 1e6:.2f}M", flush=True)
        return
    dgen = torch.Generator()
    removed = []
    dlosses = []
    if cfg.del_max > 0:
        print(f"deleting a random share U(0, {cfg.del_max}) of the vertices of every graph (any label) together with their edges, new random draw (seed + epoch) every epoch", flush=True)
    total = cfg.steps or cfg.epochs * len(make_batches(train, cfg, False))
    budget = cfg.budget_min * 60.0
    log = csv.writer(open(run / "log.csv", "w", newline=""))
    log.writerow(["minutes", "step", "progress", "lr", "train_loss", "val_loss", "val_f1", "val_t", "val_precision", "val_recall", "gpu_gb"])
    best, best_shadow, best_step = -1.0, None, 0
    step, next_eval, skipped, done = 0, cfg.eval_every, 0, False
    d2 = 1.0
    losses = []
    t_start = time.time()

    def evaluate(p):
        nonlocal best, best_shadow, best_step
        with ema.applied(model):
            res = run_eval(model, valid_sub, cfg, dev, w, table, remap)
        gb = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0
        tr = sum(losses[-200:]) / max(1, len(losses[-200:]))
        mins = (time.time() - t_start) / 60.0
        print(
            f"eval step {step} p {p:.2f} {mins:.1f}min | train {tr:.4f} | val loss {res['loss']:.4f} subset f1 {res['f1']:.3f} (p {res['precision']:.3f} r {res['recall']:.3f}, S>={math.exp(res['t']):.3f}) | {gb:.1f} GB, skipped {skipped}",
            flush=True,
        )
        log.writerow([mins, step, p, opt.param_groups[0]["lr"], tr, res["loss"], res["f1"], res["t"], res["precision"], res["recall"], gb])
        if res["f1"] > best:
            best, best_shadow, best_step = res["f1"], [s.clone() for s in ema.shadow], step
            with ema.applied(model):
                save_ckpt(run / "best.pt", model, cfg, meta, res, step, kept, sigma)
        model.train()

    for epoch in range(10**6 if budget else cfg.epochs):
        model.train()
        pool = epoch_pool(train, cfg, rng)
        dgen.manual_seed(cfg.seed * 1000003 + epoch)
        for idxs in make_batches(pool, cfg, True, rng, cfg.pair_w > 0):
            p = (time.time() - t_start) / budget if budget else step / total
            if p >= 1.0:
                done = True
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step, p, cfg)
            idxs = [i for i in idxs if pool[i].get("until", 2.0) > p]
            if not idxs:
                continue
            graphs = [pool[i] for i in idxs]
            if cfg.del_max > 0:
                full = sum(s["V"] for s in graphs)
                graphs = [delete_vertices(s, cfg.del_max, dgen) for s in graphs]
                removed.append(1.0 - sum(s["V"] for s in graphs) / full)
            merged = []
            if cfg.union_p > 0:
                for j in range(len(graphs)):
                    if rng.random() < cfg.union_p:
                        other = pool[rng.randrange(len(pool))]
                        if graphs[j]["V"] + other["V"] <= cfg.union_max:
                            graphs[j] = union_sample(graphs[j], other)
                            merged.append(j)
            batch = to_device(collate(graphs, table, remap), dev)
            try:
                delta, g = forward(model, batch, rng.randint(cfg.pass_min, cfg.n_passes), cfg)
                tw = twins(pool, idxs).to(dev) if cfg.pair_w > 0 else None
                if merged and tw is not None and len(tw):
                    tw = tw[~torch.isin(tw, torch.tensor(merged, device=dev)).any(1)]
                loss = tanh2_loss(delta, batch["y"], batch["scored"], w, cfg.line_loss, g, batch["vuln"], cfg.graph_w, tw, cfg.pair_w, cfg.gate, cfg.smooth, 1.0 + (cfg.fixed_w - 1.0) * batch["pairfix"] + (cfg.ord_w - 1.0) * batch["isafe"], cfg.off_w, d2, None if cfg.ord_graph else batch["isafe"] < 0.5)
                if cfg.edge_w > 0:
                    loss = loss + cfg.edge_w * edge_loss(model, batch, cfg)
                if cfg.f1_w > 0:
                    loss = loss + cfg.f1_w * soft_f1_loss(delta, batch["y"], batch["scored"])
                if cfg.twin_sep > 0 and tw is not None and len(tw):
                    loss = loss + cfg.twin_sep * sep_loss(model, batch, graphs, tw, cfg)
                if cfg.region_w > 0:
                    loss = loss + cfg.region_w * tanh2_loss(model.last_region, batch["yr"], batch["scored"], cfg.region_pw, cfg.line_loss)
                if cfg.dist_w > 0:
                    dl = dist_loss(model, batch, cfg)
                    dlosses.append(dl.item())
                    loss = loss + cfg.dist_w * dl
                if cfg.cwe_w > 0 and (batch["cwe"] >= 0).any():
                    lab = batch["cwe"] >= 0
                    loss = loss + cfg.cwe_w * F.cross_entropy(model.last_cwe.float()[lab], batch["cwe"][lab])
                if cfg.hub_w > 0 and batch["ishub"].any():
                    sel = batch["ishub"]
                    pw = torch.tensor(cfg.hub_pw, device=dev)
                    loss = loss + cfg.hub_w * F.binary_cross_entropy_with_logits(model.last_hub.float()[sel], batch["hub"][sel], pos_weight=pw)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
                scaler.step(opt)
                scaler.update()
            except torch.cuda.OutOfMemoryError:
                skipped += 1
                opt.zero_grad(set_to_none=True)
                del batch
                torch.cuda.empty_cache()
                continue
            ema.update(model)
            if cfg.off_w > 0 and g is not None and tw is not None and len(tw) > 0:
                d2 = 0.99 * d2 + 0.01 * (g.detach().float()[tw[:, 0]] - g.detach().float()[tw[:, 1]]).pow(2).mean().item()
            losses.append(loss.item())
            step += 1
            if step % 50 == 0:
                extra = f" deleted {sum(removed[-50:]) / len(removed[-50:]):.3f}" if removed else ""
                if dlosses:
                    extra += f" dist CE {sum(dlosses[-50:]) / len(dlosses[-50:]):.4f}"
                print(f"  step {step} epoch {epoch} loss {sum(losses[-50:]) / 50:.4f} lr {opt.param_groups[0]['lr']:.2e} p {p:.3f} {time.time() - t_start:.0f}s{extra}", flush=True)
            if p >= next_eval:
                evaluate(p)
                next_eval += cfg.eval_every
        if done:
            break
    evaluate(1.0)
    with ema.applied(model):
        save_ckpt(run / "last.pt", model, cfg, meta, {"t": 0.0}, step, kept, sigma)
    if cfg.overfit:
        return
    print(f"best subset f1 {best:.3f} at step {best_step}, selection: {cfg.select}", flush=True)
    with ema.applied(model, best_shadow if cfg.select == "best" else None):
        val = finish(model, cfg, dev, w, table, remap, cache, run, best_step if cfg.select == "best" else step)
        if cfg.select == "last":
            save_ckpt(run / "last.pt", model, cfg, meta, val, step, kept, sigma)


if __name__ == "__main__":
    main()
