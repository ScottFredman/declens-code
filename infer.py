import argparse
import contextlib
import json
import math
import sys
import threading
from dataclasses import replace
from pathlib import Path

import torch

from config import HF_FILE, HF_REPO, from_dict
from data import collate, fetch_model, graph_to_sample, load_llm, make_remap, to_device
from Graph.graph import build_all
from model import Ensemble, Model, log_scores
from prepare import fetch_llm


def load(ckpt, llm_dir, dev):
    if not ckpt.endswith(".json"):
        return load_one(ckpt, llm_dir, dev)
    bundle = json.loads(Path(ckpt).read_text())
    parts = [load_one(p, llm_dir, dev) for p in bundle["ckpts"]]
    cfg = replace(parts[0][3], graph_w=0.0, n_passes=bundle["n_passes"])
    return Ensemble([p[0] for p in parts]).eval(), parts[0][1], parts[0][2], cfg, bundle["threshold"], 0.0, {}


def load_one(ckpt, llm_dir, dev):
    state = torch.load(ckpt, map_location="cpu")
    cfg = from_dict(state["cfg"])
    if llm_dir:
        cfg.llm_dir = llm_dir
    cfg.amp = cfg.amp and dev.type == "cuda"
    d = Path(cfg.llm_dir)
    if not (d / "tokenizer.json").exists() or not (d / "embed.pt").exists():
        print(f"{d} has no tokenizer.json / embed.pt: downloading them from huggingface.co/{cfg.llm} (about 1 GB, once)", file=sys.stderr, flush=True)
        with contextlib.redirect_stdout(sys.stderr):
            fetch_llm(cfg)
    tok, table = load_llm(cfg)
    kept = state.get("vocab")
    model = Model(cfg, table.shape[1], state["meta"]["rho"], 0 if kept is None else len(kept), state.get("sigma", 1.0)).to(dev)
    model.load_state_dict(state["model"])
    remap = None if kept is None else make_remap(kept, table.shape[0])
    thr = state["threshold"]
    if not state.get("thr_log"):
        thr = 2.0 * math.log(math.tanh(max(thr, 1e-6)))
    alarm = state.get("val", {}).get("alarm_thresholds", {})
    return model.eval(), tok, (table, remap), cfg, thr, state.get("gamma", 1.0 if cfg.gate else 0.0), alarm


def hub_names(g):
    names = {}
    for e in g["edges"]:
        if e["type"] == "read":
            names.setdefault(e["src"], e["name"])
        elif e["type"] == "write":
            names.setdefault(e["dst"], e["name"])
    return names


def analyse(g, model, tok, table, cfg, dev, passes, threshold, cfg_gamma):
    sample = graph_to_sample(g, tok, cfg)
    batch = to_device(collate([sample], *table), dev)
    with torch.no_grad():
        if cfg.graph_w > 0:
            d, gl = model(batch, passes, graph=True)
        else:
            d, gl = model(batch, passes), None
        log_s = log_scores(d, None)[0][0].cpu()
        if gl is not None:
            log_s = log_s + cfg_gamma * torch.nn.functional.logsigmoid(gl[0].float()).cpu()
        delta = d[0].float().cpu()
        hub = torch.sigmoid(model.last_hub[0].float()).cpu() if hasattr(model, "last_hub") else None
    score = log_s.exp()
    rows = []
    for v in g["vertices"]:
        if not v["scored"]:
            continue
        i = v["id"]
        rows.append(
            {
                "line": v["line"],
                "line_end": v["line_end"],
                "text": v["text"],
                "score": round(score[i].item(), 4),
                "abs_delta": round(delta[i].abs().item(), 4),
                "marked": bool(log_s[i] >= threshold),
            }
        )
    rows.sort(key=lambda r: (r["line"], r["line_end"]))
    variables = []
    if hub is not None:
        variables = sorted(({"variable": nm, "probability": round(hub[i].item(), 4)} for i, nm in hub_names(g).items()), key=lambda r: -r["probability"])
    return {"function": g["meta"]["function"], "vertices": len(g["vertices"]), "lines": rows, "variables": variables}


def show(res, top):
    rows = res["lines"]
    marked = [r for r in rows if r["marked"]]
    print(f"\nfunction {res['function']}  ({res['vertices']} vertices, {len(marked)} of {len(rows)} lines marked)")
    print("  line   score  mark  code")
    for r in rows:
        where = str(r["line"]) if r["line"] == r["line_end"] else f"{r['line']}-{r['line_end']}"
        print(f"  {where:>6} {r['score']:6.3f}  {'>>>' if r['marked'] else '   '}   {r['text'][:100]}")
    if res["variables"]:
        print("  variables the fix would most likely concern: " + ", ".join(f"{v['variable']} ({v['probability']:.2f})" for v in res["variables"][:5]))
    print(f"  top {top} by score:")
    for r in sorted(rows, key=lambda r: -r["score"])[:top]:
        print(f"    line {r['line']:>5}  {r['score']:6.3f}  {r['text'][:100]}")


def main():
    ap = argparse.ArgumentParser(description="Mark the dangerous lines of C/C++ code")
    ap.add_argument("file", help="source file, or - for stdin")
    ap.add_argument("--ckpt", default="runs/ord_mix30/last.pt")
    ap.add_argument("--hf", action="store_true", help="use the model from Hugging Face instead of --ckpt")
    ap.add_argument("--hf_repo", default=HF_REPO)
    ap.add_argument("--hf_file", default=HF_FILE)
    ap.add_argument("--llm_dir", default="")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--alarm", type=float, default=0.0, help="mark about this fraction of the lines of ordinary code (0.05, 0.1, 0.2, 0.3)")
    ap.add_argument("--passes", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.hf:
        a.ckpt = fetch_model(a.hf_repo, a.hf_file)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, table, cfg, threshold, gamma, alarm = load(a.ckpt, a.llm_dir, dev)
    if a.threshold > 0:
        threshold = math.log(a.threshold)
    elif a.alarm > 0:
        if not alarm:
            sys.exit("this checkpoint has no alarm-rate thresholds (train with --neg_eval ord_heldout)")
        key = min(alarm, key=lambda k: abs(float(k) - a.alarm))
        threshold = alarm[key]
        print(f"threshold for about {float(key):.0%} of the lines of ordinary code marked", file=sys.stderr)
    passes = a.passes or cfg.n_passes
    source = sys.stdin.buffer.read() if a.file == "-" else Path(a.file).read_bytes()
    graphs = build_all(source)
    if not graphs:
        sys.exit("no function found")
    results = [analyse(g, model, tok, table, cfg, dev, passes, threshold, gamma) for g in graphs]
    if a.json:
        print(json.dumps(results, indent=1))
    else:
        print(f"threshold S >= {math.exp(threshold):.3f}, passes {passes}")
        for res in results:
            show(res, a.top)


if __name__ == "__main__":
    sys.setrecursionlimit(200000)
    threading.stack_size(512 * 1024 * 1024)
    status = []

    def runner():
        try:
            main()
        except SystemExit as e:
            status.append(e.code)

    t = threading.Thread(target=runner)
    t.start()
    t.join()
    sys.exit(status[0] if status else 0)
