import contextlib
import csv
import difflib
import hashlib
import io
import json
import multiprocessing as mp
import os
import pickle
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import torch

from config import parse
from data import graph_to_sample, load_tokenizer
from Graph.graph import build_all

STMT_KINDS = {"stmt", "head", "decl", "synth_case", "default"}
DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
CPP_EXT = {"c", "cc", "cpp", "cxx", "h", "hpp"}
OTHER_LANG = re.compile(
    r"(^|\n)\s*def\s+\w+\s*\(.*\)\s*:|\bfunction\s*\w*\s*\(|\bpublic\s+(static\s+)?(final\s+)?[\w<>\[\]]+\s+\w+\s*\("
    r"|\bprivate\s+(static\s+)?[\w<>\[\]]+\s+\w+\s*\(|\$this\b|\bfunc\s+\w+\(|\bfn\s+\w+\("
)
SPACES = re.compile(r"\s+")
MAX_LINES = 900
DATA_REPO = "yikun-li/TitanVul"
DATA_REV = "8c9d7ae41fb63e8b2b956564fe2f309a1346baf9"
DATA_NAME = "TitanVul.csv"
DATA_BYTES = 222058569
DATA_SHA256 = "a25891d9428662ce71a6ca19f6e7aee289d9b42ccdf86524d24a7dd861fddc12"
TOK = None
CFG = None


def digest(s):
    return hashlib.md5(SPACES.sub("", s).encode("utf-8", "replace")).hexdigest()


def commit_key(link):
    hits = re.findall(r"[0-9a-f]{7,40}", link or "")
    return hits[-1][:12] if hits else None


def read_rows(path):
    if not os.path.exists(path):
        if os.path.basename(path) != DATA_NAME:
            sys.exit(f"{path} does not exist")
        fetch_data(path)
    csv.field_size_limit(sys.maxsize)
    rows, stats = [], Counter()
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            stats["csv_rows"] += 1
            ext = r["extension"]
            if ext not in CPP_EXT and (ext or OTHER_LANG.search(r["func_before"][:3000])):
                stats["other_language"] += 1
                continue
            before, after = r["func_before"], r["func_after"]
            if before.count("\n") > MAX_LINES or after.count("\n") > MAX_LINES:
                stats["too_long"] += 1
                continue
            h = digest(before)
            commit = commit_key(r["commit_link"])
            cve = r["cve_id"] or None
            rows.append(
                {
                    "before": before,
                    "after": after,
                    "date": r["datetime"] or None,
                    "cve": cve,
                    "commit": commit,
                    "hash": h,
                    "name": f"{commit or cve or 'x'}:{h[:8]}",
                }
            )
    stats["c_cpp_rows"] = len(rows)
    return rows, stats


def drop_duplicates(rows, stats):
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: r["date"] or "~"):
        if r["hash"] in seen:
            stats["duplicate_function"] += 1
            continue
        seen.add(r["hash"])
        out.append(r)
    return out


def components(rows):
    parent = {}

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(a, b):
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i, r in enumerate(rows):
        node = ("r", i)
        parent[node] = node
        if r["commit"]:
            union(node, ("c", r["commit"]))
        if r["cve"]:
            union(node, ("v", r["cve"]))
    members = defaultdict(list)
    for i in range(len(rows)):
        members[find(("r", i))].append(i)
    return members


def component_date(rows, idx):
    ds = sorted(rows[i]["date"] for i in idx if rows[i]["date"])
    if ds:
        return ds[len(ds) // 2]
    years = [int(m.group(1)) for i in idx for m in [re.match(r"CVE-(\d{4})", rows[i]["cve"] or "")] if m]
    return f"{min(years)}-07-01T00:00:00Z" if years else None


def assign_splits(rows, cfg, stats):
    members = components(rows)
    stats["components"] = len(members)
    kept = []
    for c, idx in members.items():
        date = component_date(rows, idx)
        chosen = sorted(idx, key=lambda i: rows[i]["hash"])[: cfg.group_cap]
        stats["over_group_cap"] += len(idx) - len(chosen)
        kept += [(c, date, i) for i in chosen]
    dated = sorted(d for _, d, _ in kept if d)
    n = len(dated)
    t_valid = dated[int((1.0 - cfg.valid_frac - cfg.test_frac) * (n - 1))]
    t_test = dated[int((1.0 - cfg.test_frac) * (n - 1))]
    out = {"train": [], "valid": [], "test": []}
    for c, date, i in kept:
        if date:
            s = "train" if date <= t_valid else "valid" if date <= t_test else "test"
        else:
            stats["undated_hashed"] += 1
            u = int(hashlib.md5(repr(c).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            s = "train" if u < 1.0 - cfg.valid_frac - cfg.test_frac else "valid" if u < 1.0 - cfg.test_frac else "test"
        out[s].append(rows[i])
    return out, (t_valid, t_test)


def build_graph(code):
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        try:
            graphs = build_all(code.encode("utf-8", "replace"))
        except Exception:
            return None
    return graphs[0] if len(graphs) == 1 else None


# >>>>>>>>>>>>>>>>>>>>
# Labels of the vulnerable function (before the fix) from the graphs before and after the fix.
# Statement vertices of both graphs, in source order, are aligned by their canonical text with
# difflib; an aligned pair is an unchanged vertex and gives the map m (after id -> before id).
#   L^- = statement vertices of the graph before that are not aligned (changed or deleted),
#   L^+ = statement vertices of the graph after that are not aligned (added or changed).
# T_du = 1 if vertex u reads or writes the declaration d: the read edge d -> u and the write edge u -> d.
# Sh(l) = { u != l : (T^T T)_{l u} != 0 } = vertices that touch a declaration that l touches (graph after).
#   D = ( L^- U m[ union over l in L^+ of Sh(l) ] ) n V_s
# m is applied only to unchanged vertices (u in m), so vertices of L^+ are dropped; V_s is the
# scored set of the graph before. y_v = 1 if v is in D.
# Critical declarations:  C = { name(d) : T_dl = 1 for some l in L^+ },  the variables that a vertex added by the fix touches
# (graph after; name(d) is the variable name written on the read and write edges of d). In either graph a declaration
# vertex d gets the hub label z_d = 1 if name(d) is in C. Every unchanged vertex that touches a declaration with z_d = 1
# is in D, so z is the hidden variable behind y.
# <<<<<<<<<<<<<<<<<<<<
def hub_names(g):
    names = {}
    for e in g["edges"]:
        if e["type"] == "read":
            names.setdefault(e["src"], e["name"])
        elif e["type"] == "write":
            names.setdefault(e["dst"], e["name"])
    return names


def hub_labels(g, crit):
    names = hub_names(g)
    n = len(g["vertices"])
    return [int(names.get(i) in crit) for i in range(n)], [int(i in names) for i in range(n)]


def label_pair(gb, ga):
    vb = sorted((v for v in gb["vertices"] if v["kind"] in STMT_KINDS), key=lambda v: v["ordinal"])
    va = sorted((v for v in ga["vertices"] if v["kind"] in STMT_KINDS), key=lambda v: v["ordinal"])
    sm = difflib.SequenceMatcher(None, [v["text"] for v in vb], [v["text"] for v in va], autojunk=False)
    m = {}
    for i, j, n in sm.get_matching_blocks():
        for t in range(n):
            m[va[j + t]["id"]] = vb[i + t]["id"]
    removed = {v["id"] for v in vb} - set(m.values())
    added = {v["id"] for v in va} - set(m)

    touch, hubs = {}, {}
    for e in ga["edges"]:
        if e["type"] == "read":
            hub, u = e["src"], e["dst"]
        elif e["type"] == "write":
            hub, u = e["dst"], e["src"]
        else:
            continue
        touch.setdefault(hub, set()).add(u)
        hubs.setdefault(u, set()).add(hub)

    D = set(removed)
    for l in added:
        for h in hubs.get(l, ()):
            for u in touch[h]:
                if u != l and u in m:
                    D.add(m[u])
    scored = {v["id"] for v in gb["vertices"] if v["scored"]}
    names_a = hub_names(ga)
    crit = {names_a[h] for l in added for h in hubs.get(l, ()) if h in names_a}
    return {i: int(i in D and i in scored) for i in range(len(gb["vertices"]))}, len(removed), len(added), crit


CHUNK = 64 << 20


def get_range(base, retries=4):
    def get(path, a=None, b=None):
        last = None
        for attempt in range(retries):
            try:
                req = urllib.request.Request(base + path, headers={"User-Agent": "gnn-prepare/1"})
                if a is not None:
                    req.add_header("Range", f"bytes={a}-{b - 1}")
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if a is not None:
                    assert len(data) == b - a, (path, a, b, len(data))
                return data
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise
                last = e
            except (OSError, AssertionError) as e:
                last = e
            time.sleep(3 * (attempt + 1))
        raise last

    return get


def read_embedding(get, log=lambda *a: None, tmp=None):
    keys = ("embed_tokens.weight", "word_embeddings.weight")
    try:
        weight_map = json.loads(get("model.safetensors.index.json"))["weight_map"]
        files = sorted({weight_map[k] for k in weight_map if k.endswith(keys)})
    except urllib.error.HTTPError:
        files = ["model.safetensors"]
    found = []
    for file in files:
        n = int.from_bytes(get(file, 0, 8), "little")
        header = json.loads(get(file, 8, 8 + n))
        found += [(file, n, k, v) for k, v in header.items() if k.endswith(keys)]
    file, n, name, info = max(found, key=lambda t: t[3]["shape"][0])
    rows, cols = info["shape"]
    dt = DTYPES[info["dtype"]]
    base = 8 + n + info["data_offsets"][0]
    if tmp is None:
        out = torch.empty(rows, cols, dtype=torch.float16)
    else:
        out = torch.from_file(str(tmp), shared=True, size=rows * cols, dtype=torch.float16).view(rows, cols)
    step = max(1, CHUNK // (cols * dt.itemsize))
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        raw = bytearray(get(file, base + r0 * cols * dt.itemsize, base + r1 * cols * dt.itemsize))
        part = torch.frombuffer(raw, dtype=dt).reshape(r1 - r0, cols).float()
        assert torch.isfinite(part).all() and part.abs().max() < 6e4
        out[r0:r1] = part.half()
        log(f"  embedding rows {r1}/{rows}")
    return out, name


def fetch_llm(cfg):
    d = Path(cfg.llm_dir)
    d.mkdir(parents=True, exist_ok=True)
    get = get_range(f"https://huggingface.co/{cfg.llm}/resolve/main/")
    (d / "tokenizer.json").write_bytes(get("tokenizer.json"))
    tmp = d / "embed.tmp"
    table, name = read_embedding(get, lambda m: print(m, flush=True), tmp)
    torch.save(table, d / "embed.pt")
    shape = list(table.shape)
    del table
    tmp.unlink()
    (d / "llm.json").write_text(json.dumps({"llm": cfg.llm, "tensor": name, "shape": shape}))


def fetch_data(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"{path} not found: downloading {DATA_NAME} ({DATA_BYTES // 10**6} MB) from huggingface.co/datasets/{DATA_REPO}", flush=True)
    get = get_range(f"https://huggingface.co/datasets/{DATA_REPO}/resolve/{DATA_REV}/")
    tmp = path.with_name(path.name + ".part")
    sha = hashlib.sha256()
    with open(tmp, "wb") as f:
        for a in range(0, DATA_BYTES, CHUNK):
            b = min(DATA_BYTES, a + CHUNK)
            part = get(DATA_NAME, a, b)
            sha.update(part)
            f.write(part)
            print(f"  {DATA_NAME} {b}/{DATA_BYTES} bytes", flush=True)
    if sha.hexdigest() != DATA_SHA256:
        tmp.unlink()
        sys.exit(f"{DATA_NAME} from {DATA_REPO}@{DATA_REV} has another sha256 than expected, nothing was saved")
    tmp.replace(path)


def init_worker():
    sys.setrecursionlimit(200000)
    threading.stack_size(512 * 1024 * 1024)
    torch.set_num_threads(1)


def build_pair(row, cap):
    gb, ga = build_graph(row["before"]), build_graph(row["after"])
    if gb is None or ga is None:
        return "graph_failed", None, None
    if max(len(gb["vertices"]), len(ga["vertices"])) > cap:
        return "too_big", None, None
    y, n_removed, n_added, crit = label_pair(gb, ga)
    n_pos = sum(y.values())
    n_scored = sum(1 for v in gb["vertices"] if v["scored"])
    samples, breadth, status = [], None, "no_positive_lines"
    if n_pos > 0:
        samples.append(graph_to_sample(gb, TOK, CFG, y=y, name=row["name"] + ":before", fixed=False, hub=hub_labels(gb, crit)))
        breadth = n_pos / max(1, n_scored)
        status = "kept"
    samples.append(graph_to_sample(ga, TOK, CFG, y=None, name=row["name"] + ":after", fixed=True, hub=hub_labels(ga, crit)))
    return status, samples, breadth


def work(job):
    box = []

    def go():
        try:
            box.append(build_pair(*job))
        except BaseException as e:
            box.append(("error:" + type(e).__name__, None, None))

    t = threading.Thread(target=go)
    t.start()
    t.join()
    status, samples, breadth = box[0]
    return status, (pickle.dumps(samples, protocol=5) if samples else None), breadth


def process_split(name, rows, cap, cfg):
    samples, stats, breadth = [], Counter(), []
    t0 = time.time()
    with mp.get_context("fork").Pool(cfg.n_workers, initializer=init_worker) as pool:
        for n, (status, blob, b) in enumerate(pool.imap(work, [(r, cap) for r in rows], chunksize=4)):
            if n % 1000 == 0:
                print(f"  {name}: {n}/{len(rows)} pairs, {time.time() - t0:.0f}s", flush=True)
            stats["pairs"] += 1
            stats[status] += 1
            if blob is not None:
                samples += pickle.loads(blob)
            if b is not None:
                breadth.append(b)
    return samples, stats, breadth


def quant(a, q):
    a = sorted(a)
    return round(a[int(q * (len(a) - 1))], 3) if a else None


def main():
    global TOK, CFG
    cfg = parse()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    d = Path(cfg.llm_dir)
    if not (d / "tokenizer.json").exists() or not (d / "embed.pt").exists():
        if not cfg.download:
            sys.exit(f"{d} has no tokenizer.json / embed.pt: run again with --download true to fetch {cfg.llm}")
        fetch_llm(cfg)
    TOK, CFG = load_tokenizer(cfg), cfg
    shape = json.loads((d / "llm.json").read_text())["shape"]
    out = Path(cfg.cache)
    out.mkdir(parents=True, exist_ok=True)

    rows, rstats = read_rows(cfg.data_file)
    rows = drop_duplicates(rows, rstats)
    splits, (t_valid, t_test) = assign_splits(rows, cfg, rstats)
    print(json.dumps(dict(rstats)), "cutoffs", t_valid, t_test, {k: len(v) for k, v in splits.items()}, flush=True)
    meta = {"llm": cfg.llm, "vocab": shape[0], "p_llm": shape[1], "data_file": cfg.data_file, "rows": dict(rstats), "cutoffs": [t_valid, t_test], "splits": {}}

    for split, split_rows in splits.items():
        if cfg.only and split != cfg.only:
            continue
        cap = cfg.max_vertices if split == "train" else cfg.max_vertices_eval
        if cfg.limit:
            split_rows = split_rows[: cfg.limit]
        print(f"{split}: {len(split_rows)} pairs (V <= {cap})", flush=True)
        samples, stats, breadth = process_split(split, split_rows, cap, cfg)
        torch.save(samples, out / f"{split}.pt")
        pos = sum(int(s["y"].sum()) for s in samples)
        scored = sum(int(s["scored"].sum()) for s in samples)
        miss = sum(s["miss"] for s in samples)
        nvar = sum(s["nvar"] for s in samples)
        sizes = [s["V"] for s in samples]
        info = {
            "samples": len(samples),
            "stats": dict(stats),
            "positives": pos,
            "scored": scored,
            "rho": pos / max(1, scored),
            "breadth_share_of_scored": {"mean": round(sum(breadth) / max(1, len(breadth)), 3), "p50": quant(breadth, 0.5), "p90": quant(breadth, 0.9)},
            "var_label_fallback": round(miss / max(1, nvar), 4),
            "V": {"p50": quant(sizes, 0.5), "p90": quant(sizes, 0.9), "p95": quant(sizes, 0.95), "max": max(sizes) if sizes else 0},
        }
        meta["splits"][split] = info
        print(json.dumps(info), flush=True)
    if "train" not in meta["splits"]:
        return
    rho = meta["splits"]["train"]["rho"]
    meta["rho"] = rho
    meta["pos_weight"] = cfg.pos_weight if cfg.pos_weight > 0 else min((1.0 - rho) / rho, 30.0)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("rho", rho, "pos_weight", meta["pos_weight"])


if __name__ == "__main__":
    main()
