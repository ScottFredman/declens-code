import difflib
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer

KINDS = ["stmt", "head", "decl", "synth_case", "default", "param", "external", "alloc"]
HEADS = ["if", "while", "do", "for", "switch", "case", "catch", "macro_loop"]
KIND_ID = {k: i for i, k in enumerate(KINDS)}
HEAD_ID = {k: i + 1 for i, k in enumerate(HEADS)}
ETYPE = {"ctrl": 0, "read": 1, "write": 2}
CERT = {"may": 0, "must": 1}
LABEL = {"T": 0, "F": 1}
NAME_CHARS = "A-Za-z0-9_$"
EDGE_KEYS = ("src", "dst", "ekind", "esub", "elab", "etok", "epos")
EDGE_DTYPE = {
    "src": torch.int16,
    "dst": torch.int16,
    "ekind": torch.uint8,
    "esub": torch.uint8,
    "elab": torch.uint8,
    "etok": torch.int32,
    "epos": torch.int16,
}


def load_tokenizer(cfg):
    tok = Tokenizer.from_file(str(Path(cfg.llm_dir) / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    return tok


def load_llm(cfg):
    return load_tokenizer(cfg), torch.load(Path(cfg.llm_dir) / "embed.pt", mmap=True)


def fetch_model(repo, name):
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo_id=repo, filename=name)
    except Exception as e:
        raise SystemExit(f"cannot download {name} from huggingface.co/{repo} ({type(e).__name__}); if the repo is private, log in first with: .venv/bin/hf auth login")


# >>>>>>>>>>>>>>>>>>>>
# Random table (rand_table = seed > 0, ablation of the LLM embedding): the row of the token id t is  sigma * N(0, I_{P_L}) drawn with the
# generator seeded by  seed * 1000003 + t , so the row of a token does not depend on which other tokens are used, and sigma is the
# standard deviation of the entries of the real table (first 50000 rows); the vectors keep the scale of the real ones and lose the meaning.
# <<<<<<<<<<<<<<<<<<<<
class Table:
    def __init__(self, table, ids, seed=0):
        self.shape = table.shape
        self.index = torch.zeros(table.shape[0], dtype=torch.long)
        self.index[ids] = torch.arange(len(ids))
        if seed:
            sigma = table[:50000].float().std().item()
            gen = torch.Generator()
            self.rows = torch.empty(len(ids), table.shape[1], dtype=table.dtype)
            for j, t in enumerate(ids.tolist()):
                gen.manual_seed(seed * 1000003 + t)
                self.rows[j] = (torch.randn(table.shape[1], generator=gen) * sigma).to(table.dtype)
        else:
            self.rows = table[ids]

    def __getitem__(self, idx):
        return self.rows[self.index[idx]]


def used_ids(sample_lists, size):
    seen = torch.zeros(size + 1, dtype=torch.bool)
    for samples in sample_lists:
        for s in samples:
            seen[s["tok"].long().clamp(max=size)] = True
            seen[s["etok"].long().clamp(max=size)] = True
    return seen[:size].nonzero().flatten()


def find_var(vertex, slot, name, enc, K):
    names = []
    if slot is not None and 1 <= slot <= len(vertex["slots"]):
        names.append(vertex["slots"][slot - 1]["name"])
    names.append(name.lstrip("*"))
    for nm in names:
        if not nm:
            continue
        pattern = "(?<![" + NAME_CHARS + "])" + re.escape(nm) + "(?![" + NAME_CHARS + "])"
        m = re.search(pattern, vertex["text"])
        if m is None:
            continue
        for k, (a, b) in enumerate(enc.offsets[:K]):
            if b > m.start() and a < m.end():
                return enc.ids[k], k
    return None


def graph_to_sample(g, tok, cfg, y=None, name="", fixed=False, hub=None):
    verts = sorted(g["vertices"], key=lambda v: v["id"])
    V = len(verts)
    assert [v["id"] for v in verts] == list(range(V))
    enc = tok.encode_batch([v["text"] for v in verts], add_special_tokens=False)
    K = max(1, min(cfg.max_tokens, max(len(e.ids) for e in enc)))
    tokm = torch.zeros(V, K, dtype=torch.int32)
    tlen = torch.zeros(V, dtype=torch.int16)
    for i, e in enumerate(enc):
        ids = e.ids[:K]
        tlen[i] = len(ids)
        if ids:
            tokm[i, : len(ids)] = torch.tensor(ids, dtype=torch.int32)

    cols = {key: [] for key in EDGE_KEYS}
    miss = 0
    nvar = 0
    for e in g["edges"]:
        t = e["type"]
        cols["src"].append(e["src"])
        cols["dst"].append(e["dst"])
        cols["ekind"].append(ETYPE[t])
        cols["esub"].append(CERT[e["certainty"]])
        if t == "ctrl":
            cols["elab"].append(LABEL[e["label"]])
            cols["etok"].append(0)
            cols["epos"].append(0)
            continue
        end = e["dst"] if t == "read" else e["src"]
        hit = find_var(verts[end], e.get("slot"), e["name"], enc[end], K)
        nvar += 1
        if hit is None:
            miss += 1
            hit = (enc[end].ids[0], 0) if enc[end].ids else (0, 0)
        cols["elab"].append(0)
        cols["etok"].append(hit[0])
        cols["epos"].append(hit[1])

    sample = {
        "name": name,
        "fixed": fixed,
        "V": V,
        "tok": tokm,
        "tlen": tlen,
        "kind": torch.tensor([KIND_ID[v["kind"]] for v in verts], dtype=torch.uint8),
        "sub": torch.tensor([HEAD_ID.get(v["head_kind"], 0) for v in verts], dtype=torch.uint8),
        "ord": torch.tensor([v["ordinal"] for v in verts], dtype=torch.int16),
        "scored": torch.tensor([bool(v["scored"]) for v in verts], dtype=torch.bool),
        "y": torch.zeros(V, dtype=torch.uint8) if y is None else torch.tensor([int(y[i]) for i in range(V)], dtype=torch.uint8),
        "miss": miss,
        "nvar": nvar,
    }
    if hub is not None:
        sample["hub"] = torch.tensor(hub[0], dtype=torch.uint8)
        sample["ishub"] = torch.tensor(hub[1], dtype=torch.uint8)
    for key in EDGE_KEYS:
        sample[key] = torch.tensor(cols[key], dtype=EDGE_DTYPE[key])
    return sample


def build_vocab(samples, size, min_count):
    ids = torch.cat([s["tok"].reshape(-1) for s in samples] + [s["etok"] for s in samples]).long()
    counts = torch.bincount(ids, minlength=size + 1)
    kept = (counts >= min_count).nonzero().flatten()
    return kept[kept < size]


def make_remap(kept, size):
    remap = torch.zeros(size + 1, dtype=torch.long)
    remap[kept] = torch.arange(1, len(kept) + 1)
    return remap


# >>>>>>>>>>>>>>>>>>>>
# Vertex deletion (training augmentation, train.py --del_max m). For every graph and every visit a share r ~ U(0, m) is drawn and
#   k = round(r V)
# vertices are removed, chosen uniformly at random without replacement among ALL the V vertices (the vulnerable lines too, so a
# deleted vertex says nothing about the label). A removed vertex takes ALL its edges with it (the edges i -> v and v -> j); no edge is
# added between its neighbours. The kept vertices are renumbered 0..V'-1 in their old order, their edges follow the new numbers, and the
# order numbers (a permutation of 0..V-1) are replaced by their ranks among the kept vertices, so a deleted line leaves no gap and no
# token: the graph is a whole graph of a function with fewer lines. A graph with k = 0 stays as it is, and one that would keep fewer
# than two vertices too. Example V = 20, m = 0.2: a draw r = 0.13 gives k = round(2.6) = 3 vertices, say 4, 9 and 15; the 17 kept ones
# get the numbers 0..16 (the old 5 becomes 4, the old 10 becomes 8), every edge that touches 4, 9 or 15 disappears and an edge 10 -> 16
# becomes 8 -> 13. The generator is seeded in train.py with (seed, epoch), so every epoch removes other vertices.
# <<<<<<<<<<<<<<<<<<<<
def delete_vertices(s, m, gen):
    V = s["V"]
    k = round(m * torch.rand(1, generator=gen).item() * V)
    if k == 0 or k >= V - 1:
        return s
    drop = torch.zeros(V, dtype=torch.bool)
    drop[torch.randperm(V, generator=gen)[:k]] = True
    idx = (~drop).nonzero().flatten()
    new = torch.full((V,), -1, dtype=torch.long)
    new[idx] = torch.arange(len(idx))
    src, dst = s["src"].long(), s["dst"].long()
    ek = ~drop[src] & ~drop[dst]
    out = dict(s)
    out["V"] = len(idx)
    for key in ("tok", "tlen", "kind", "sub", "scored", "y", "hub", "ishub"):
        if key in s:
            out[key] = s[key][idx]
    out["ord"] = s["ord"][idx].long().argsort().argsort().to(s["ord"].dtype)
    out["src"], out["dst"] = new[src[ek]].to(s["src"].dtype), new[dst[ek]].to(s["dst"].dtype)
    for key in ("ekind", "esub", "elab", "etok", "epos"):
        out[key] = s[key][ek]
    return out


# >>>>>>>>>>>>>>>>>>>>
# Masked vertices (temp/pretrain.py only). For each graph g with n real vertices a ratio r_g ~ U(lo, hi) is drawn and
#   k_g = min( max(round(r_g n), 1), n - 1 )
# vertices are masked, so one vertex at least stays visible and a graph of one vertex is not masked. The set of masked vertices is M.
# Which k_g: without `cyclic` (evaluation) uniformly at random without replacement (the k_g smallest of n independent U(0,1) numbers).
# With `cyclic` (training) the choice is different in every epoch and covers all vertices evenly: the graph keeps a fixed random
# order of its vertices, rank_v in 0..n-1, and a cursor c (0 at the first visit). A visit masks the vertices with
#   (rank_v - c) mod n < k_g ,       and then the cursor moves   c <- (c + k_g) mod n ,
# a window of k_g consecutive ranks that starts where the window of the previous visit ended. Two successive visits do not share a
# vertex when k_g + k_g' <= n (ratio <= 1/2), and the windows lay one behind the other round the circle of n ranks, so after about
# 1/r visits every vertex has been hidden once. Example n = 10, k = 3: the visits hide the ranks {0,1,2}, {3,4,5}, {6,7,8}, {9,0,1}, ...
# Fresh random sets would hide a vertex again in the next epoch with probability r and would leave a share (1 - r)^E of the
# vertices never hidden in E epochs (r = 0.3, E = 5: 17%).
# For v in M the target is kept before the change: cls[t_vk] for the n_v real tokens (cls maps a token id to the
# index of its type among the N most frequent types of the corpus, all other ids to the class N = "other").
# Then the tokens of v are replaced by the one token <hole> (id = size of the LLM table; tlen = 1, position 0).
# Edges: the label of a read/write edge is the variable token found in the text of its end vertex; when the end
# vertex is in M and `edges` is set, the token is replaced by <hole> at position 0, so that the label does not
# give back a word of the hidden line. The kinds, subkinds, order numbers and all edges stay as they are.
# <<<<<<<<<<<<<<<<<<<<
def mask_vertices(out, spec, hole, samples):
    B, V, K = out["tok"].shape
    n = out["vmask"].sum(1)
    r = spec["lo"] + (spec["hi"] - spec["lo"]) * torch.rand(B, generator=spec["gen"])
    k = torch.minimum((r * n).round().long().clamp_min(1), n - 1).clamp_min(0)
    if spec.get("cyclic"):
        m = torch.zeros(B, V, dtype=torch.bool)
        for b, s in enumerate(samples):
            if "mrank" not in s:
                s["mrank"] = torch.randperm(s["V"], generator=spec["gen"]).to(torch.int16)
                s["mcur"] = 0
            m[b, : s["V"]] = (s["mrank"].long() - s["mcur"]) % s["V"] < int(k[b])
            s["mcur"] = (s["mcur"] + int(k[b])) % s["V"]
    else:
        u = torch.rand(B, V, generator=spec["gen"]).masked_fill(~out["vmask"], 2.0)
        m = u.argsort(1).argsort(1) < k.unsqueeze(1)
    ids, tl = out["tok"][m], out["tlen"][m]
    out["mmask"] = m
    out["mcls"] = spec["cls"][ids.clamp(max=hole)]
    out["mreal"] = torch.arange(K).unsqueeze(0) < tl.unsqueeze(1)
    out["tok"][m] = 0
    out["tok"][m, 0] = hole
    out["tlen"][m] = 1
    if spec["edges"]:
        end = torch.where(out["ekind"] == 1, out["dst"], out["src"])
        hit = (out["ekind"] > 0) & m[out["eb"], end]
        out["etok"][hit] = hole
        out["epos"][hit] = 0


# >>>>>>>>>>>>>>>>>>>>
# Derived edges (edge_extra), computed from the edges the graph builder gave, graph.py is not changed. Let C be the 0/1 matrix of the control
# edges (head -> child), R its transitive closure, R = C v C^2 v ... (computed by squaring: R <- R v (R R > 0), ceil(log2 V) times).
#   anc    (kind 3): the pairs (a, d) with R_ad = 1 and C_ad = 0: a is a control ancestor of d at distance 2 or more (the direct children already have their edge).
#   guard  (kind 4): the pairs (h, u) of a head vertex h (kind head) and a vertex u with R_hu = 1 and a variable that h and u both touch. The variable of a
#                    read/write edge is its token id etok at its end vertex, so  X_vt = 1  when some data edge ends at v with the token t, and
#                    the shared variable means  (X X^T)_hu > 0 .
# The guard says "the condition h, which dominates u, mentions a variable that u uses": the lines a fix adds (a check before a use) create such edges.
#   lex    (kind 5): the pairs (u, v), u != v, in both directions, that share a token t of the function with  2 <= (number of vertices that contain t) <= 6
#                    and  t >= 2000  (the ids below 2000 of the LLM vocabulary are punctuation, keywords and the commonest words, the rest is mostly names:
#                    variables, fields, functions). It links the lines that mention the same name where the builder found no read/write edge (a struct field,
#                    a member behind a pointer, a callee).
# All derived kinds get esub = 0, elab = 0, etok = 0, epos = 0. Example: if (len > n) { ...; memcpy(d, s, len); } gives guard(if, memcpy line) through the token len.
# <<<<<<<<<<<<<<<<<<<<
def add_edges(s, kinds):
    if not kinds:
        return s
    V = s["V"]
    src, dst, ek = s["src"].long(), s["dst"].long(), s["ekind"].long()
    C = torch.zeros(V, V)
    c = ek == 0
    C[src[c], dst[c]] = 1.0
    R = C.clone()
    for _ in range(max(1, (V - 1).bit_length())):
        R = ((R + R @ R) > 0).float()
    R.fill_diagonal_(0.0)
    new = []
    if "anc" in kinds:
        new.append((3, (R > 0) & (C == 0)))
    if "guard" in kinds:
        d = ek > 0
        end = torch.where(ek == 1, dst, src)[d]
        tok = s["etok"].long()[d]
        uniq, inv = torch.unique(tok, return_inverse=True)
        X = torch.zeros(V, len(uniq))
        X[end, inv] = 1.0
        share = (X @ X.T) > 0
        head = (s["kind"].long() == 1).unsqueeze(1)
        new.append((4, (R > 0) & share & head))
    if "lex" in kinds:
        tok, tl = s["tok"].long(), s["tlen"].long()
        real = torch.arange(tok.shape[1]).unsqueeze(0) < tl.unsqueeze(1)
        uniq, inv = torch.unique(tok[real], return_inverse=True)
        X = torch.zeros(V, len(uniq))
        rows = torch.arange(V).unsqueeze(1).expand_as(tok)[real]
        X[rows, inv] = 1.0
        df = X.sum(0)
        use = (df >= 2) & (df <= 6) & (uniq >= 2000)
        Xu = X[:, use]
        lex = (Xu @ Xu.T) > 0
        lex.fill_diagonal_(False)
        new.append((5, lex))
    out = dict(s)
    cols = {k: [s[k]] for k in EDGE_KEYS}
    for kind, m in new:
        i, j = m.nonzero(as_tuple=True)
        n = len(i)
        cols["src"].append(i.to(EDGE_DTYPE["src"]))
        cols["dst"].append(j.to(EDGE_DTYPE["dst"]))
        cols["ekind"].append(torch.full((n,), kind, dtype=EDGE_DTYPE["ekind"]))
        for k in ("esub", "elab", "etok", "epos"):
            cols[k].append(torch.zeros(n, dtype=EDGE_DTYPE[k]))
    for k in EDGE_KEYS:
        out[k] = torch.cat(cols[k])
    return out


# >>>>>>>>>>>>>>>>>>>>
# Union of two functions in one graph (union_p > 0; the idea of putting several functions into one sample). The vertices of b follow those of a (ids shifted by V_a, order
# numbers shifted by the largest order number of a plus 1), the edges of b are shifted the same way, and there is no edge between the two functions. The labels y of the lines
# stay as they are (a fixed function adds only zeros), so the graph carries the lines of a vulnerable function next to the lines of another one; the graph is vulnerable
# (fixed = False) when at least one part is.
# <<<<<<<<<<<<<<<<<<<<
def union_sample(a, b):
    K = max(a["tok"].shape[1], b["tok"].shape[1])
    pad = lambda t: torch.nn.functional.pad(t, (0, K - t.shape[1]))
    off = a["V"]
    shift = int(a["ord"].max()) + 1
    out = {
        "name": "u:" + a["name"] + "+" + b["name"],
        "fixed": a["fixed"] and b["fixed"],
        "V": a["V"] + b["V"],
        "tok": torch.cat([pad(a["tok"]), pad(b["tok"])]),
        "ord": torch.cat([a["ord"], (b["ord"].long() + shift).to(a["ord"].dtype)]),
        "miss": a["miss"] + b["miss"],
        "nvar": a["nvar"] + b["nvar"],
        "src": torch.cat([a["src"], (b["src"].long() + off).to(a["src"].dtype)]),
        "dst": torch.cat([a["dst"], (b["dst"].long() + off).to(a["dst"].dtype)]),
        "cwe": -1,
    }
    for key in ("tlen", "kind", "sub", "scored", "y", "ekind", "esub", "elab", "etok", "epos"):
        out[key] = torch.cat([a[key], b[key]])
    if "hub" in a and "hub" in b:
        out["hub"] = torch.cat([a["hub"], b["hub"]])
        out["ishub"] = torch.cat([a["ishub"], b["ishub"]])
    return out


# >>>>>>>>>>>>>>>>>>>>
# Alignment of the two versions of a function (twin_sep > 0). The scored lines of both graphs, in source order, are matched by their token sequences with difflib
# (the rule of prepare.label_pair); align[v] is the vertex of the other version that line v is matched to, or -1 (a changed, deleted or added line).
# <<<<<<<<<<<<<<<<<<<<
def add_align(samples):
    by = {}
    for s in samples:
        k, v = s["name"].rsplit(":", 1)
        by.setdefault(k, {})[v] = s

    def lines(s):
        ids = sorted((i for i in range(s["V"]) if bool(s["scored"][i])), key=lambda i: int(s["ord"][i]))
        return ids, [tuple(s["tok"][i, : int(s["tlen"][i])].tolist()) for i in ids]

    for d in by.values():
        if "before" not in d or "after" not in d:
            continue
        b, a = d["before"], d["after"]
        ib, tb = lines(b)
        ia, ta = lines(a)
        ab = torch.full((b["V"],), -1, dtype=torch.long)
        aa = torch.full((a["V"],), -1, dtype=torch.long)
        for i, j, n in difflib.SequenceMatcher(None, tb, ta, autojunk=False).get_matching_blocks():
            for t in range(n):
                ab[ib[i + t]] = ia[j + t]
                aa[ia[j + t]] = ib[i + t]
        b["align"], a["align"] = ab, aa


# >>>>>>>>>>>>>>>>>>>>
# Region label of a line. A critical declaration is a declaration d with hub label z_d = 1 (a variable that a line added by the fix touches). In a vulnerable
# graph the label of D is the region label, y_r = y. In a fixed graph (all y = 0) the same region exists: the line u is in the region when it touches a
# critical declaration,
#   y_r(u) = 1  if there is d with T_du = 1 and z_d = 1 ,   restricted to the scored lines,
# T_du = 1 when u reads d (read edge d -> u) or writes d (write edge u -> d). On the vulnerable graphs this rule alone reproduces y with precision .99 and
# recall .94, so the twins of a pair carry the same region label; the version (vulnerable or fixed) is not part of it.
# <<<<<<<<<<<<<<<<<<<<
def region_labels(out, fixed):
    B, V = out["y"].shape
    ek = out["ekind"]
    u = torch.where(ek == 1, out["dst"], out["src"])
    d = torch.where(ek == 1, out["src"], out["dst"])
    use = ((ek == 1) | (ek == 2)) & (out["hub"][out["eb"], d] > 0)
    touch = torch.zeros(B, V)
    touch[out["eb"][use], u[use]] = 1.0
    isfix = torch.tensor(fixed, dtype=torch.bool).unsqueeze(1)
    return torch.where(isfix, touch * out["scored"].float(), out["y"])


def collate(samples, table=None, remap=None, mask=None):
    B = len(samples)
    V = max(s["V"] for s in samples)
    K = max(s["tok"].shape[1] for s in samples)
    out = {
        "tok": torch.zeros(B, V, K, dtype=torch.long),
        "tlen": torch.zeros(B, V, dtype=torch.long),
        "kind": torch.zeros(B, V, dtype=torch.long),
        "sub": torch.zeros(B, V, dtype=torch.long),
        "ord": torch.zeros(B, V, dtype=torch.long),
        "vmask": torch.zeros(B, V, dtype=torch.bool),
        "scored": torch.zeros(B, V, dtype=torch.bool),
        "y": torch.zeros(B, V),
        "vuln": torch.tensor([0.0 if s["fixed"] else 1.0 for s in samples]),
        "hub": torch.zeros(B, V),
        "cwe": torch.tensor([s.get("cwe", -1) for s in samples]),
        "ishub": torch.zeros(B, V, dtype=torch.bool),
        "isafe": torch.tensor([1.0 if s["name"].startswith("safe") else 0.0 for s in samples]),
        "pairfix": torch.tensor([1.0 if s["fixed"] and not s["name"].startswith("safe") else 0.0 for s in samples]),
    }
    eb = []
    for b, s in enumerate(samples):
        n, k = s["V"], s["tok"].shape[1]
        out["tok"][b, :n, :k] = s["tok"]
        for key in ("tlen", "kind", "sub", "ord", "scored", "y"):
            out[key][b, :n] = s[key]
        out["vmask"][b, :n] = True
        if "hub" in s:
            out["hub"][b, :n] = s["hub"].float()
            out["ishub"][b, :n] = s["ishub"] > 0
        eb.append(torch.full((len(s["src"]),), b, dtype=torch.long))
    out["eb"] = torch.cat(eb)
    for key in EDGE_KEYS:
        out[key] = torch.cat([s[key] for s in samples]).long()
    out["yr"] = region_labels(out, [s["fixed"] for s in samples])
    if mask is not None:
        mask_vertices(out, mask, table.shape[0], samples)
    if table is not None:
        n_tok = out["tok"].numel()
        uniq, inv = torch.unique(torch.cat([out["tok"].reshape(-1), out["etok"]]), return_inverse=True)
        out["rows"] = table[uniq.clamp(max=table.shape[0] - 1)]
        out["hole"] = uniq == table.shape[0]
        if remap is not None:
            out["cidx"] = remap[uniq]
        out["tinv"] = inv[:n_tok].view(B, V, K)
        out["einv"] = inv[n_tok:]
        del out["tok"], out["etok"]
    return out


def to_device(batch, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}


def make_batches(samples, cfg, shuffle, rng=None, group=False):
    if group:
        by = {}
        for i, s in enumerate(samples):
            by.setdefault(s["name"].rsplit(":", 1)[0], []).append(i)
        units = list(by.values())
    else:
        units = [[i] for i in range(len(samples))]
    if shuffle:
        rng.shuffle(units)
    out = []
    for c in range(0, len(units), 256):
        part = sorted(units[c : c + 256], key=lambda u: max(samples[i]["V"] for i in u))
        cur = []
        for u in part:
            v = max(samples[i]["V"] for i in u)
            if cur and ((len(cur) + len(u)) * v**3 > cfg.batch_cost or len(cur) + len(u) > cfg.max_batch):
                out.append(cur)
                cur = []
            cur += u
        if cur:
            out.append(cur)
    if shuffle:
        rng.shuffle(out)
    return out
