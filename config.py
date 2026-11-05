import argparse
from dataclasses import dataclass, fields

HF_REPO = "ScottFredman/DecLens-Code"
HF_FILE = "model.pt"


@dataclass
class Cfg:
    llm: str = "Qwen/Qwen3.5-35B-A3B-Base"
    llm_dir: str = "cache/llm"
    cache: str = "cache/titan"
    runs: str = "runs"
    name: str = "run"
    data_file: str = "TitanVul.csv"
    valid_frac: float = 0.15
    test_frac: float = 0.15
    group_cap: int = 6
    n_workers: int = 8
    only: str = ""
    train_cache: str = ""
    valid_cache: str = ""
    extra_pairs: str = "ext/secvul_pairs/pairs.jsonl"
    extra_out: str = "extra"
    extra_max_date: str = ""
    safe_file: str = "PrimeVul_data/primevul_train.jsonl"
    safe_pool: int = 20000
    safe_out: str = "safe"
    safe_each: bool = False
    score_glob: str = ""
    hard_mode: str = "hard"
    hard_n: int = 12000
    hard_cap: int = 150
    hard_r: float = 0.5
    hard_out: str = "big_hard"
    hard_from: str = ""
    cwe_w: float = 0.0
    ord_graph: bool = True
    pair_upd: bool = True
    node_only: bool = False
    pair_parts: str = "node,mlp,oatt,iatt"
    tri_c: int = 32
    edge_var: bool = True
    node_pair: str = "both"
    pair_layers: int = 99
    edge_extra: str = ""
    edge_w: float = 0.0
    edge_cw: float = 8.0
    edge_types: str = "all"
    pair_dist: str = ""
    pair_share: bool = False
    node_deg: float = 0.0
    pair_zero: bool = False
    dist_k: int = 6
    dist_w: float = 0.0
    region_w: float = 0.0
    edge_var_norm: bool = False
    occ_w: int = 0
    occ_scale: float = 1.0
    node_ctx: float = 0.0
    union_p: float = 0.0
    ffn_only: bool = False
    hetero: bool = False
    f1_w: float = 0.0
    union_max: int = 100
    pair_alg: bool = False
    hub_recycle: bool = False
    attn_temp: bool = False
    pool_temp: bool = False
    twin_sep: float = 0.0
    sep_eps: float = 0.1
    region_pw: float = 2.0
    pair_ipa: bool = False
    pair_rel: bool = False
    rand_table: int = 0
    cwe_k: int = 16
    use_extra: str = ""
    extra_until: float = 1.0
    extra_cap: int = 0
    safe_n: int = 0

    P: int = 128
    X: int = 128
    f: int = 256
    n_heads: int = 8
    pair_heads: int = 0
    n_layers: int = 6
    n_passes: int = 3
    pass_min: int = 1
    use_rot: bool = True
    use_ord: bool = True
    use_delta: bool = True
    gate_attn: bool = False
    tok_min_count: int = 0
    tok_layers: int = 0
    tok_heads: int = 4
    tok_ff: int = 256
    tok_pool: str = "cls"
    drop: float = 0.0
    drop_tok: float = 0.0
    drop_layer: float = 0.0
    smooth: float = 0.0
    fixed_w: float = 1.0
    ord_w: float = 1.0
    off_w: float = 0.0
    hub_w: float = 0.5
    hub_pw: float = 3.0

    max_vertices: int = 256
    max_vertices_eval: int = 400
    max_tokens: int = 48
    train_cap: int = 256
    train_frac: float = 1.0
    small_v: int = 96
    big_keep: float = 0.5
    eval_cap: int = 256
    eval_n: int = 500
    final_n: int = 0
    skip_test: bool = False
    mc: int = 0

    lr: float = 1e-3
    weight_decay: float = 0.01
    epochs: int = 30
    steps: int = 0
    budget_min: float = 30.0
    warmup: int = 250
    lr_floor: float = 0.02
    clip: float = 1.0
    ema: float = 0.998
    eval_every: float = 0.25
    batch_cost: float = 3.0e7
    max_batch: int = 32
    amp: bool = True
    checkpointing: bool = True
    pos_weight: float = 0.0
    line_loss: bool = False
    graph_w: float = 0.5
    pair_w: float = 0.5
    gate: bool = False
    seed: int = 0

    overfit: int = 0
    limit: int = 0
    download: bool = False
    eval_only: bool = False
    select: str = "last"
    bench: bool = False
    neg_eval: str = ""
    neg_only: bool = False
    ckpt: str = ""
    init: str = ""
    hf: bool = False
    hf_repo: str = HF_REPO
    hf_file: str = HF_FILE
    mlm_vocab: int = 0
    mask_lo: float = 0.15
    mask_hi: float = 0.5
    mask_edges: bool = True
    del_max: float = 0.0
    pre_pools: str = "safe_ord,safe_ord2"
    pre_mon: int = 600


def as_bool(s):
    return str(s).lower() in ("1", "true", "yes", "y")


def parse(argv=None):
    ap = argparse.ArgumentParser()
    for fld in fields(Cfg):
        default = getattr(Cfg, fld.name)
        ap.add_argument("--" + fld.name, type=as_bool if fld.type is bool else fld.type, default=default)
    return Cfg(**vars(ap.parse_args(argv)))


def from_dict(d):
    names = {fld.name for fld in fields(Cfg)}
    kw = {k: v for k, v in d.items() if k in names}
    kw.setdefault("hub_w", 0.0)
    kw.setdefault("gate_attn", False)
    return Cfg(**kw)
