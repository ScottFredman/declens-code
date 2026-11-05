import math
import random
from dataclasses import replace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from data import HEADS, KINDS

ATT_CHUNK = 1 << 25
TOK_CHUNK = 512
NEG = float("-inf")


# >>>>>>>>>>>>>>>>>>>>
# Hop distance between the vertices of every graph of the batch. Adj [B, V, V], Adj_ij = 1 if the graph has the edge i -> j.
#   R_0 = I ,   R_k = R_{k-1} OR (R_{k-1} Adj > 0) ,   dist_ij = the first k with R_k[i, j] = 1 ,   dist_ij = K + 1 if no k <= K reaches j from i.
# R_k is the set of vertices that i reaches in at most k steps (the matrix product counts the walks of one more step and "> 0" keeps the existence).
# Example: path a -> b -> c, K = 3: dist_aa = 0, dist_ab = 1, dist_ac = 2, dist_ca = 4 (no way back). The distance of the undirected graph is the same
# function of max(Adj, Adj^T): two statements that read one declaration are 2 steps apart there, and unreachable along the arrows.
# <<<<<<<<<<<<<<<<<<<<
def hop_dist(adj, K):
    B, V, _ = adj.shape
    reach = torch.eye(V, dtype=torch.bool, device=adj.device).unsqueeze(0).repeat(B, 1, 1)
    dist = torch.full((B, V, V), K + 1, dtype=torch.long, device=adj.device)
    dist.masked_fill_(reach, 0)
    for k in range(1, K + 1):
        nxt = reach | (torch.bmm(reach.float(), adj) > 0)
        dist.masked_fill_(nxt & ~reach, k)
        reach = nxt
    return dist


# >>>>>>>>>>>>>>>>>>>>
# Shared-declaration features of the pairs, from the data edges only (the read edge d -> u and the write edge u -> d). Adj [B, V, V] holds these edges, Und = max(Adj, Adj^T),
# deg_d = sum_u Und_du (the number of vertices that touch d).
#   c^dir_ij = sum_d Adj_id Adj_dj          walks i -> d -> j along the arrows: i writes d and j reads d (a definition and its use)
#   c^und_ij = sum_d Und_id Und_dj          common neighbours: the statements i and j touch the same declaration d (the relation Sh of the labels, T^T T)
#   r_ij     = sum_d Und_id Und_dj / deg_d   the same count where a rare declaration (few users) weighs more than a loop counter that every line touches
# Example: d touched by 2 statements, e touched by 5; the two statements of d share d only: c^und = 1, r = 1/2; two of the five users of e: c^und = 1, r = 1/5.
# The classes are  min(c^dir, 3),  min(c^und, 3)  and  (r > 0) + (r > .09) + (r > .13) + (r > .2) + (r > .3) + (r > .45)  (0 .. 6; a lone shared declaration with
# 2 / 3 / 4 / 5-7 / 8-11 / 12 or more users gives 6 / 5 / 4 / 3 / 2 / 1); each class has a trainable row (N(0, 1)) and
# the three rows are added to the initial pair tensor. It is the product of two pair tensors (a triangle update of AlphaFold 2) written by hand on the data graph.
# <<<<<<<<<<<<<<<<<<<<
def share_feats(adj):
    und = torch.maximum(adj, adj.transpose(1, 2))
    deg = und.sum(2).clamp_min(1.0)
    c_dir = torch.bmm(adj, adj).clamp(max=3).long()
    c_und = torch.bmm(und, und).clamp(max=3).long()
    r = torch.bmm(und / deg.unsqueeze(1), und)
    rar = (r > 0).long() + (r > 0.09).long() + (r > 0.13).long() + (r > 0.2).long() + (r > 0.3).long() + (r > 0.45).long()
    return c_dir, c_und, rar


# >>>>>>>>>>>>>>>>>>>>
# Degree features of the vertices (centrality encoding of Graphormer). Six counts per vertex v, from the edges of the graph builder:
#   read edges leaving v (v is a declaration: its readers), read edges entering v (v is a statement: the declarations it reads),
#   write edges leaving v (a statement: the declarations it writes), write edges entering v (a declaration: its writers),
#   control edges leaving v (a head: the vertices it controls), control edges entering v (the heads that control it).
# Each count c is cut into one of 8 classes  (c > 0) + (c > 1) + (c > 2) + (c > 3) + (c > 5) + (c > 8) + (c > 15)  (0 .. 7); the type t (0 .. 5) and the class k choose
# the trainable row t * 8 + k (N(0, node_deg^2); six rows of N(0, 1) would outweigh the token vector, whose entries have the size 1), and the six rows are added to
# the vertex vector. Example: a declaration with 4 readers, 1 writer, nothing else.
# <<<<<<<<<<<<<<<<<<<<
def deg_classes(b, B, V):
    ek = b["ekind"]
    flat_src, flat_dst = b["eb"] * V + b["src"], b["eb"] * V + b["dst"]
    cnt = torch.zeros(6, B * V, device=ek.device)
    for t, (m, at) in enumerate(((ek == 1, flat_src), (ek == 1, flat_dst), (ek == 2, flat_src), (ek == 2, flat_dst), (ek == 0, flat_src), (ek == 0, flat_dst))):
        cnt[t].index_add_(0, at[m], torch.ones(int(m.sum()), device=ek.device))
    k = (cnt > 0).long() + (cnt > 1).long() + (cnt > 2).long() + (cnt > 3).long() + (cnt > 5).long() + (cnt > 8).long() + (cnt > 15).long()
    return k + 8 * torch.arange(6, device=ek.device).view(6, 1)


# >>>>>>>>>>>>>>>>>>>>
# Relative structure features of the vertices (node_ctx > 0). With n the number of scored vertices of the graph, V the number of vertices, o_v the order number of v,
# o_max the largest one, and for a declaration d the read edges d -> u and the write edges u -> d (E_d is their set, u the statement end):
#   pos_v = o_v / o_max ,   size = ln V / ln 256 ,
#   users_d = |E_d| / n ,  reads_d = (read edges of d) / n ,  writes_d = (write edges of d) / n ,  heads_d = (edges of E_d whose statement is a head) / n ,
#   first_d = min over E_d of o_u / o_max ,  last_d = max over E_d of o_u / o_max ,  span_d = last_d - first_d ,
# and 0 for the last six when the vertex is not a declaration. They are the shares and relative positions that a count (the degree classes, which hurt) leaves out; on the
# validation set users_d alone separates the critical declarations with AUC 0.76. A small network (9 -> 64 -> P, SiLU) maps them to a vector that is added to H.
# <<<<<<<<<<<<<<<<<<<<
def ctx_feats(b, B, V):
    vm = b["vmask"]
    n = b["scored"].sum(1).clamp_min(1).float()
    omax = (b["ord"].float() * vm).amax(1).clamp_min(1.0)
    pos = b["ord"].float() / omax.unsqueeze(1)
    size = (torch.log(vm.sum(1).float().clamp_min(1.0)) / math.log(256.0)).unsqueeze(1).expand(B, V)
    ek = b["ekind"]
    rd, wr = ek == 1, ek == 2
    use = rd | wr
    d = torch.where(rd, b["src"], b["dst"])
    u = torch.where(rd, b["dst"], b["src"])
    fd = (b["eb"] * V + d)[use]
    ones = torch.ones(len(fd), device=ek.device)
    cnt = torch.zeros(B * V, device=ek.device).index_add_(0, fd, ones)
    cr = torch.zeros(B * V, device=ek.device).index_add_(0, (b["eb"] * V + d)[rd], torch.ones(int(rd.sum()), device=ek.device))
    cw = torch.zeros(B * V, device=ek.device).index_add_(0, (b["eb"] * V + d)[wr], torch.ones(int(wr.sum()), device=ek.device))
    hd = use & (b["kind"][b["eb"], u] == 1)
    ch = torch.zeros(B * V, device=ek.device).index_add_(0, (b["eb"] * V + d)[hd], torch.ones(int(hd.sum()), device=ek.device))
    ou = b["ord"][b["eb"], u].float()[use]
    first = torch.full((B * V,), float("inf"), device=ek.device).scatter_reduce(0, fd, ou, "amin", include_self=True)
    last = torch.zeros(B * V, device=ek.device).scatter_reduce(0, fd, ou, "amax", include_self=True)
    isd = (cnt > 0).view(B, V)
    on = omax.unsqueeze(1)
    nn_ = n.unsqueeze(1)
    z = torch.zeros(B, V, device=ek.device)
    fr = torch.where(isd, first.view(B, V) / on, z)
    la = torch.where(isd, last.view(B, V) / on, z)
    feats = [pos, size, cnt.view(B, V) / nn_, cr.view(B, V) / nn_, cw.view(B, V) / nn_, ch.view(B, V) / nn_, fr, la, torch.where(isd, la - fr, z)]
    return torch.stack(feats, -1) * vm.unsqueeze(-1)


# >>>>>>>>>>>>>>>>>>>>
# Relation algebra of the graph (pair_alg). R_du = 1 for a read edge d -> u, W_ud = 1 for a write edge u -> d, C_hu = 1 for a control edge h -> u (h controls u); the
# products of these matrices count typed paths of two steps, the relations that a triangle update can compose:
#   flow_{u1 u2}   = (W R)      u1 writes a declaration that u2 reads (definition and use)
#   anti_{u1 u2}   = (R^T W^T)  u1 reads a declaration that u2 writes
#   rr_{u1 u2}     = (R^T R)    u1 and u2 read the same declaration
#   ww_{u1 u2}     = (W W^T)    u1 and u2 write the same declaration
#   guard_{h u}    = C_hu * (T T^T)_hu   with T = max(R^T, W) (T_ud = 1 when u touches d): h controls u and they touch a common declaration
#   rguard_{u h}   = guard transposed
#   dflow_{d d2}   = (R W)      declaration d is read by a statement that writes d2
#   cooc_{d d2}    = (R R^T) + (W^T W)   d and d2 are read, or written, by one statement
# Each count x is cut into the three indicators  [x >= 1], [x >= 2], [x >= 3]  (24 channels in all), and a linear map (24 -> P, rows N(0, 1)) adds them to the initial pair
# tensor. The guard channels are the typed form of "a condition on a variable that the line uses", the cue for a fixed version that a lexical guard edge could not give.
# <<<<<<<<<<<<<<<<<<<<
def alg_feats(b, B, V):
    dev = b["ekind"].device
    ek = b["ekind"]

    def mat(kind):
        m = torch.zeros(B * V * V, device=dev)
        sel = ek == kind
        m[((b["eb"] * V + b["src"]) * V + b["dst"])[sel]] = 1.0
        return m.view(B, V, V)

    R, W, C = mat(1), mat(2), mat(0)
    Rt, Wt = R.transpose(1, 2), W.transpose(1, 2)
    T = torch.maximum(Rt, W)
    share = torch.bmm(T, T.transpose(1, 2))
    chans = [torch.bmm(W, R), torch.bmm(Rt, Wt), torch.bmm(Rt, R), torch.bmm(W, Wt), C * share, (C * share).transpose(1, 2), torch.bmm(R, W), torch.bmm(R, Rt) + torch.bmm(Wt, W)]
    x = torch.stack(chans, -1)
    return torch.cat([(x >= 1).float(), (x >= 2).float(), (x >= 3).float()], -1)


def lin(i, o, bias=False):
    m = nn.Linear(i, o, bias=bias)
    nn.init.normal_(m.weight, 0.0, i**-0.5)
    if bias:
        nn.init.normal_(m.bias, 0.0, 1.0)
    return m


def gate_lin(p):
    m = nn.Linear(p, p, bias=True)
    nn.init.zeros_(m.weight)
    nn.init.ones_(m.bias)
    return m


def mm(x, m):
    return F.linear(x, m.weight.to(x.dtype), None if m.bias is None else m.bias.to(x.dtype))


def emb(n, p, zero_first=False):
    e = nn.Embedding(n, p, padding_idx=0 if zero_first else None)
    nn.init.normal_(e.weight, 0.0, 1.0)
    if zero_first:
        with torch.no_grad():
            e.weight[0].zero_()
    return e


# >>>>>>>>>>>>>>>>>>>>
# RMSNorm without parameters over the P coordinates of one vertex (or of one pair):
#   x_hat = x / sqrt(mean_p(x_p^2) + eps)
# F.rms_norm computes exactly this in one kernel. A layer calls it once for H and once for A;
# the copies H_hat, A_hat are cast to the compute dtype (fp16 on the GPU) and every sublayer
# of the layer reads these two copies, only the residual sums keep the full precision (fp32).
# <<<<<<<<<<<<<<<<<<<<
def rms(x, dtype):
    return F.rms_norm(x.float(), (x.shape[-1],), eps=1e-6).to(dtype)


# >>>>>>>>>>>>>>>>>>>>
# R^s_n is block diagonal with 2x2 rotations by the angle n * theta_k, theta_k = 10000^(-2(k-1)/s),
# k = 1..s/2. The matrix is never built: the coordinate pair (x_{2k-1}, x_{2k}) of a vector is
# turned directly,  (x0, x1) -> (x0 cos a - x1 sin a, x0 sin a + x1 cos a),  a = n * theta_k.
# angles(pos, s) returns cos a and sin a of shape pos.shape + (s/2,).
# Rotations add their angles, so (R_x)^T R_y = R_{y-x}: after turning q_i by ord_i and k_j by ord_j
# the product q_i . k_j depends on the order numbers only through ord_j - ord_i.
# <<<<<<<<<<<<<<<<<<<<
def angles(pos, s):
    k = torch.arange(s // 2, device=pos.device, dtype=torch.float32)
    a = pos.float().unsqueeze(-1) * 10000.0 ** (-2.0 * k / s)
    return a.cos(), a.sin()


def rotate(x, cos, sin):
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(-2)


class TokBlock(nn.Module):
    def __init__(self, P, heads, ff):
        super().__init__()
        self.heads, self.ff = heads, ff
        self.ln1 = nn.LayerNorm(P)
        self.ln2 = nn.LayerNorm(P)
        self.qkv = lin(P, 3 * P)
        self.o = lin(P, P)
        self.up = lin(P, 2 * ff)
        self.down = lin(ff, P)

    def forward(self, x, cos, sin, key, cdt):
        N, K, P = x.shape
        d = P // self.heads
        q, k, v = mm(self.ln1(x).to(cdt), self.qkv).view(N, K, 3, self.heads, d).unbind(2)
        q = rotate(q.float(), cos, sin).to(cdt)
        k = rotate(k.float(), cos, sin).to(cdt)
        sc = torch.einsum("nqhd,nkhd->nhqk", q, k).float() * d**-0.5
        sc = sc.masked_fill(~key[:, None, None, :], -1e4)
        w = torch.softmax(sc, dim=-1).to(cdt)
        o = torch.einsum("nhqk,nkhd->nqhd", w, v).reshape(N, K, P)
        x = x + mm(o, self.o).float()
        u = mm(self.ln2(x).to(cdt), self.up)
        return x + mm(F.silu(u[..., : self.ff]) * u[..., self.ff :], self.down).float()


class Embedder(nn.Module):
    def __init__(self, cfg, p_llm, n_vocab=0, sigma=1.0):
        super().__init__()
        P, X = cfg.P, cfg.X
        self.cfg = cfg
        self.sigma = sigma
        self.U_E = lin(p_llm, P)
        self.delta = nn.Embedding(n_vocab + 1, P, padding_idx=0) if n_vocab else None
        if self.delta is not None:
            nn.init.zeros_(self.delta.weight)
        self.hole = nn.Parameter(torch.randn(P))
        self.v_kind = emb(len(KINDS), P)
        self.v_sub = emb(len(HEADS) + 1, P, zero_first=True)
        if not cfg.node_only:
            self.e_kind = emb(3, P)
            if cfg.edge_extra:
                self.e_kind_x = emb(3, P)
            self.e_sub = emb(2, P)
            self.e_lab = emb(2, P)
            self.W_EV = lin(P, P)
            self.none = nn.Parameter(torch.randn(P))
            self.W_E = lin(X, P)
            self.W_EO = lin(P, X)
            self.W_EI = lin(P, X)
            self.W_ord = emb(65, P)
            if cfg.occ_w > 0:
                self.W_occ = nn.ModuleList([lin(P, P) for _ in range(2 * cfg.occ_w + 3)])
            if cfg.pair_dist:
                self.W_dir = emb(cfg.dist_k + 2, P)
                self.W_und = emb(cfg.dist_k + 2, P)
            if cfg.pair_alg:
                self.W_alg = nn.Linear(24, P, bias=False)
                nn.init.normal_(self.W_alg.weight, 0.0, 1.0)
            if cfg.pair_share:
                self.W_cd = emb(4, P)
                self.W_cu = emb(4, P)
                self.W_cr = emb(7, P)
        if cfg.node_ctx > 0:
            self.ctx = nn.Sequential(nn.Linear(9, 64), nn.SiLU(), nn.Linear(64, P))
        if cfg.node_deg:
            self.v_deg = emb(48, P)
            with torch.no_grad():
                self.v_deg.weight.mul_(cfg.node_deg)
        self.micro = cfg.tok_layers > 0
        if self.micro:
            assert P % cfg.tok_heads == 0 and (P // cfg.tok_heads) % 2 == 0 and cfg.tok_pool in ("cls", "mean")
            self.tok_blocks = nn.ModuleList([TokBlock(P, cfg.tok_heads, cfg.tok_ff) for _ in range(cfg.tok_layers)])
            self.tok_ln = nn.LayerNorm(P)
            self.cls = nn.Parameter(torch.randn(P))

    # >>>>>>>>>>>>>>>>>>>>
    # E_k = U_E V_L I_k: I_k is one-hot, so V_L I_k is the row of the frozen LLM table of the token
    # (a gather), then the trainable projection U_E [P, P_L] is applied. The table stays in the CPU
    # memory (it is up to 1 GB); the batch has only a few thousand different tokens, so collate
    # finds the different ids, copies only their rows to the batch ("rows") and gives every token
    # the index of its id (tinv for the tokens of the vertices, einv for the variables of the
    # edges). The rows are projected once per batch and every token takes the projected row of its
    # id. The id equal to the size of the table is <hole>, which has its own trainable vector
    # (N(0,1)) instead of U_E V_L I_k.
    # With the token correction (n_vocab > 0) every frequent token k has a trainable vector d_k
    # (zero at the start, index 0 = rare tokens, never trained) and
    #   E_k = U_E V_L I_k + sigma d_k ,   sigma = the standard deviation of the entries of V_L
    # (the scale of U_E V_L I_k at the start), so that one step of the optimiser moves d_k by a
    # fraction of the scale of the embedding.
    # <<<<<<<<<<<<<<<<<<<<
    def tok_embed(self, b, dt):
        e = F.linear(b["rows"].to(dt), self.U_E.weight.to(dt))
        if self.delta is not None:
            e = e + self.sigma * self.delta(b["cidx"]).to(dt)
        return torch.where(b["hole"].unsqueeze(-1), self.hole.to(dt), e)

    # >>>>>>>>>>>>>>>>>>>>
    # Vertex vector:  H = RMSNorm( sum_k R^P_k E_k ) + v_kind + v_subkind.
    # The k-th token of the vertex is turned by R^P_k (k counts from 0), the tokens of the
    # vertex are summed (padding tokens are masked), the sum is normalised, and the vectors of
    # the kind and of the subkind (the head kind, zero vector when there is none) are added.
    # Token dropout (training only): every real token leaves the sum with probability q = drop_tok,
    # independently of the others; the RMSNorm that follows removes the change of the scale.
    # <<<<<<<<<<<<<<<<<<<<
    def vertices(self, b, E):
        P = self.cfg.P
        tinv = b["tinv"]
        pos = torch.arange(tinv.shape[2], device=tinv.device)
        cos, sin = angles(pos, P)
        e = rotate(E[tinv].float(), cos, sin)
        keep = (pos < b["tlen"].unsqueeze(-1)).unsqueeze(-1)
        if self.training and self.cfg.drop_tok > 0:
            keep = keep & (torch.rand(keep.shape, device=keep.device) >= self.cfg.drop_tok)
        h = (e * keep).sum(2)
        out = F.rms_norm(h, (P,), eps=1e-6) + self.v_kind(b["kind"]) + self.v_sub(b["sub"])
        if self.cfg.node_deg:
            B, V = tinv.shape[0], tinv.shape[1]
            out = out + self.v_deg(deg_classes(b, B, V)).sum(0).view(B, V, P)
        if self.cfg.node_ctx > 0:
            B, V = tinv.shape[0], tinv.shape[1]
            out = out + self.ctx(ctx_feats(b, B, V)) * self.cfg.node_ctx
        return out

    # >>>>>>>>>>>>>>>>>>>>
    # Micro-transformer of a line (tok_layers N_t > 0); it replaces the rotated sum of the tokens and the rotation of
    # the variable token of an edge. The tokens of one line are x_k = RMSNorm(E_k), k = 1..n. With tok_pool = cls a learnt
    # vector c is put in front (position 0) and the tokens take the positions 1..n. All lines are processed in parallel,
    # the keys of padding tokens are masked, and N_t Pre-LN blocks follow:
    #   x <- x + W_O MHA(LN(x)) ,     x <- x + W_1( SiLU(W_2 LN(x)) * (W_3 LN(x)) )
    # MHA has N_h heads, d = P / N_h, and the query and the key of position m are turned by the rotation R^d_m (RoPE):
    #   S_mn = (R^d_m q_m) . (R^d_n k_n) / sqrt(d) = q_m . R^d_(n-m) k_n / sqrt(d)    only the distance of two tokens counts.
    # The last LN gives the token vectors T. The vertex vector is
    #   H = RMSNorm(T_0) + v_kind + v_subkind (cls) ,   H = RMSNorm(mean over the real tokens of T_k) + v_kind + v_subkind (mean).
    # The label of a read/write edge is W_EV T_k, T_k = output of the variable token k at the end vertex of the edge.
    # <<<<<<<<<<<<<<<<<<<<
    def micro_tokens(self, b, E, cdt):
        B, V, K = b["tinv"].shape
        P = self.cfg.P
        x = F.rms_norm(E[b["tinv"]].float(), (P,), eps=1e-6).reshape(B * V, K, P)
        keep = (torch.arange(K, device=x.device) < b["tlen"].unsqueeze(-1)).reshape(B * V, K)
        if self.training and self.cfg.drop_tok > 0:
            keep = keep & (torch.rand(keep.shape, device=keep.device) >= self.cfg.drop_tok)
        if self.cfg.tok_pool == "cls":
            x = torch.cat([self.cls.expand(B * V, 1, P), x], 1)
            keep = torch.cat([torch.ones(B * V, 1, dtype=torch.bool, device=keep.device), keep], 1)
        cos, sin = angles(torch.arange(x.shape[1], device=x.device), P // self.cfg.tok_heads)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        outs = []
        for i in range(0, x.shape[0], TOK_CHUNK):
            args = (x[i : i + TOK_CHUNK], keep[i : i + TOK_CHUNK], cos, sin, cdt)
            if torch.is_grad_enabled() and self.cfg.checkpointing:
                outs.append(checkpoint(self.micro_chunk, *args, use_reentrant=False))
            else:
                outs.append(self.micro_chunk(*args))
        return torch.cat(outs).view(B, V, -1, P), keep.view(B, V, -1)

    def micro_chunk(self, x, keep, cos, sin, cdt):
        for blk in self.tok_blocks:
            x = blk(x, cos, sin, keep, cdt)
        return self.tok_ln(x)

    def vertices_micro(self, b, T, keep):
        P = self.cfg.P
        if self.cfg.tok_pool == "cls":
            h = T[:, :, 0]
        else:
            w = keep.unsqueeze(-1).float()
            h = (T * w).sum(2) / w.sum(2).clamp_min(1.0)
        return F.rms_norm(h, (P,), eps=1e-6) + self.v_kind(b["kind"]) + self.v_sub(b["sub"])

    # >>>>>>>>>>>>>>>>>>>>
    # edge_var = False sets the label of every read/write edge to zero: the edge keeps its kind, its certainty and its place, and loses the name of the variable.
    # Ablation switches. edge_types = ctrl / data / none / extra / dataextra keeps only the control-flow edges (ekind 0) / only the read and write edges / no edge / only the derived edges (ekind > 2) / the read and write and the derived edges in the sum of
    # the edge terms below (the pairs without an edge get `none`). pair_upd = False removes every pair block: A stays the initial A0 and is
    # only read by the node blocks (as bias and for the pooling), nothing updates it.
    # Pair tensor at the start:
    #   A0_ij = W_E((W_EO H_i) * (W_EI H_j))                  Hadamard product of two projections
    #         + sum over edges i->j of (e_kind + e_sub + e_label)   or the vector `none` if there is no edge
    #         + W_ord onehot(d_ij),  d_ij = clip(ord_i - ord_j, -32, 32)   order of the two vertices
    # The label of a ctrl edge is the vector of T or F. The label of a read/write edge is
    # W_EV (R^P_k E_tok): the first token of the variable in the statement, turned by its position k.
    # The edges are summed with index_add_ into the cell (batch, i, j) of a flat [B*V*V, P] tensor;
    # `has` marks the cells that received at least one edge, the other cells get `none`.
    # <<<<<<<<<<<<<<<<<<<<
    # >>>>>>>>>>>>>>>>>>>>
    # Occurrence context of a read or write edge (occ_w = w > 0). The edge d -> u or u -> d is one occurrence of a variable in the line u, at the token position p
    # (epos). The tokens around it say how the variable is used: callee and argument position, comparison, index, size. With E_t the embedding of the token t,
    #   occ = sum_{o = -w..w} W_o E[tok_u(p + o)]  +  W_f0 E[tok_u(0)] + W_f1 E[tok_u(1)] ,
    # a token outside the line counts as 0; tok_u(0) and tok_u(1) are the first two tokens of the line (the callee or the keyword). The sum is scaled to the root mean
    # square occ_scale (RMSNorm), because the entries of E are about 0.03 (the size of the LLM table) while the kind and sub-kind rows of the edge have the size 1.
    # <<<<<<<<<<<<<<<<<<<<
    def occ(self, b, E):
        K = b["tinv"].shape[2]
        w = self.cfg.occ_w
        end = torch.where(b["ekind"] == 1, b["dst"], b["src"])
        n = b["tlen"][b["eb"], end]
        out = 0
        for W, o in zip(self.W_occ[: 2 * w + 1], range(-w, w + 1)):
            q = b["epos"] + o
            ok = ((q >= 0) & (q < n)).unsqueeze(-1)
            out = out + mm(E[b["tinv"][b["eb"], end, q.clamp(0, K - 1)]] * ok, W)
        for W, q in zip(self.W_occ[2 * w + 1 :], (0, 1)):
            ok = (n > q).unsqueeze(-1)
            out = out + mm(E[b["tinv"][b["eb"], end, torch.full_like(end, min(q, K - 1))]] * ok, W)
        return F.rms_norm(out.float(), (out.shape[-1],), eps=1e-6) * self.cfg.occ_scale

    def pairs(self, b, H0, E, cdt, T=None):
        B, V, P = H0.shape
        Hc = H0.to(cdt)
        prod = mm(Hc, self.W_EO).unsqueeze(2) * mm(Hc, self.W_EI).unsqueeze(1)
        A = mm(prod, self.W_E).float()
        if T is None:
            cos, sin = angles(b["epos"], P)
            var = F.linear(rotate(E[b["einv"]].float(), cos, sin), self.W_EV.weight)
            if not self.cfg.edge_var:
                var = torch.zeros_like(var)
            if self.cfg.edge_var_norm:
                var = F.rms_norm(var, (P,), eps=1e-6)
        else:
            end = torch.where(b["ekind"] == 1, b["dst"], b["src"])
            shift = 1 if self.cfg.tok_pool == "cls" else 0
            var = F.linear(T[b["eb"], end, b["epos"] + shift], self.W_EV.weight)
        isvar = (b["ekind"] == 1) | (b["ekind"] == 2)
        ev = self.e_kind(b["ekind"].clamp(max=2)) + self.e_sub(b["esub"])
        if self.cfg.edge_extra:
            ev = ev + torch.where((b["ekind"] > 2).unsqueeze(-1), self.e_kind_x((b["ekind"] - 3).clamp(min=0)), torch.zeros_like(ev))
        ev = ev + torch.where(isvar.unsqueeze(-1), var, self.e_lab(b["elab"]))
        if self.cfg.occ_w > 0 and T is None:
            ev = ev + torch.where(isvar.unsqueeze(-1), self.occ(b, E), torch.zeros_like(ev))
        flat = (b["eb"] * V + b["src"]) * V + b["dst"]
        if self.cfg.edge_types != "all":
            data = (b["ekind"] == 1) | (b["ekind"] == 2)
            use = {"ctrl": b["ekind"] == 0, "data": data, "none": b["ekind"] < 0, "extra": b["ekind"] > 2, "dataextra": data | (b["ekind"] > 2)}[self.cfg.edge_types]
            flat, ev = flat[use], ev[use]
        S = torch.zeros(B * V * V, P, device=H0.device)
        S.index_add_(0, flat, ev)
        has = torch.zeros(B * V * V, dtype=torch.bool, device=H0.device)
        has[flat] = True
        A = A + torch.where(has.unsqueeze(-1), S, self.none).view(B, V, V, P)
        if self.cfg.use_ord:
            d = (b["ord"].unsqueeze(2) - b["ord"].unsqueeze(1)).clamp(-32, 32) + 32
            A = A + self.W_ord(d)
        if self.cfg.pair_dist:
            use = (b["ekind"] <= 2) if self.cfg.pair_dist == "all" else (b["ekind"] == 1) | (b["ekind"] == 2)
            adj = torch.zeros(B * V * V, device=H0.device)
            adj[((b["eb"] * V + b["src"]) * V + b["dst"])[use]] = 1.0
            adj = adj.view(B, V, V)
            K = self.cfg.dist_k
            A = A + self.W_dir(hop_dist(adj, K)) + self.W_und(hop_dist(torch.maximum(adj, adj.transpose(1, 2)), K))
        if self.cfg.pair_alg:
            A = A + self.W_alg(alg_feats(b, B, V))
        if self.cfg.pair_share:
            use = (b["ekind"] == 1) | (b["ekind"] == 2)
            adj = torch.zeros(B * V * V, device=H0.device)
            adj[((b["eb"] * V + b["src"]) * V + b["dst"])[use]] = 1.0
            c_dir, c_und, rar = share_feats(adj.view(B, V, V))
            A = A + self.W_cd(c_dir) + self.W_cu(c_und) + self.W_cr(rar)
        return A

    def forward(self, b, cdt):
        E = self.tok_embed(b, cdt)
        if self.micro:
            T, keep = self.micro_tokens(b, E, cdt)
            H = self.vertices_micro(b, T, keep)
            return H, self.pairs(b, H, E, cdt, T)
        H = self.vertices(b, E)
        if self.cfg.node_only:
            return H, None
        return H, self.pairs(b, H, E, cdt)


class NodeBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        P, f = cfg.P, cfg.f
        self.cfg = cfg
        self.pool = not cfg.node_only and cfg.node_pair in ("both", "pool")
        self.bias = not cfg.node_only and cfg.node_pair in ("both", "bias")
        if self.pool:
            self.r = lin(P, 2)
            self.gate = lin(P, 2 * P, bias=True)
        if self.bias:
            self.ab = lin(P, 2 * cfg.n_heads)
        self.qkv = lin(P, 3 * P)
        self.up = lin(P, 2 * f)
        self.down = lin(f, P)
        if cfg.gate_attn:
            self.ga = gate_lin(P)
        self.ipa = cfg.pair_ipa and not cfg.node_only
        if self.ipa:
            self.ipa_o = nn.Parameter(torch.randn(cfg.n_heads, P, P // cfg.n_heads) * P**-0.5)
            self.ipa_i = nn.Parameter(torch.randn(cfg.n_heads, P, P // cfg.n_heads) * P**-0.5)
        self.rel = cfg.pair_rel and not cfg.node_only
        if self.rel:
            self.rk = lin(P, P)
        if cfg.attn_temp:
            self.lt = nn.Parameter(torch.zeros(cfg.n_heads))
        if cfg.pool_temp and self.pool:
            self.lp = nn.Parameter(torch.zeros(2))
        self.ffn = cfg.ffn_only
        self.het = cfg.hetero
        if self.het:
            self.qkv_d = lin(P, 3 * P)
            self.up_d = lin(P, 2 * f)
            self.down_d = lin(f, P)

    # >>>>>>>>>>>>>>>>>>>>
    # Node block, all sublayers read H_hat and A_hat of the layer; only the sum is sequential.
    # pair_rel (relative keys of Shaw et al. / Graphormer edge encoding): the pair gives each head a key vector of its own, kA_ij = W_k A_hat_ij [d], and the score gets
    #   S_ij += q_i . kA_ij / sqrt(d)   (q_i before the rotation: the order numbers are already in A_ij).
    # pair_ipa (the pair output of the invariant point attention of AlphaFold 2, o_j^pair = sum_i a_ij z_ij): with the attention weights a_ij = softmax_i(S_ij) of
    # the head n the pairs entering the receiver j are averaged, and the average is mapped to the head's d rows,
    #   o_j += W^O_n sum_i a^n_ij A_hat_ij + W^I_n sum_i a^n_ij A_hat_ji      (W [d, P]; pairs i -> j and j -> i)
    # so the edge content reaches the node with the weights of the attention itself, not with the separate softmax of the pooling m^O, m^I.
    # node_pair = pool / bias keeps only the pooling of the pairs into the node (the messages m^O, m^I) / only the bias of the attention scores. pair_layers = n
    # gives a pair block to the first n layers only; the later layers read the pair tensor of the last updated layer without updating it.
    # Node-only model (node_only = True): there is no pair tensor, not even its initial value A0 (no edge term, no product of two vertex vectors, no order
    # embedding of the pairs). The pooling is absent, H1 = H, and the score of the attention is S_ij = q_i . k_j / sqrt(d) with the rotation by the order numbers only;
    # the node block is then a transformer layer over the vertices, and the edges of the graph are not used at all.
    #
    # Pair -> node pooling.  m^O_i = sum_j softmax_j(r_O . A_hat_ij) A_hat_ij   (pairs leaving i)
    #                        m^I_i = sum_j softmax_j(r_I . A_hat_ji) A_hat_ji   (pairs entering i)
    # r_O, r_I are the two rows of self.r; padded vertices j get -inf before the softmax.
    # Gates g^I, g^O = sigmoid(W_g H_hat_i + b_g):   H1 = H + g^I * m^I + g^O * m^O.
    #
    # Attention with N_h heads, d = P / N_h. Q, K, V = W H_hat, cut into heads of d rows.
    # Q and K of vertex i are turned by R^d_{ord_i} (rotation). The score of the head n is
    #   S_ij = q_i . k_j / sqrt(d) + B_ij,   B_ij = a_1 A_hat_ij + a_2 A_hat_ji   (one number per head)
    # The softmax is over the sender i for every receiver j (column-wise), the output of the
    # receiver j is sum_i softmax_i(S_ij) v_i. The heads are put one under another: [P].
    # H2 = H1 + gamma (.) attention,  gamma_i = sigmoid(W_gamma H_hat_i + c_gamma)  (gate_attn; W_gamma [P, P] starts
    # at 0 and c_gamma [P] at 1, so every gate starts at sigmoid(1) = 0.731); without gate_attn H2 = H1 + attention.
    #
    # MLP (SwiGLU):  H_new = H2 + W_1( SiLU(W_2 H_hat) * (W_3 H_hat) ),  self.up holds W_2 and W_3.
    # <<<<<<<<<<<<<<<<<<<<
    def forward(self, H, Hh, Ah, vmask, cs):
        cfg = self.cfg
        B, V, P = H.shape
        Nh = cfg.n_heads
        d = P // Nh
        cdt = Hh.dtype
        keep = vmask.unsqueeze(1)
        if self.ffn:
            u = mm(Hh, self.up)
            return H + mm(F.silu(u[..., : cfg.f]) * u[..., cfg.f :], self.down).float()

        if Ah is None or not self.pool:
            H1 = H
        else:
            s = mm(Ah, self.r)
            if cfg.pool_temp:
                s = s * torch.exp(self.lp).to(s.dtype)
            so = s[..., 0].masked_fill(~keep, NEG)
            si = s[..., 1].transpose(1, 2).masked_fill(~keep, NEG)
            wo = torch.softmax(so.float(), dim=2).to(cdt)
            wi = torch.softmax(si.float(), dim=2).to(cdt)
            mO = torch.einsum("bij,bijp->bip", wo, Ah)
            mI = torch.einsum("bij,bjip->bip", wi, Ah)
            g = torch.sigmoid(mm(Hh, self.gate).float())
            H1 = H + g[..., :P] * mI.float() + g[..., P:] * mO.float()

        isd = cs[2] if len(cs) > 2 else None
        qkv = mm(Hh, self.qkv)
        if self.het:
            qkv = torch.where(isd.unsqueeze(-1), mm(Hh, self.qkv_d), qkv)
        q, k, v = qkv.view(B, V, 3, Nh, d).unbind(2)
        q0 = q.permute(0, 2, 1, 3)
        if cfg.use_rot:
            cos, sin = cs[0].unsqueeze(2), cs[1].unsqueeze(2)
            q = rotate(q.float(), cos, sin).to(cdt)
            k = rotate(k.float(), cos, sin).to(cdt)
        q, k, v = (t.permute(0, 2, 1, 3) for t in (q, k, v))
        sc = torch.einsum("bnid,bnjd->bnij", q, k) * d**-0.5
        if cfg.attn_temp:
            sc = sc * torch.exp(self.lt).view(1, -1, 1, 1).to(sc.dtype)
        if Ah is not None and self.bias:
            ab = mm(Ah, self.ab)
            sc = sc + ab[..., :Nh].permute(0, 3, 1, 2) + ab[..., Nh:].permute(0, 3, 2, 1)
        if Ah is not None and self.rel:
            kA = mm(Ah, self.rk).view(B, V, V, Nh, d)
            sc = sc + torch.einsum("bnid,bijnd->bnij", q0, kA) * d**-0.5
        sc = sc.masked_fill(~vmask[:, None, :, None], NEG)
        w = torch.softmax(sc.float(), dim=2).to(cdt)
        o = torch.einsum("bnid,bnij->bnjd", v, w).permute(0, 2, 1, 3).reshape(B, V, P)
        if Ah is not None and self.ipa:
            zo = torch.einsum("bnij,bijp->bnjp", w, Ah)
            zi = torch.einsum("bnij,bjip->bnjp", w, Ah)
            o = o + (torch.einsum("bnjp,npd->bjnd", zo, self.ipa_o.to(cdt)) + torch.einsum("bnjp,npd->bjnd", zi, self.ipa_i.to(cdt))).reshape(B, V, P)
        if cfg.gate_attn:
            o = o * torch.sigmoid(mm(Hh, self.ga))
        H2 = H1 + o.float()

        u = mm(Hh, self.up)
        if self.het:
            u = torch.where(isd.unsqueeze(-1), mm(Hh, self.up_d), u)
            act = F.silu(u[..., : cfg.f]) * u[..., cfg.f :]
            return H2 + torch.where(isd.unsqueeze(-1), mm(act, self.down_d), mm(act, self.down)).float()
        return H2 + mm(F.silu(u[..., : cfg.f]) * u[..., cfg.f :], self.down).float()


class PairBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        P, X, f = cfg.P, cfg.X, cfg.f
        self.cfg = cfg
        self.parts = set(cfg.pair_parts.split(","))
        self.nh = cfg.pair_heads or cfg.n_heads
        if "node" in self.parts:
            self.zo = lin(P, X)
            self.zi = lin(P, X)
            self.z = lin(X, P)
        if "oatt" in self.parts:
            self.oqkv = lin(P, 3 * P)
        if "iatt" in self.parts:
            self.iqkv = lin(P, 3 * P)
        if "oatt" in self.parts:
            self.bo = lin(P, self.nh)
        if "iatt" in self.parts:
            self.bi = lin(P, self.nh)
        if "mlp" in self.parts:
            self.up = lin(P, 2 * f)
            self.down = lin(f, P)
        self.gated = cfg.gate_attn
        if self.gated:
            self.gao = gate_lin(P)
            self.gai = gate_lin(P)
        for t in ("tri_out", "tri_in"):
            if t in self.parts:
                setattr(self, t + "_ab", lin(P, 4 * cfg.tri_c))
                setattr(self, t + "_o", lin(cfg.tri_c, P))
                setattr(self, t + "_g", lin(P, P))
        self.zero = cfg.pair_zero
        if self.zero:
            if "oatt" in self.parts:
                self.oo = lin(P, P)
            if "iatt" in self.parts:
                self.io = lin(P, P)
            for name in ("z", "down", "oo", "io", "tri_out_o", "tri_in_o"):
                if hasattr(self, name):
                    nn.init.zeros_(getattr(self, name).weight)

    # >>>>>>>>>>>>>>>>>>>>
    # Attention along one axis of the pair tensor, N_h heads of d = P / N_h.
    # Xc [B, R, V, P]: R sequences (R rows h of A_hat for the O-attention, R columns h for the
    # I-attention), V pairs in each. Q, K, V = W Xc, the score of the head n between the sender i
    # and the receiver j is  S_ij = q_i . k_j / sqrt(d) + B_ij,  where B_ij = b A_hat_ij is built
    # from the pair (i, j) of the two vertices and is the same for all sequences. The softmax is
    # over the sender i, the output of the receiver j is sum_i softmax_i(S_ij) v_i, the heads are
    # put one under another. The fused kernel F.scaled_dot_product_attention computes
    #   softmax_s( query . key / sqrt(d) + mask ) value   over the keys s
    # so the receiver j is its query (the K projection), the senders i are its keys (the Q
    # projection) and values, and mask[j, i] = B_ij; padded senders get -1e4 in the mask,
    # which is the same as removing them from the softmax.
    # <<<<<<<<<<<<<<<<<<<<
    def attn(self, Xc, qkv, bias, vmask):
        B, R, V, P = Xc.shape
        Nh = self.nh
        d = P // Nh
        Vp = (V + 7) // 8 * 8
        x = mm(Xc, qkv).view(B * R, V, 3, Nh, d)
        q, k, v = (x[:, :, i].transpose(1, 2) for i in range(3))
        mask = bias.transpose(-1, -2) + (~vmask).to(bias.dtype)[:, None, None, :] * -1e4
        buf = torch.empty(B, R, Nh, V, Vp, device=Xc.device, dtype=bias.dtype)
        buf[..., :V] = mask.unsqueeze(1)
        o = F.scaled_dot_product_attention(k, q, v, attn_mask=buf.view(B * R, Nh, V, Vp)[..., :V])
        return o.transpose(1, 2).reshape(B, R, V, P)

    # >>>>>>>>>>>>>>>>>>>>
    # Pair block, all terms read H_hat and A_hat of the layer and are added to A; the terms present are chosen by pair_parts:
    #   A_new = A + NodePair + gamma^O (.) PairAttn_O + gamma^I (.) PairAttn_I + PairMLP + TriOut + TriIn
    # NodePair_ij = Z((Z_O H_hat_i) * (Z_I H_hat_j))      Hadamard product, direction i -> j kept        (part node)
    # PairAttn_O: for every row h of A the pairs (h, i) are the sequence, the result goes to A_hj.       (part oatt)
    # PairAttn_I: for every column h of A the pairs (i, h) are the sequence, the result goes to A_jh.    (part iatt)
    # The gates belong to the pair that receives the result (gate_attn):
    #   gamma^O_ij = sigmoid(W^O_gamma A_hat_ij + c^O_gamma),   gamma^I_ij = sigmoid(W^I_gamma A_hat_ij + c^I_gamma),
    # W [P, P] start at 0 and c [P] at 1; without gate_attn both gates are 1.
    # PairMLP_ij = SwiGLU(A_hat_ij).                                                                     (part mlp)
    # Triangle updates (AlphaFold 2, algorithms 11 and 12, without the layer norms; the sum is divided by the number n of real vertices instead).
    # With c = tri_c channels, a_ik = (W_1 A_hat_ik) * sigmoid(W_2 A_hat_ik) and b_ik = (W_3 A_hat_ik) * sigmoid(W_4 A_hat_ik),
    #   TriOut_ij = g_ij * W_o( (1/n) sum_k a_ik * b_jk ) ,     TriIn_ij = g_ij * W_o( (1/n) sum_k a_ki * b_kj ) ,     g_ij = sigmoid(W_g A_hat_ij),
    # k runs over the real vertices. The pair (i, j) is updated from the two pairs that close a triangle with a third vertex k:
    # i->k and j->k (out) or k->i and k->j (in). On a graph it composes relations: two read edges from the same definition k tell that i and j use it.
    # Everything but the triangles is computed in chunks of rows so that the attention scores of a chunk
    # (B * rows * N_h * V * V numbers) stay below ATT_CHUNK.
    # pair_zero (the "final" initialisation of AlphaFold 2): the output matrix of every update starts at 0 (W_z of NodePair, W_down of the MLP, W_o of the triangles) and the
    # two attentions get an output matrix of their own (W_oo, W_io, also 0 at the start), so every pair block is the identity map at the start of training and
    # grows from there; the pair tensor stays A0 until the updates learn something useful, instead of receiving unit-size random sums from the first step.
    # <<<<<<<<<<<<<<<<<<<<
    def tri(self, name, Ah, vmask, outgoing):
        ab = mm(Ah, getattr(self, name + "_ab"))
        c = ab.shape[-1] // 4
        a = ab[..., :c] * torch.sigmoid(ab[..., c : 2 * c])
        b = ab[..., 2 * c : 3 * c] * torch.sigmoid(ab[..., 3 * c :])
        k = vmask.to(a.dtype)
        n = k.sum(1).clamp_min(1.0).view(-1, 1, 1, 1)
        if outgoing:
            o = torch.einsum("bikc,bjkc->bijc", a * k[:, None, :, None], b)
        else:
            o = torch.einsum("bkic,bkjc->bijc", a * k[:, :, None, None], b)
        return torch.sigmoid(mm(Ah, getattr(self, name + "_g"))) * mm(o / n, getattr(self, name + "_o"))

    def forward(self, A, Ah, Hh, vmask):
        B, V, _, P = A.shape
        f = self.cfg.f
        rc = max(1, ATT_CHUNK // (B * self.nh * V * V))
        node, mlp, oatt, iatt = ("node" in self.parts, "mlp" in self.parts, "oatt" in self.parts, "iatt" in self.parts)
        if node:
            zo, zi = mm(Hh, self.zo), mm(Hh, self.zi)
        if oatt:
            bo = mm(Ah, self.bo).permute(0, 3, 1, 2)
        if iatt:
            bi = mm(Ah, self.bi).permute(0, 3, 1, 2)
        rows, cols = [], []
        for r0 in range(0, V, rc) if (node or mlp or oatt or iatt) else ():
            r1 = min(V, r0 + rc)
            Ac = Ah[:, r0:r1]
            row = 0
            if node:
                row = row + mm(zo[:, r0:r1].unsqueeze(2) * zi.unsqueeze(1), self.z)
            if mlp:
                u = mm(Ac, self.up)
                row = row + mm(F.silu(u[..., :f]) * u[..., f:], self.down)
            if oatt:
                oa = self.attn(Ac, self.oqkv, bo, vmask)
                if self.zero:
                    oa = mm(oa, self.oo)
                if self.gated:
                    oa = oa * torch.sigmoid(mm(Ac, self.gao))
                row = row + oa
            if node or mlp or oatt:
                rows.append(row)
            if iatt:
                Ar = Ah[:, :, r0:r1].transpose(1, 2)
                ia = self.attn(Ar, self.iqkv, bi, vmask)
                if self.zero:
                    ia = mm(ia, self.io)
                if self.gated:
                    ia = ia * torch.sigmoid(mm(Ar, self.gai))
                cols.append(ia.transpose(1, 2))
        upd = 0
        if rows:
            upd = upd + torch.cat(rows, 1)
        if cols:
            upd = upd + torch.cat(cols, 2)
        for t, outgoing in (("tri_out", True), ("tri_in", False)):
            if t in self.parts:
                upd = upd + self.tri(t, Ah, vmask, outgoing)
        return A + upd.float()


class Layer(nn.Module):
    def __init__(self, cfg, rho, final):
        super().__init__()
        self.final = final
        self.drop = cfg.drop
        self.node = NodeBlock(cfg)
        self.pair = None if final else PairBlock(cfg)
        self.Y = nn.Parameter(torch.randn(cfg.P) * math.sqrt(rho / (cfg.n_layers * cfg.P)))
        self.Y2 = None
        if cfg.region_w > 0:
            self.Y2 = nn.Parameter(torch.randn(cfg.P) * math.sqrt(rho / (cfg.n_layers * cfg.P)))

    # >>>>>>>>>>>>>>>>>>>>
    # One layer: H_hat = RMSNorm(H), A_hat = RMSNorm(A) once, then the node block and the pair
    # block read them. After the layer the readout is updated:
    #   Delta_new = Delta + H_hat_new . Y,   H_hat_new = RMSNorm(H_new)   (Y [P] is trainable, N(0, rho/(N_l P))).
    # The last layer has no pair block: the readout uses only H, and the next pass gets its
    # input through a stop gradient, so a pair block there could never receive a gradient.
    # The last layer returns A_hat (the normalised A it has just computed) in place of A; this is
    # the A_hat that is passed to the next pass, so recycling costs no extra RMSNorm of A.
    # Residual dropout (training only): the whole update of a block is thinned before it is added,
    #   H_new = H + m (.) (N(H) - H) / (1 - q) ,   A_new = A + m (.) (Pr(A) - A) / (1 - q) ,
    # m_c ~ Bernoulli(1 - q) independently for every coordinate c, q = drop.
    # <<<<<<<<<<<<<<<<<<<<
    def forward(self, H, A, D, vmask, cos, sin, cdt, isd=None):
        Hh = rms(H, cdt)
        Ah = None if A is None else rms(A, cdt)
        H_new = self.node(H, Hh, Ah, vmask, (cos, sin, isd))
        A_new = Ah if self.final else self.pair(A, Ah, Hh, vmask)
        if self.training and self.drop > 0:
            H_new = H + F.dropout(H_new - H, self.drop)
            if not self.final:
                A_new = A + F.dropout(A_new - A, self.drop)
        if self.Y2 is not None:
            hn = rms(H_new, torch.float32)
            return H_new, A_new, D + torch.stack([(hn * self.Y).sum(-1), (hn * self.Y2).sum(-1)], -1)
        return H_new, A_new, D + (rms(H_new, torch.float32) * self.Y).sum(-1)


class Model(nn.Module):
    def __init__(self, cfg, p_llm, rho, n_vocab=0, sigma=1.0):
        super().__init__()
        assert cfg.P % cfg.n_heads == 0 and (cfg.P // cfg.n_heads) % 2 == 0 and cfg.P % 2 == 0 and cfg.n_layers >= 2
        self.cfg = cfg
        self.embed = Embedder(cfg, p_llm, n_vocab, sigma)
        self.layers = nn.ModuleList([Layer(cfg, rho, t == cfg.n_layers - 1 or not cfg.pair_upd or cfg.node_only or t >= cfg.pair_layers) for t in range(cfg.n_layers)])
        self.u_delta = nn.Parameter(torch.randn(cfg.P))
        if cfg.hub_w > 0:
            self.u_hub = nn.Parameter(torch.randn(cfg.P) * cfg.P**-0.5)
            self.b_hub = nn.Parameter(torch.zeros(1))
        if cfg.hub_recycle:
            assert cfg.hub_w > 0
            self.u_hub_in = nn.Parameter(torch.randn(cfg.P) * cfg.P**-0.5)
        if cfg.graph_w > 0:
            self.g_att = nn.Parameter(torch.randn(cfg.P) * cfg.P**-0.5)
            self.g_out = nn.Parameter(torch.randn(cfg.P) * cfg.P**-0.5)
            self.g_bias = nn.Parameter(torch.zeros(1))
        if cfg.cwe_w > 0:
            assert cfg.graph_w > 0
            self.cwe_head = nn.Linear(cfg.P, cfg.cwe_k + 1)
            nn.init.normal_(self.cwe_head.weight, 0.0, cfg.P**-0.5)
            nn.init.zeros_(self.cwe_head.bias)
        if cfg.edge_w > 0:
            assert not cfg.node_only
            self.edge_head = nn.Linear(cfg.P, 4)
            nn.init.normal_(self.edge_head.weight, 0.0, cfg.P**-0.5)
            nn.init.zeros_(self.edge_head.bias)
        if cfg.dist_w > 0:
            assert not cfg.node_only
            self.dist_head = nn.Linear(cfg.P, cfg.dist_k + 2)
            nn.init.normal_(self.dist_head.weight, 0.0, cfg.P**-0.5)
            nn.init.zeros_(self.dist_head.bias)
        if cfg.mlm_vocab > 0:
            self.mlm_dense = nn.Linear(cfg.P, cfg.P)
            self.mlm_out = nn.Linear(cfg.P, cfg.mlm_vocab + 1)
            for m in (self.mlm_dense, self.mlm_out):
                nn.init.normal_(m.weight, 0.0, cfg.P**-0.5)
                nn.init.zeros_(m.bias)

    # >>>>>>>>>>>>>>>>>>>>
    # Stochastic depth (training only): layer t (t = 1..N_l, not the last one) is skipped, H, A and Delta pass through
    # it unchanged, with probability  q t / N_l ,  q = drop_layer.
    # Hub head (auxiliary, hub_w > 0): a logit per vertex, read from the last layer of the last pass,
    #   hub_logit_v = u_hub . H_hat_v + b_hub ,
    # trained with the weighted BCE on the declaration vertices only (z_d of prepare.label_pair); it is not used by the score.
    # Recycling. One pass = embedding + all layers, Delta starts from 0 in every pass.
    # In the passes after the first one the results of the previous pass are added to the input:
    #   H0 <- H0 + H_hat_prev + tanh|Delta_prev| u_delta ,    A0 <- A0 + A_hat_prev
    # (A_hat_prev is the normalised pair tensor before the last layer, see Layer.)
    # (S = tanh^2(Delta) is even in Delta, so the sign of Delta is not passed.)
    # Only the last pass has gradients, the earlier passes run without them (stop gradient).
    # The embedding (H0, A0) does not depend on the pass, so it is computed once; the earlier
    # passes read its detached copy, the last pass reads the copy with the graph.
    # The returned Delta [B, V] is the one of the last pass; S = tanh^2(Delta).
    # With the graph head (graph=True) the model also returns one logit G per graph, read from the
    # last layer of the last pass: with h_v = H_hat_v of the last layer,
    #   w = softmax_v(g_att . h_v) over the vertices of the graph,  z = sum_v w_v h_v,  G = g_out . z + g_bias,
    # an attention pooling of the graph into one vector and one number. sigmoid(G) is the probability
    # that the graph is the vulnerable version; the loss multiplies S of every line by it.
    # Edge head (edge_w > 0; the distogram of AlphaFold 2 in our graph): the last pair tensor A_hat of the last pass gives the logits of the four
    # classes of every pair of real vertices (i, j), i != j: 0 no edge, 1 control, 2 read, 3 write,  e_ij = W_e A_hat_ij + b_e . The label is the type of
    # the edge i -> j of the graph builder (the later one when there are two). The loss is the cross entropy with the weight edge_cw on the three
    # edge classes and 1 on "no edge" (edges are a few percent of the pairs), averaged over the weights of the pairs, times edge_w. It asks the pair
    # tensor to know the graph; with edge_types = none the input has no edge, and the loss tells whether the pair tensor can rebuild it from the code.
    # Distance head (dist_w > 0; the distogram of AlphaFold 2 with the hop distance of the graph in place of the distance in space): the last pair tensor gives
    # the logits of the K + 2 classes of the directed hop distance (hop_dist of the graph builder's edges: 0 .. K, K + 1 = farther or not reachable),
    # d_ij = W_d A_hat_ij + b_d , for every ordered pair of different real vertices; the loss is the mean cross entropy times dist_w. The one-step pairs are the
    # edges that the pair tensor is given, the pairs of 2 .. K steps are what the triangles i -> k -> j compose: the loss asks the pair stack to do that work.
    # Raw feed-forward model (ffn_only): the node block is its SwiGLU sublayer alone, H_new = H + W_1(SiLU(W_2 H_hat) * (W_3 H_hat)); no vertex reads another vertex, so every line
    # is scored from its own tokens (the rotated sum of its token embeddings, the kind and the sub-kind) and nothing else. With node_only there is no pair tensor either.
    # Heterogeneous node block (hetero): the declarations (kinds decl, param, external, alloc) and the statements (all other kinds) are two kinds of vertex of the bipartite
    # read/write graph, as in the relational and heterogeneous graph networks; the declarations get their own query/key/value matrix and their own SwiGLU matrices,
    #   qkv_v = W_qkv^{type(v)} H_hat_v ,   H_new,v = H2_v + W_down^{type(v)} ( SiLU(W_2^{type(v)} H_hat_v) * (W_3^{type(v)} H_hat_v) ) ,
    # the attention itself and the pair bias stay shared, so the two types still attend to each other.
    # Temperatures (attn_temp, pool_temp): the score of the node attention gets a learned factor per head, S_ij -> exp(t_n) S_ij, and the two pooling scores r_O . A_hat_ij,
    # r_I . A_hat_ji get one factor each, exp(t_O), exp(t_I); all t start at 0 (temperature 1), so a sharper or flatter softmax is a change of one number per head.
    # Hub recycling (hub_recycle): the hub probability of every vertex in the previous pass, q_v = sigmoid(u_hub . H_hat_v + b_hub), re-enters the next pass,
    #   H0 <- H0 + q_v u_in ,
    # a belief that the next pass can use: the critical declarations of a function occur together in the lines of the fix, so a vertex next to a likely hub is more likely
    # to be one (collective inference, as the recycled Delta does for the lines).
    # Region head (region_w > 0): a second readout of the same layers, Delta^R_new = Delta^R + H_hat_new . Y^R, with its own score S^R = tanh^2(Delta^R). It is trained on the
    # region label y_r of data.region_labels (the same label for the vulnerable and the fixed version of a function), so a line that the fix region contains is a positive
    # in both twins, where the line score S is trained on y (a positive in one twin, a negative in the other). The recycling reads Delta of the line score only.
    # Weakness-type head (cwe_w > 0): the same pooled vector z gives K + 1 logits, c = W_c z + b_c, for the K most frequent CWE classes of the
    # training pairs and "other"; the loss  cwe_w * CE(c, class of the function)  is taken for the graphs that have a CWE label (both
    # versions of a pair carry the weakness of the pair). It is a training signal only; the line scores do not read it.
    # <<<<<<<<<<<<<<<<<<<<
    def forward(self, b, n_passes=1, graph=False):
        cfg = self.cfg
        vmask = b["vmask"]
        B, V = vmask.shape
        cdt = torch.float16 if (cfg.amp and vmask.is_cuda) else torch.float32
        cos, sin = angles(b["ord"], cfg.P // cfg.n_heads)
        isd = None
        if cfg.hetero:
            kd = b["kind"]
            isd = (kd == 2) | (kd == 5) | (kd == 6) | (kd == 7)
        H0, A0 = self.embed(b, cdt)
        prev = None
        D = None
        for r in range(n_passes):
            last = r == n_passes - 1
            grad = last and torch.is_grad_enabled()
            with torch.set_grad_enabled(grad):
                H, A = (H0, A0) if grad else (H0.detach(), None if A0 is None else A0.detach())
                if prev is not None:
                    Hp, Ap, Dp = prev
                    H = H + Hp
                    if cfg.use_delta:
                        H = H + torch.tanh((Dp[..., 0] if cfg.region_w > 0 else Dp).abs()).unsqueeze(-1) * self.u_delta
                    if cfg.hub_recycle:
                        H = H + torch.sigmoid((Hp * self.u_hub).sum(-1) + self.b_hub).unsqueeze(-1) * self.u_hub_in
                    if A is not None:
                        A = A + Ap.float()
                D = torch.zeros(B, V, 2, device=H.device) if cfg.region_w > 0 else torch.zeros(B, V, device=H.device)
                for t, layer in enumerate(self.layers):
                    if self.training and cfg.drop_layer > 0 and not layer.final and random.random() < cfg.drop_layer * (t + 1) / cfg.n_layers:
                        continue
                    args = (H, A, D, vmask, cos, sin, cdt, isd)
                    if grad and cfg.checkpointing:
                        H, A, D = checkpoint(layer, *args, use_reentrant=False)
                    else:
                        H, A, D = layer(*args)
                if not last:
                    prev = (rms(H, torch.float32), A, D)
        if cfg.twin_sep > 0:
            self.last_hv = rms(H, torch.float32)
        if cfg.region_w > 0:
            self.last_region = D[..., 1]
            D = D[..., 0]
        if cfg.hub_w > 0:
            self.last_hub = (rms(H, torch.float32) * self.u_hub).sum(-1) + self.b_hub
        if cfg.edge_w > 0 or cfg.dist_w > 0:
            self.last_pair = A
        if cfg.mlm_vocab > 0:
            self.last_h = rms(H, torch.float32)
        if not graph:
            return D
        h = rms(H, torch.float32)
        att = (h * self.g_att).sum(-1).masked_fill(~vmask, NEG)
        z = (torch.softmax(att, dim=1).unsqueeze(-1) * h).sum(1)
        if cfg.cwe_w > 0:
            self.last_cwe = self.cwe_head(z)
        return D, (z * self.g_out).sum(-1) + self.g_bias

    # >>>>>>>>>>>>>>>>>>>>
    # Masked-vertex head (mlm_vocab = N > 0). It reads h_v = H_hat_v of the last layer of the last pass for the masked
    # vertices v in M (mmask) and gives the logits of the N frequent token types and of the class "other":
    #   z_v = W_2 SiLU(W_1 h_v + b_1) + b_2 ,    p_v = softmax(z_v)   [N + 1].
    # <<<<<<<<<<<<<<<<<<<<
    def mlm_logits(self, mmask):
        return self.mlm_out(F.silu(self.mlm_dense(self.last_h[mmask])))


# >>>>>>>>>>>>>>>>>>>>
# Loss of one batch:  L = -(1/G) sum_g (1/|V_s^g|) sum_{v in V_s^g} ( w y_v log S_v + (1 - y_v) log(1 - S_v) ),
# S = tanh^2(Delta). With a = |Delta| (clamped to >= 1e-6), in fp32, both logs are computed from a
# directly, so that nothing saturates:
#   log S      = 2 log tanh a = 2 ( log(1 - e^{-2a}) - log(1 + e^{-2a}) )     (log(1 - e^{-2a}) = log(-expm1(-2a)))
#   log(1 - S) = -2 log cosh a = -2 ( a + log(1 + e^{-2a}) - log 2 )
# With the graph head the probability of a line is the product  S_v = sigmoid(G) tanh^2(Delta_v)  and
#   log S_v      = log sigmoid(G) + log tanh^2(Delta_v)
#   log(1 - S_v) = log( (1 - sigmoid(G)) + sigmoid(G) (1 - tanh^2(Delta_v)) )
#                = logaddexp( log sigmoid(-G), log sigmoid(G) + log(1 - tanh^2(Delta_v)) )
# and the loss gets the term  lambda * BCE(G, y_g)  with y_g = 1 for the vulnerable version of the
# function and 0 for the fixed one. When both versions of a function are in the batch (twins), the
# term  mu * softplus(G_fixed - G_vulnerable)  = -mu log sigmoid(G_vulnerable - G_fixed)  asks the
# vulnerable version to get the larger logit.
# The sum over the vertices is masked to the scored ones, divided by their number in the graph,
# and the graphs of the batch are averaged. With per_line the sum over all scored vertices of the
# batch is divided by their total number instead, so that every line has the same weight.
# log_scores returns log S_v and log(1 - S_v); the threshold scan ranks the lines by log S_v.
# Offset penalty (training only, off_w = lambda): with G_b, G_a the logits of the two versions of one function,
#   softplus(G_a - G_b) does not change when both get the same function offset a(f), so G is learnt up to a(f);
#   L_off = lambda * mean_pairs( ((G_b + G_a) / 2)^2 ) / ( s2 + 1e-6 )  pins a(f) to 0 relative to the version difference;
#   s2 is a running average (momentum 0.99, start 1) of mean_pairs( (G_b - G_a)^2 ) with no gradient, so shrinking all
#   logits does not lower the penalty and a batch with a small difference cannot blow it up.
# Label smoothing (training only): y is replaced by clip(y, e, 1 - e), e = smooth.
# Fixed-version weight (training only): the loss of a graph is multiplied by  c = fixed_w  when the graph is the
# fixed version of a pair (the hard negatives, which are copies of the vulnerable function), by  c = ord_w  when it is
# a function of ordinary code (an all-negative graph without a twin) and by 1 otherwise.
# Graph mask (training only, ord_graph = False): the term lambda * BCE(G, y_g) is averaged over the graphs that are not ordinary code. An
# ordinary graph has y_g = 0 like a fixed version, and the graph head can lower its loss on thousands of them by telling TitanVul-like code
# from ordinary code, which both versions of a pair share, instead of one version of a function from the other.
# Without the gate (gate=False) the lines keep S_v = tanh^2(Delta_v) in the loss, the graph head is trained
# only by the two graph terms, and at evaluation the lines are ranked by  log S_v + gamma log sigmoid(G)
# with gamma chosen on the validation set.
# <<<<<<<<<<<<<<<<<<<<
def log_scores(delta, g=None):
    a = delta.float().abs().clamp_min(1e-6)
    e = torch.exp(-2.0 * a)
    log_s = 2.0 * (torch.log(-torch.expm1(-2.0 * a)) - torch.log1p(e))
    log_1s = -2.0 * (a + torch.log1p(e) - math.log(2.0))
    if g is None:
        return log_s, log_1s
    lg = F.logsigmoid(g.float()).unsqueeze(-1)
    return log_s + lg, torch.logaddexp(F.logsigmoid(-g.float()).unsqueeze(-1), lg + log_1s)


def tanh2_loss(delta, y, scored, w, per_line=False, g=None, y_graph=None, g_w=0.0, twins=None, pair_w=0.0, gate=True, smooth=0.0, weights=None, off_w=0.0, off_scale=None, gmask=None):
    log_s, log_1s = log_scores(delta, g if gate else None)
    if smooth > 0:
        y = y.clamp(smooth, 1.0 - smooth)
    nll = -(w * y * log_s + (1.0 - y) * log_1s)
    m = scored.float()
    if weights is None:
        weights = torch.ones(nll.shape[0], device=nll.device)
    if per_line:
        loss = (nll * m * weights.unsqueeze(1)).sum() / m.sum().clamp_min(1.0)
    else:
        loss = (((nll * m).sum(1) / m.sum(1).clamp_min(1.0)) * weights).mean()
    if g is not None and g_w > 0:
        if gmask is None:
            loss = loss + g_w * F.binary_cross_entropy_with_logits(g.float(), y_graph.float())
        elif gmask.any():
            loss = loss + g_w * F.binary_cross_entropy_with_logits(g.float()[gmask], y_graph.float()[gmask])
    if g is not None and pair_w > 0 and twins is not None and len(twins) > 0:
        loss = loss + pair_w * F.softplus(g.float()[twins[:, 1]] - g.float()[twins[:, 0]]).mean()
    if g is not None and off_w > 0 and twins is not None and len(twins) > 0:
        gv, gf = g.float()[twins[:, 0]], g.float()[twins[:, 1]]
        scale = (gv - gf).detach().pow(2).mean() if off_scale is None else off_scale
        loss = loss + off_w * (0.5 * (gv + gf)).pow(2).mean() / (scale + 1e-6)
    return loss


# >>>>>>>>>>>>>>>>>>>>
# Masked-vertex loss. The tokens t_v1..t_vn of every masked vertex v in M are the targets of the one distribution p_v of the
# head, each with the class c(t_vk) (c maps a token to its type among the N most frequent ones, the others to "other"):
#   L_mlm = - (1 / sum_{v in M} n_v) sum_{v in M} sum_{k=1..n_v} log p_v[c(t_vk)] .
# Over p_v the sum for one vertex is smallest at the bag of its tokens, q_vc = #{k : c(t_vk) = c} / n_v, where it equals
# n_v H(q_v); H(q_v) > 0, so L_mlm does not go to 0 and is read against the baselines p = the frequencies of the types in the
# corpus (unigram) and p = the frequencies among the vertices of the same kind.
# <<<<<<<<<<<<<<<<<<<<
def mlm_loss(logits, cls, real):
    lp = F.log_softmax(logits.float(), dim=-1)
    return -(lp.gather(1, cls) * real.float()).sum() / real.float().sum().clamp_min(1.0)


# >>>>>>>>>>>>>>>>>>>>
# Ensemble of K models. Every member gives log S_k for every line; the probability of the ensemble is
#   S = (1/K) sum_k S_k ,   log S = logsumexp_k(log S_k) - log K .
# The module returns the Delta with tanh^2(Delta) = S, so that log_scores and the threshold scan work unchanged:
#   Delta = atanh(sqrt(S)) = (1/2) ( log(1 + sqrt(S)) - log(1 - sqrt(S)) ) ,   log(1 - sqrt(S)) = log(-expm1(log(S) / 2)) .
# <<<<<<<<<<<<<<<<<<<<
def mean_delta(logs):
    half = 0.5 * (torch.logsumexp(logs, 0) - math.log(logs.shape[0]))
    return 0.5 * (torch.log1p(half.exp()) - torch.log((-torch.expm1(half)).clamp_min(1e-13)))


class Ensemble(torch.nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = torch.nn.ModuleList(models)
        self.cfg = replace(models[0].cfg, graph_w=0.0)

    def forward(self, b, n_passes=1, graph=False):
        return mean_delta(torch.stack([log_scores(m(b, n_passes), None)[0] for m in self.models]))


# >>>>>>>>>>>>>>>>>>>>
# Test-time averaging over K stochastic passes of one model with its dropout switched on (token dropout
# and residual dropout): K independent masks give K probabilities S_k per line, and the module returns the
# Delta of their mean, exactly as the Ensemble does.
# <<<<<<<<<<<<<<<<<<<<
class MC(torch.nn.Module):
    def __init__(self, model, k):
        super().__init__()
        self.model = model
        self.k = k
        self.cfg = replace(model.cfg, graph_w=0.0)

    def forward(self, b, n_passes=1, graph=False):
        self.model.train()
        logs = torch.stack([log_scores(self.model(b, n_passes), None)[0] for _ in range(self.k)])
        self.model.eval()
        return mean_delta(logs)
