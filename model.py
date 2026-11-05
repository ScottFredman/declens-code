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


def share_feats(adj):
    und = torch.maximum(adj, adj.transpose(1, 2))
    deg = und.sum(2).clamp_min(1.0)
    c_dir = torch.bmm(adj, adj).clamp(max=3).long()
    c_und = torch.bmm(und, und).clamp(max=3).long()
    r = torch.bmm(und / deg.unsqueeze(1), und)
    rar = (r > 0).long() + (r > 0.09).long() + (r > 0.13).long() + (r > 0.2).long() + (r > 0.3).long() + (r > 0.45).long()
    return c_dir, c_und, rar


def deg_classes(b, B, V):
    ek = b["ekind"]
    flat_src, flat_dst = b["eb"] * V + b["src"], b["eb"] * V + b["dst"]
    cnt = torch.zeros(6, B * V, device=ek.device)
    for t, (m, at) in enumerate(((ek == 1, flat_src), (ek == 1, flat_dst), (ek == 2, flat_src), (ek == 2, flat_dst), (ek == 0, flat_src), (ek == 0, flat_dst))):
        cnt[t].index_add_(0, at[m], torch.ones(int(m.sum()), device=ek.device))
    k = (cnt > 0).long() + (cnt > 1).long() + (cnt > 2).long() + (cnt > 3).long() + (cnt > 5).long() + (cnt > 8).long() + (cnt > 15).long()
    return k + 8 * torch.arange(6, device=ek.device).view(6, 1)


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


def rms(x, dtype):
    return F.rms_norm(x.float(), (x.shape[-1],), eps=1e-6).to(dtype)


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

    def tok_embed(self, b, dt):
        e = F.linear(b["rows"].to(dt), self.U_E.weight.to(dt))
        if self.delta is not None:
            e = e + self.sigma * self.delta(b["cidx"]).to(dt)
        return torch.where(b["hole"].unsqueeze(-1), self.hole.to(dt), e)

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

    def mlm_logits(self, mmask):
        return self.mlm_out(F.silu(self.mlm_dense(self.last_h[mmask])))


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


def mlm_loss(logits, cls, real):
    lp = F.log_softmax(logits.float(), dim=-1)
    return -(lp.gather(1, cls) * real.float()).sum() / real.float().sum().clamp_min(1.0)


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
