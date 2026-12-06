# Copyright VAGO Solutions. Licensed under the Apache License, Version 2.0 (see LICENSE).
# From VAGOsolutions/SauerkrautLM-MoEdernColBERT-1.5M (revision 9d360b8), unmodified.
"""Fused Triton inference kernel for the MoEdernBERT Mixture-of-Experts layers."""
import os
import types
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

if _HAS_TRITON:
    def _cfgs():
        if os.environ.get("MOEDERN_TRITON_TUNE", "") != "voll":
            return [triton.Config({"BN": bn, "BK": bk}, num_warps=w, num_stages=st)
                    for bn, bk, w, st in ((128, 64, 8, 3), (64, 64, 4, 3), (128, 32, 4, 3), (64, 32, 4, 4))]
        c = []
        for bn, bk, w, st in ((64, 32, 4, 3), (64, 32, 4, 4), (64, 64, 4, 3), (64, 64, 4, 4), (64, 64, 8, 3),
                              (128, 32, 4, 3), (128, 32, 4, 4), (128, 32, 8, 3), (128, 64, 4, 3), (128, 64, 8, 3),
                              (128, 64, 8, 2), (128, 128, 8, 2), (64, 128, 4, 2), (256, 32, 8, 3), (256, 64, 8, 2),
                              (256, 32, 8, 4)):
            c.append(triton.Config({"BN": bn, "BK": bk}, num_warps=w, num_stages=st))
        return c

    @triton.jit
    def _gelu(x):
        return 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))

    @triton.autotune(configs=_cfgs(), key=["D", "H", "BM", "IEEE", "EMU"])
    @triton.jit
    def _gateup_kernel(x_ptr, wg_ptr, wu_ptr, h_ptr, ord_ptr, be_ptr, br_ptr, bn_ptr,
                       D, H, TK, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, IEEE: tl.constexpr, EMU: tl.constexpr):
        b = tl.program_id(0)
        pn = tl.program_id(1)
        n = tl.load(bn_ptr + b)
        if n == 0:
            return
        e = tl.load(be_ptr + b).to(tl.int64)
        r0 = tl.load(br_ptr + b)
        om = tl.arange(0, BM)
        mm = om < n
        r = r0 + om
        sh = r >= TK
        o = tl.load(ord_ptr + r, mask=mm & (~sh), other=0)
        tok = tl.where(sh, r - TK, o // K).to(tl.int64)
        on = pn * BN + tl.arange(0, BN)
        nm = on < H
        ag = tl.zeros((BM, BN), dtype=tl.float32)
        au = tl.zeros((BM, BN), dtype=tl.float32)
        wbase = e * D * H
        for k in range(0, D, BK):
            ok = k + tl.arange(0, BK)
            km = ok < D
            a = tl.load(x_ptr + tok[:, None] * D + ok[None, :], mask=mm[:, None] & km[None, :], other=0.0)
            wp = wbase + ok[:, None] * H + on[None, :]
            wm = km[:, None] & nm[None, :]
            wg = tl.load(wg_ptr + wp, mask=wm, other=0.0)
            wu = tl.load(wu_ptr + wp, mask=wm, other=0.0)
            if IEEE:
                ag = tl.dot(a, wg, ag, input_precision="ieee")
                au = tl.dot(a, wu, au, input_precision="ieee")
            else:
                ag = tl.dot(a, wg, ag)
                au = tl.dot(a, wu, au)
        if EMU:
            dt = h_ptr.dtype.element_ty
            ag = ag.to(dt).to(tl.float32)
            au = au.to(dt).to(tl.float32)
            hv = (_gelu(ag).to(dt).to(tl.float32) * au)
        else:
            hv = _gelu(ag) * au
        rows = r.to(tl.int64)
        tl.store(h_ptr + rows[:, None] * H + on[None, :], hv.to(h_ptr.dtype.element_ty),
                 mask=mm[:, None] & nm[None, :])

    @triton.autotune(configs=_cfgs(), key=["D", "H", "BM", "IEEE", "EMU"])
    @triton.jit
    def _down_kernel(h_ptr, wd_ptr, y_ptr, tw_ptr, ord_ptr, be_ptr, br_ptr, bn_ptr,
                     D, H, TK, K, NSLOT, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, IEEE: tl.constexpr, EMU: tl.constexpr):
        b = tl.program_id(0)
        pn = tl.program_id(1)
        n = tl.load(bn_ptr + b)
        if n == 0:
            return
        e = tl.load(be_ptr + b).to(tl.int64)
        r0 = tl.load(br_ptr + b)
        om = tl.arange(0, BM)
        mm = om < n
        r = r0 + om
        rows = r.to(tl.int64)
        on = pn * BN + tl.arange(0, BN)
        nm = on < D
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        wbase = e * H * D
        for k in range(0, H, BK):
            ok = k + tl.arange(0, BK)
            km = ok < H
            a = tl.load(h_ptr + rows[:, None] * H + ok[None, :], mask=mm[:, None] & km[None, :], other=0.0)
            w = tl.load(wd_ptr + wbase + ok[:, None] * D + on[None, :], mask=km[:, None] & nm[None, :], other=0.0)
            if IEEE:
                acc = tl.dot(a, w, acc, input_precision="ieee")
            else:
                acc = tl.dot(a, w, acc)
        sh = r >= TK
        o = tl.load(ord_ptr + r, mask=mm & (~sh), other=0).to(tl.int64)
        wt = tl.load(tw_ptr + o, mask=mm & (~sh), other=1.0).to(tl.float32)
        wt = tl.where(sh, 1.0, wt)
        tok = tl.where(sh, r - TK, o // K).to(tl.int64)
        slot = tl.where(sh, K, o % K)
        dst = tok * NSLOT + slot
        if EMU:
            dt = y_ptr.dtype.element_ty
            acc = acc.to(dt).to(tl.float32) * wt.to(dt).to(tl.float32)[:, None]
        else:
            acc = acc * wt[:, None]
        tl.store(y_ptr + dst[:, None] * D + on[None, :], acc.to(y_ptr.dtype.element_ty),
                 mask=mm[:, None] & nm[None, :])

    @triton.jit
    def _hist_kernel(fe_ptr, cnt_ptr, N, E: tl.constexpr, BLK: tl.constexpr):
        o = tl.program_id(0) * BLK + tl.arange(0, BLK)
        ids = tl.load(fe_ptr + o, mask=o < N, other=E)
        for e in tl.static_range(E):
            tl.atomic_add(cnt_ptr + e, tl.sum((ids == e).to(tl.int32), axis=0))

    @triton.jit
    def _table_kernel(cnt_ptr, be_ptr, br_ptr, bn_ptr, T, E: tl.constexpr, NS: tl.constexpr,
                      BM: tl.constexpr, NBP: tl.constexpr):
        b = tl.arange(0, NBP)
        be = tl.zeros((NBP,), dtype=tl.int32)
        br = tl.zeros((NBP,), dtype=tl.int32)
        bn = tl.zeros((NBP,), dtype=tl.int32)
        bacc = 0
        cacc = 0
        for e in tl.static_range(E + NS):
            if e < E:
                c = tl.load(cnt_ptr + e).to(tl.int32)
            else:
                c = T
            nb = (c + BM - 1) // BM
            j = b - bacc
            sel = (b >= bacc) & (b < bacc + nb)
            be = tl.where(sel, e, be)
            br = tl.where(sel, cacc + j * BM, br)
            bn = tl.where(sel, tl.minimum(BM, c - j * BM), bn)
            bacc += nb
            cacc += c
        tl.store(be_ptr + b, be)
        tl.store(br_ptr + b, br)
        tl.store(bn_ptr + b, bn)

    @triton.jit
    def _reduce_kernel(y_ptr, o_ptr, D, S: tl.constexpr, K: tl.constexpr, BD: tl.constexpr, EMU: tl.constexpr):
        t = tl.program_id(0).to(tl.int64)
        od = tl.arange(0, BD)
        m = od < D
        acc = tl.zeros((BD,), dtype=tl.float32)
        for k in tl.static_range(S):
            v = tl.load(y_ptr + (t * S + k) * D + od, mask=m, other=0.0).to(tl.float32)
            acc += v
            if EMU:
                if (k == K - 1) or (k == S - 1):
                    acc = acc.to(o_ptr.dtype.element_ty).to(tl.float32)
        tl.store(o_ptr + t * D + od, acc.to(o_ptr.dtype.element_ty), mask=m)


BITNAH = True


def _bm_for(T, K, E):
    avg = T * K / E
    return 128 if avg >= 384 else (64 if avg >= 48 else 16)


def _vorbereiten(self):
    ps = [self.W_gate, self.W_up, self.W_down]
    if self.shared_up is not None:
        ps += [self.shared_gate.weight, self.shared_up.weight, self.shared_down.weight]
    schluessel = tuple((p.data_ptr(), p.dtype, p._version) for p in ps)
    if getattr(self, "_mt_schluessel", None) == schluessel:
        return
    wg, wu, wd = self.W_gate.detach(), self.W_up.detach(), self.W_down.detach()
    self._mt_shared = self.shared_up is not None and self.shared_up.weight.shape[0] == self.expert_dim
    if self._mt_shared:
        wg = torch.cat([wg, self.shared_gate.weight.detach().t()[None]], 0)
        wu = torch.cat([wu, self.shared_up.weight.detach().t()[None]], 0)
        wd = torch.cat([wd, self.shared_down.weight.detach().t()[None]], 0)
    self._W_gate_c, self._W_up_c, self._W_down_c = wg.contiguous(), wu.contiguous(), wd.contiguous()
    self._mt_schluessel = schluessel


def triton_verfuegbar(self, hidden_states):
    return (_HAS_TRITON and not self.training and hidden_states.is_cuda
            and os.environ.get("MOEDERN_TRITON", "1") != "0"
            and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and type(self.act).__name__ == "GELUActivation"
            and (self.shared_up is None or self.shared_up.weight.shape[0] == self.expert_dim))


def moe_triton_forward(self, hidden_states, attention_mask=None):
    if not triton_verfuegbar(self, hidden_states):
        return self._orig_forward(hidden_states, attention_mask)
    return triton_moe(self, hidden_states)


def triton_moe(self, hidden_states):
    _vorbereiten(self)
    shp = hidden_states.shape
    x = hidden_states.reshape(-1, self.hidden).contiguous()
    T, D = x.shape
    E, K, H = self.num_routed_experts, self.top_k, self.expert_dim
    NS = 1 if self._mt_shared else 0
    dev = x.device
    ieee = x.dtype == torch.float32
    emu = BITNAH and x.dtype != torch.float32
    probs = F.softmax(self.router(x), dim=-1)
    tw, ti = probs.topk(K, dim=-1)
    tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-9)).reshape(-1)
    fe = ti.reshape(-1)
    order = torch.argsort(fe, stable=True)
    counts = torch.zeros(E, device=dev, dtype=torch.int32)
    _hist_kernel[(triton.cdiv(T * K, 1024),)](fe, counts, T * K, E=E, BLK=1024)
    BM = _bm_for(T, K, E)
    TK = T * K
    nb_max = (TK + T * NS + BM - 1) // BM + E + NS
    NBP = triton.next_power_of_2(nb_max)
    tab = torch.empty(3, NBP, device=dev, dtype=torch.int32)
    _table_kernel[(1,)](counts, tab[0], tab[1], tab[2], T, E=E, NS=NS, BM=BM, NBP=NBP)
    be, row0, nrows = tab[0], tab[1], tab[2]
    R = TK + T * NS
    h = torch.empty(R, H, device=dev, dtype=x.dtype)
    y = torch.empty(T * (K + NS), D, device=dev, dtype=x.dtype)
    g1 = lambda meta: (nb_max, triton.cdiv(H, meta["BN"]))
    _gateup_kernel[g1](x, self._W_gate_c, self._W_up_c, h, order, be, row0, nrows, D, H, TK, K, BM=BM, IEEE=ieee, EMU=emu)
    g2 = lambda meta: (nb_max, triton.cdiv(D, meta["BN"]))
    _down_kernel[g2](h, self._W_down_c, y, tw, order, be, row0, nrows, D, H, TK, K, K + NS, BM=BM, IEEE=ieee, EMU=emu)
    out = torch.empty_like(x)
    _reduce_kernel[(T,)](y, out, D, S=K + NS, K=K, BD=triton.next_power_of_2(D), EMU=emu)
    return self.dropout(out).reshape(shp)


def patch_moe_triton(model):
    n = 0
    for mod in model.modules():
        if type(mod).__name__ == "HybridMoEFFN":
            if not hasattr(mod, "_orig_forward"):
                mod._orig_forward = mod.forward
            mod.forward = types.MethodType(moe_triton_forward, mod)
            n += 1
    print(f"[moe_triton] Triton-Pfad in {n} MoE-Schichten aktiv (Triton={_HAS_TRITON})", flush=True)
    return n
