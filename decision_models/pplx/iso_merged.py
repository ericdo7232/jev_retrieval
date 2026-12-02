"""Isolated-mode attention for the package's fast path without per-question key copies.

In isolated mode (pplx_decider/fast.py, protocol v4) a request is one sequence: the state, then every question block.
Full-attention queries of the state attend to the whole sequence; each block's queries attend to the state and to
the block itself. The package computes the block part by gathering, for every block, a copy of the state's keys and
values next to the block's own (`kidx`), so memory and time grow with questions x state tokens: 49.5 GiB for one
stage-3 request, which is why decision_rag splits such requests into parts that each re-read the whole state.

Here the block part is two attentions merged by their log-sum-exps, which is exact (softmax over a union of key sets):
  A  every block of a request against that request's state, as one varlen group per request (no copy: the state's
     keys are shared by all its blocks);
  B  every block against its own keys.
  out = (exp(lse_A) out_A + exp(lse_B) out_B) / (exp(lse_A) + exp(lse_B)).
The same for the pruned last layer (one query per block, at its marker). Linear-attention layers are untouched (the
package already runs them without copies).

install(fast_module) patches the module's `_attention` and `last_layer_at` once; the new versions fall back to the
originals unless `enabled(True)` is set, so the package as shipped stays available in the same process.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_STATE = {"on": False, "fast": None, "orig_attention": None, "orig_last": None}


def enabled(on=None):
    """Read, or set, whether the merged attention is used (for isolated packs only)."""
    if on is not None:
        _STATE["on"] = bool(on)
    return _STATE["on"]


def _layout(iso):
    """Varlen boundaries for the merged attention, computed once per pack and cached in the package's iso dict."""
    e = iso.get("_merged")
    if e is not None:
        return e
    dev = iso["state_idx"].device
    state_lens = iso["cu_state_cpu"].diff()
    block_lens = iso["cu_block_cpu"].diff()
    unit = iso["block_unit"].cpu()
    n = len(state_lens)
    blocks_per_unit = torch.zeros(n, dtype=torch.long).index_add_(0, unit, torch.ones_like(unit))
    block_tokens = torch.zeros(n, dtype=torch.long).index_add_(0, unit, block_lens)
    cum = lambda x: F.pad(x.cumsum(0), (1, 0)).to(dev, torch.int32)  # noqa: E731
    e = {
        "cu_unit": cum(state_lens + block_tokens), "max_unit": int((state_lens + block_tokens).max()),
        "cu_state": cum(state_lens), "max_state": int(state_lens.max()),
        "cu_unit_blocks": cum(block_tokens), "max_unit_blocks": int(block_tokens.max()) if len(unit) else 0,
        "cu_block": cum(block_lens), "max_block": int(block_lens.max()) if len(unit) else 0,
        "cu_unit_markers": cum(blocks_per_unit), "max_unit_markers": int(blocks_per_unit.max()) if len(unit) else 0,
        "cu_one": torch.arange(len(unit) + 1, dtype=torch.int32, device=dev),
        "n_blocks": len(unit),
    }
    iso["_merged"] = e
    return e


def _varlen(*args, lse=False, **kw):
    fast = _STATE["fast"]
    if lse:
        from torch.nn.attention.varlen import AuxRequest
        return fast._varlen(*args, return_aux=AuxRequest(lse=True), **kw)
    return fast._varlen(*args, **kw)


def _merge(out_a, lse_a, out_b, lse_b):
    """Combine two attentions over disjoint key sets. out: (T, H, D); lse: (H, T)."""
    lse = torch.logaddexp(lse_a, lse_b)
    w_a = torch.exp(lse_a - lse).transpose(0, 1)[..., None]
    w_b = torch.exp(lse_b - lse).transpose(0, 1)[..., None]
    return (out_a.float() * w_a + out_b.float() * w_b).to(out_a.dtype)


def _blocks(q, k, v, iso, e, scale, gqa, cu_q_a, max_q_a, cu_q_b, max_q_b):
    """Block queries q against their request's state (A, grouped per request by cu_q_a) and their own block's keys
    (B, grouped per block by cu_q_b), merged. k, v: every token of the pack."""
    si, bi = iso["state_idx"], iso["block_idx"]
    kw = dict(scale=scale, window_size=(-1, -1), enable_gqa=gqa)
    out_a, lse_a = _varlen(q, k[si], v[si], cu_q_a, e["cu_state"], max_q_a, e["max_state"], lse=True, **kw)
    out_b, lse_b = _varlen(q, k[bi], v[bi], cu_q_b, e["cu_block"], max_q_b, e["max_block"], lse=True, **kw)
    return _merge(out_a, lse_a, out_b, lse_b)


@torch.compiler.disable
def attention(q, k, v, scale):
    iso = _STATE["fast"]._PACK.get("iso")
    if not _STATE["on"] or iso is None:
        return _STATE["orig_attention"](q, k, v, scale)
    q, k, v = (x[0].transpose(0, 1) for x in (q, k, v))  # (1, H, T, D) -> (T, H, D)
    e, gqa = _layout(iso), k.shape[1] != q.shape[1]
    si, bi = iso["state_idx"], iso["block_idx"]
    out = torch.empty_like(q)
    # state queries: the whole request (state and every block), one varlen group per request; no copy
    out[si] = _varlen(q[si], k, v, e["cu_state"], e["cu_unit"], e["max_state"], e["max_unit"], scale=scale,
                      window_size=(-1, -1), enable_gqa=gqa)
    if e["n_blocks"]:
        out[bi] = _blocks(q[bi], k, v, iso, e, scale, gqa, e["cu_unit_blocks"], e["max_unit_blocks"],
                          e["cu_block"], e["max_block"])
    return out.unsqueeze(0)


@torch.compiler.disable
def _last_attention(q, k, v, cu_q, cu_k, max_q, max_k, kidx, scale, gqa):
    iso = _STATE["fast"]._PACK.get("iso")
    if not _STATE["on"] or kidx is None or iso is None:
        if kidx is not None:
            k, v = k[kidx], v[kidx]
        return _STATE["fast"]._varlen(q, k, v, cu_q, cu_k, max_q, max_k, scale=scale, window_size=(-1, -1),
                                      enable_gqa=gqa)
    e = _layout(iso)
    # one query per block (its marker), in block order: A per request against the state, B each against its block
    return _blocks(q, k, v, iso, e, scale, gqa, e["cu_unit_markers"], e["max_unit_markers"], e["cu_one"], 1)


def last_layer_at(layer, h, cos, sin, sel, cu_q, max_q, cu_k, max_k, kidx=None):
    """The package's last_layer_at with the attention call routed through _last_attention."""
    fast = _STATE["fast"]
    attn = layer.self_attn
    x = layer.input_layernorm(h)
    length, hd, n = x.shape[1], attn.head_dim, sel.shape[0]
    key = attn.k_norm(attn.k_proj(x).view(1, length, -1, hd)).transpose(1, 2)
    value = attn.v_proj(x).view(1, length, -1, hd).transpose(1, 2)
    query, gate = torch.chunk(attn.q_proj(x[:, sel]).view(1, n, -1, hd * 2), 2, dim=-1)
    gate = gate.reshape(1, n, -1)
    query = attn.q_norm(query).transpose(1, 2)
    query, _ = fast.apply_rotary_pos_emb(query, query, cos[:, sel], sin[:, sel])
    _, key = fast.apply_rotary_pos_emb(key, key, cos, sin)
    q, k, v = (t[0].transpose(0, 1).contiguous() for t in (query, key, value))
    out = _last_attention(q, k, v, cu_q, cu_k, max_q, max_k, kidx, attn.scaling, k.shape[1] != q.shape[1])
    out = attn.o_proj(out.reshape(1, n, -1) * torch.sigmoid(gate))
    hs = h[:, sel] + out
    return hs + layer.mlp(layer.post_attention_layernorm(hs))


def install(fast):
    """Patch pplx_decider.fast (once; before the Decider is built, since FastPath compiles last_layer_at)."""
    if getattr(fast, "_iso_merged", False):
        return
    _STATE.update(fast=fast, orig_attention=fast._attention, orig_last=fast.last_layer_at)
    fast._attention = attention
    fast.last_layer_at = last_layer_at
    fast._iso_merged = True
