"""CPU tests of pplx/iso_merged.py: the merged isolated attention equals the package's copy-based one.

FlashAttention's varlen kernel is CUDA-only, so both run on a reference varlen kernel (per-group softmax in float32)
installed in place of pplx_decider.fast._varlen; this checks the layout and the log-sum-exp merge, not the kernel.
The kernel itself is checked on the GPU at startup by decision_rag's PplxDecider (mode "isolated-fast").
Needs a protocol v4 checkpoint's small files in PPLX_TEST_CKPT (Flash v1.3), like test_fp8.py.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "pplx"))
from test_fp8 import CKPTS, tiny_model  # noqa: E402

V4 = [c for c in CKPTS if (Path(c) / "source" / "src" / "pplx_decider" / "fast.py").exists()
      and "_isolated_layout" in (Path(c) / "source" / "src" / "pplx_decider" / "fast.py").read_text()]


def ref_varlen(q, k, v, cu_q, cu_k, max_q, max_k, *, return_aux=None, scale=None, window_size=(-1, -1),
               enable_gqa=False):
    """Noncausal attention per group, like FlashAttention's varlen (GQA: query head h uses kv head h // groups)."""
    rep = q.shape[1] // k.shape[1]
    outs, lses = [], []
    for i in range(len(cu_q) - 1):
        qs = q[int(cu_q[i]):int(cu_q[i + 1])].double()
        ks = k[int(cu_k[i]):int(cu_k[i + 1])].double().repeat_interleave(rep, 1)
        vs = v[int(cu_k[i]):int(cu_k[i + 1])].double().repeat_interleave(rep, 1)
        s = torch.einsum("qhd,khd->hqk", qs, ks) * scale
        lses.append(s.logsumexp(-1))
        outs.append(torch.einsum("hqk,khd->qhd", s.softmax(-1), vs))
    out = torch.cat(outs).to(q.dtype)
    if return_aux is not None and return_aux.lse:
        return out, torch.cat(lses, dim=1).float()
    return out


@pytest.fixture(params=V4 or [None], ids=lambda c: Path(c).name if c else "none")
def fast(request):
    if request.param is None:
        pytest.skip("set PPLX_TEST_CKPT to a protocol v4 checkpoint's small files (Flash v1.3)")
    from scorer import import_package
    import_package(request.param)
    import pplx_decider.fast as fast
    import iso_merged
    iso_merged.install(fast)
    saved = fast._varlen
    fast._varlen = ref_varlen
    yield fast, iso_merged, request.param
    fast._varlen = saved
    iso_merged.enabled(False)
    fast._PACK.clear()


def pack(fast, units):
    """An isolated pack: units = [(state tokens, [block tokens, ...]), ...]; the package's own layout of it."""
    chunks = [SimpleNamespace(segments=(s, *blocks), length=s + sum(blocks)) for s, blocks in units]
    cu = torch.nn.functional.pad(torch.tensor([c.length for c in chunks]).cumsum(0), (1, 0))
    conv = SimpleNamespace(conv1d=SimpleNamespace(weight=torch.zeros(1, 1, 4)))
    owner = SimpleNamespace(layers=[SimpleNamespace(block_type="linear_attention", linear_attn=conv)])
    iso = fast.FastPath._isolated_layout(owner, chunks, cu, torch.device("cpu"))
    markers = torch.cat([torch.tensor(list(c.segments[1:])).cumsum(0) + c.segments[0] - 1 + int(cu[i])
                         for i, c in enumerate(chunks)])
    return iso, int(cu[-1]), markers


UNITS = [[(7, [3, 2, 4])], [(5, [2]), (9, [1, 3, 2, 2]), (4, [5, 1])]]


@pytest.mark.parametrize("units", UNITS, ids=["one request", "three requests"])
def test_merged_attention_equals_copies(fast, units):
    fast, iso_merged, _ = fast
    iso, total, _ = pack(fast, units)
    fast._PACK["iso"] = iso
    torch.manual_seed(1)
    q, k, v = torch.randn(1, 4, total, 32), torch.randn(1, 2, total, 32), torch.randn(1, 2, total, 32)
    iso_merged.enabled(False)
    ref = fast._attention(q, k, v, 0.2)
    assert torch.equal(ref, iso_merged._STATE["orig_attention"](q, k, v, 0.2))
    iso_merged.enabled(True)
    out = fast._attention(q, k, v, 0.2)
    assert out.shape == ref.shape
    assert (out - ref).abs().max() < 1e-5


@pytest.mark.parametrize("units", UNITS, ids=["one request", "three requests"])
def test_merged_last_layer_equals_copies(fast, units):
    fast, iso_merged, ckpt = fast
    iso, total, markers = pack(fast, units)
    fast._PACK["iso"] = iso
    model, _ = tiny_model(ckpt)
    lm = model.language_model
    layer = lm.layers[-1]
    torch.manual_seed(2)
    h = torch.randn(1, total, lm.config.hidden_size)
    cos, sin = lm.rotary_emb(h, torch.arange(total).expand(3, -1)[:, None, :])
    args = (layer, h, cos, sin, markers, iso["cu_q_last"], 1, iso["cu_k_last"], iso["max_k_last"], iso["kidx_last"])
    with torch.no_grad():
        ref = iso_merged._STATE["orig_last"](*args)
        iso_merged.enabled(False)
        assert (fast.last_layer_at(*args) - ref).abs().max() < 1e-5
        iso_merged.enabled(True)
        out = fast.last_layer_at(*args)
    assert out.shape == ref.shape == (1, len(markers), lm.config.hidden_size)
    assert (out - ref).abs().max() < 1e-5


def test_off_without_isolated_pack(fast):
    fast, iso_merged, _ = fast
    fast._PACK.clear()
    fast._PACK.update(cu=torch.tensor([0, 6], dtype=torch.int32), max=6)
    iso_merged.enabled(True)
    called = []
    orig = iso_merged._STATE["orig_attention"]
    iso_merged._STATE["orig_attention"] = lambda *a: called.append(1) or orig(*a)
    try:
        fast._attention(torch.randn(1, 4, 6, 32), torch.randn(1, 2, 6, 32), torch.randn(1, 2, 6, 32), 0.2)
    finally:
        iso_merged._STATE["orig_attention"] = orig
    assert called == [1]
