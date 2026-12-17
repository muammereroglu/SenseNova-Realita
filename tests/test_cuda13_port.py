from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from sensenova_realita.config import AttentionConfig, InferenceConfig
from sensenova_realita.models.kv_cache import KVCache
from sensenova_realita.models.transformer import (
    StreamingAttentionLayout,
    StreamingAttentionProcessor,
    _run_attention,
    resolve_attention_backend,
)
from sensenova_realita.packing import ImageReferenceGeometry
from sensenova_realita.pipeline import _attach_block_cpu_offload, _move_non_offloaded
from sensenova_realita.streaming import GLOBAL_KEY, build_streaming_plan

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_configs_validate() -> None:
    default_cfg = InferenceConfig.load(REPO_ROOT / "configs" / "inference.yaml")
    assert default_cfg.model.dtype == "bf16"
    assert default_cfg.model.offload == "none"
    assert default_cfg.attention.backend == "auto"
    assert default_cfg.sp_size == 4

    single_cfg = InferenceConfig.load(
        REPO_ROOT / "configs" / "inference_cuda13_single_gpu.yaml"
    )
    assert single_cfg.model.dtype == "fp16"
    assert single_cfg.model.offload == "sequential"
    assert single_cfg.attention.backend == "sdpa"
    assert single_cfg.sp_size == 1


@pytest.mark.parametrize(
    ("capability", "has_fa3", "has_fa4", "expected"),
    [
        ((7, 5), True, True, "sdpa"),  # Turing (RTX 6000 / RTX 2080)
        ((8, 0), True, False, "fa3"),  # Ampere with FA3
        ((8, 0), False, False, "sdpa"),  # Ampere without FA3
        ((9, 0), True, True, "fa3"),  # Hopper prefers FA3
        ((9, 0), False, True, "fa4"),  # Hopper falls back to FA4
        ((9, 0), False, False, "sdpa"),  # Hopper falls back to SDPA
        ((10, 0), True, True, "fa4"),  # Datacenter Blackwell skips FA3, uses FA4
        ((10, 0), True, False, "sdpa"),  # Datacenter Blackwell never uses FA3
        ((12, 0), True, True, "sdpa"),  # Consumer Blackwell (RTX 5090) uses SDPA
        (None, True, True, "sdpa"),  # CPU / no CUDA
    ],
)
def test_resolve_attention_backend_auto(
    capability: tuple[int, int] | None,
    has_fa3: bool,
    has_fa4: bool,
    expected: str,
) -> None:
    fake_fa3 = SimpleNamespace() if has_fa3 else None
    fake_fa4 = SimpleNamespace() if has_fa4 else None
    with (
        patch(
            "sensenova_realita.models.transformer._cuda_capability",
            return_value=capability,
        ),
        patch("sensenova_realita.models.transformer.FA3", fake_fa3),
        patch("sensenova_realita.models.transformer.FA4", fake_fa4),
    ):
        assert resolve_attention_backend("auto") == expected


def test_resolve_attention_backend_rejects_unsupported_arch() -> None:
    fake = SimpleNamespace()
    with (
        patch(
            "sensenova_realita.models.transformer._cuda_capability",
            return_value=(7, 5),
        ),
        patch("sensenova_realita.models.transformer.FA3", fake),
        patch("sensenova_realita.models.transformer.FA4", fake),
    ):
        with pytest.raises(RuntimeError, match="sm_75"):
            resolve_attention_backend("fa3")
        with pytest.raises(RuntimeError, match="sm_75"):
            resolve_attention_backend("fa4")
        assert resolve_attention_backend("sdpa") == "sdpa"


def test_sdpa_attention_matches_reference() -> None:
    torch.manual_seed(0)
    q = torch.randn(1, 7, 4, 16, dtype=torch.float32)
    k = torch.randn(1, 11, 4, 16, dtype=torch.float32)
    v = torch.randn(1, 11, 4, 16, dtype=torch.float32)

    out = _run_attention(q, k, v, "sdpa")

    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / (16**0.5)
    weights = torch.softmax(scores, dim=-1)
    expected = torch.einsum("bhqk,bkhd->bqhd", weights, v)
    assert out.shape == q.shape
    assert torch.allclose(out, expected, atol=1e-5, rtol=1e-5)


def test_fa4_tuple_return_unwrapping() -> None:
    q = torch.randn(1, 4, 2, 16, dtype=torch.bfloat16)
    sentinel = torch.zeros_like(q)
    fake_fa4 = SimpleNamespace(flash_attn_func=lambda q, k, v: (sentinel, None))
    with patch("sensenova_realita.models.transformer.FA4", fake_fa4):
        out = _run_attention(q, q, q, "fa4")
    assert out is sentinel


def test_streaming_processor_and_offloaded_kv_cache() -> None:
    torch.manual_seed(42)
    plan = build_streaming_plan(
        text_token_tags=(
            torch.ones(4, dtype=torch.long),
            torch.ones(3, dtype=torch.long),
        ),
        references=[ImageReferenceGeometry(latent_height=4, latent_width=4)],
        num_reference_audio_latents=0,
        num_latent_frames=7,
        latent_height=4,
        latent_width=4,
        num_audio_latents=40,
        segment_starts=(0,),
        policy=AttentionConfig(),
    )
    cache = KVCache(num_blocks=1, plan=plan, offload_to_cpu=True)
    cache.prepare(GLOBAL_KEY, (), persist=True)

    dim = 32
    heads = 2
    attn = SimpleNamespace(
        fused_projections=False,
        heads=heads,
        to_q=nn.Linear(dim, dim, bias=False),
        to_k=nn.Linear(dim, dim, bias=False),
        to_v=nn.Linear(dim, dim, bias=False),
        norm_q=nn.Identity(),
        norm_k=nn.Identity(),
        to_out=nn.ModuleList([nn.Linear(dim, dim, bias=False), nn.Identity()]),
    )
    processor = StreamingAttentionProcessor(block_index=0, backend="sdpa")
    hidden = torch.randn(1, 4, dim)
    cos = torch.ones(4, dim // heads)
    sin = torch.zeros(4, dim // heads)
    layout = StreamingAttentionLayout(cache=cache, valid_query_length=4)

    out = processor(attn, hidden, rotary_emb=(cos, sin), attention_mask=layout)
    assert out.shape == hidden.shape
    stored_k, stored_v = cache._buffers[0][GLOBAL_KEY]
    assert stored_k.device.type == "cpu"
    assert stored_v.device.type == "cpu"


def test_block_offload_helpers_preserve_excluded_blocks() -> None:
    class ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Linear(4, 4)
            self.blocks = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])

    model = ToyModel()
    blocks = tuple(model.blocks)
    _attach_block_cpu_offload(blocks, torch.device("cpu"))
    _move_non_offloaded(model, blocks, torch.device("cpu"))
    x = torch.randn(2, 4)
    y = model.head(x)
    for block in model.blocks:
        y = block(y)
    assert y.shape == (2, 4)
