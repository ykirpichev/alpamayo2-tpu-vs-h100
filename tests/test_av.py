"""Unit tests for 6-camera AV dataset, static-shape dense joint forward pass, and CLI/schema."""

from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from a2e_bench.av.dataset import (
    AV_CAMERA_SPECS,
    FRAMES_PER_SAMPLE,
    FUTURE_STEPS,
    IGNORE_INDEX,
    NUM_CAMERAS,
    AV6CamSampleDataset,
    expected_visual_tokens_per_sample,
    future_traj_loss_mask,
    generate_av_dataset,
    simulate_unicycle_trajectory,
    smart_resize_dimensions,
)
from a2e_bench.av.dense_forward import (
    _run_av_backbone_and_expert,
    dense_av_joint_loss,
    draw_av_flow,
    install_action_in_proj_dtype_bridge,
)
from a2e_bench.av.trainer import parse_args


def test_smart_resize_scale_invariance_16_9():
    """640x360 and 1920x1080 must produce identical smart_resize shapes and token budgets."""
    for _, _, _, (lo, hi) in AV_CAMERA_SPECS:
        dims_640 = smart_resize_dimensions(360, 640, factor=32, min_pixels=lo, max_pixels=hi)
        dims_1080 = smart_resize_dimensions(1080, 1920, factor=32, min_pixels=lo, max_pixels=hi)
        assert dims_640 == dims_1080
    tok_640, pat_640 = expected_visual_tokens_per_sample(height=360, width=640)
    tok_1080, pat_1080 = expected_visual_tokens_per_sample(height=1080, width=1920)
    assert (tok_640, pat_640) == (tok_1080, pat_1080)
    # 12 side/rear * 91 + 10 front * 180 = 1092 + 1800 = 2892 visual tokens, 11568 patches
    assert tok_640 == 2892
    assert pat_640 == 11568


def test_unicycle_trajectory_ego_frame_and_orthonormality():
    h_xyz, h_rot, f_xyz, f_rot = simulate_unicycle_trajectory(
        v0=10.0, accel=-0.2, curvature=0.02, num_history_steps=20, num_future_steps=64
    )
    assert h_xyz.shape == (1, 20, 3)
    assert h_rot.shape == (1, 20, 3, 3)
    assert f_xyz.shape == (1, 64, 3)
    assert f_rot.shape == (1, 64, 3, 3)
    # Anchor at last history step is origin + identity rotation
    np.testing.assert_allclose(h_xyz[0, -1], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(h_rot[0, -1], np.eye(3), atol=1e-6)
    # Future progresses forward (+x) and curves left (+y) for positive curvature
    assert f_xyz[0, -1, 0] > 30.0
    assert f_xyz[0, -1, 1] > 1.0
    # Rotation matrices are orthonormal SO(3)
    eye = np.broadcast_to(np.eye(3), f_rot[0].shape)
    np.testing.assert_allclose(f_rot[0] @ np.swapaxes(f_rot[0], -1, -2), eye, atol=1e-5)


def test_generate_and_load_av6cam_dataset(tmp_path: Path):
    out = generate_av_dataset(
        tmp_path / "av_data",
        num_clips=6,
        seed=43,
        num_history_steps=20,
        num_future_steps=FUTURE_STEPS,
        width=160,
        height=90,
    )
    ds = AV6CamSampleDataset(out)
    assert len(ds) == 6
    sample = ds[0]
    assert NUM_CAMERAS == 6
    assert FRAMES_PER_SAMPLE == 22
    assert sample["image_frames"].shape == (22, 1, 3, 90, 160)
    assert sample["image_frames"].dtype == torch.uint8
    assert sample["camera_indices"].shape == (22,)
    assert len(set(sample["camera_indices"].tolist())) == 6
    assert sample["absolute_timestamps"].shape == (22,)
    assert sample["absolute_timestamps"].dtype == torch.int64
    assert sample["ego_history_xyz"].shape == (1, 20, 3)
    assert sample["ego_future_xyz"].shape == (1, 64, 3)
    assert isinstance(sample["nav_text"], list) and len(sample["nav_text"]) == 1
    assert isinstance(sample["cot"], str) and len(sample["cot"]) > 10


def test_future_traj_loss_mask():
    traj_ids = {"future_id0": 100, "future_start": 98, "future_end": 99}
    eos = 2
    labels = torch.tensor([[-100, 10, 11, 98, 100, 105, 99, 2]])
    mask = future_traj_loss_mask(labels, traj_ids, future_vocab_size=20, eos_token_id=eos)
    expected = torch.tensor([[False, False, False, True, True, True, True, True]])
    assert torch.equal(mask, expected)


class _DummyRoPE(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        self.register_buffer("inv_freq", torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        # position_ids: (3, B, L) -> use first plane
        pos = position_ids[0].float().unsqueeze(-1)  # (B, L, 1)
        angles = pos * self.inv_freq[None, None, :]  # (B, L, D/2)
        emb = torch.cat([angles, angles], dim=-1)    # (B, L, D)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class _DummyAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv: int):
        super().__init__()
        self.head_dim = d_model // n_heads
        self.scaling = self.head_dim**-0.5
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)


class _DummyLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv: int):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(d_model)
        self.self_attn = _DummyAttn(d_model, n_heads, n_kv)
        self.post_attention_layernorm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model))


class _DummyActionInProj(nn.Module):
    def __init__(self, d_exp: int):
        super().__init__()
        self.fc = nn.Linear(3, d_exp)

    def forward(self, noisy: torch.Tensor, flow_time: torch.Tensor) -> torch.Tensor:
        t_exp = flow_time.expand(noisy.shape[0], noisy.shape[1], 1)
        return self.fc(torch.cat([noisy, t_exp], dim=-1))


class _TinyAVModel(nn.Module):
    """Minimal Cosmos3-Edge + detached-KV trajectory expert mock for CPU parity/grad tests."""

    def __init__(self, vocab: int = 64, d_vlm: int = 32, d_exp: int = 16, n_layers: int = 2):
        super().__init__()
        self.config = types.SimpleNamespace(
            logit_cap=0.0,
            expert_config=types.SimpleNamespace(diffusion_cfg={"train_timestep_sampler": "beta"}),
        )
        # Build vlm.model.language_model + vlm.lm_head
        lang = nn.Module()
        lang.embed_tokens = nn.Embedding(vocab, d_vlm)
        lang.rotary_emb = _DummyRoPE(head_dim=8)
        lang.layers = nn.ModuleList([_DummyLayer(d_vlm, n_heads=4, n_kv=2) for _ in range(n_layers)])
        lang.norm = nn.LayerNorm(d_vlm)

        vlm_inner = nn.Module()
        vlm_inner.language_model = lang
        vlm_inner.vis_proj = nn.Linear(4, d_vlm)

        def _get_image_features(pixel_values: torch.Tensor, image_grid_thw: torch.Tensor):
            return vlm_inner.vis_proj(pixel_values.to(vlm_inner.vis_proj.weight.dtype))

        vlm_inner.get_image_features = _get_image_features

        self.vlm = nn.Module()
        self.vlm.model = vlm_inner
        self.vlm.lm_head = nn.Linear(d_vlm, vocab, bias=False)

        # Build expert (shares KV head_dim=8, n_kv=2 with VLM)
        exp_dec = nn.Module()
        exp_dec.rotary_emb = _DummyRoPE(head_dim=8)
        exp_dec.layers = nn.ModuleList([_DummyLayer(d_exp, n_heads=2, n_kv=2) for _ in range(n_layers)])
        exp_dec.norm = nn.LayerNorm(d_exp)

        self.expert = nn.Module()
        self.expert.config = types.SimpleNamespace(expert_non_causal_attention=True)
        self.expert.action_in_proj = _DummyActionInProj(d_exp)
        self.expert.expert = exp_dec
        self.expert.action_out_proj = nn.Linear(d_exp, 2)


def test_dense_av_joint_loss_grad_flow_and_kv_detachment():
    """Verify static dense AV forward: exact grad_ckpt parity + detached KV isolation + BF16 dtype bridge."""
    torch.manual_seed(0)
    model = _TinyAVModel()
    model.train()

    bsz, seqlen, sup_tail, horizon = 2, 24, 8, 6
    input_ids = torch.randint(4, 60, (bsz, seqlen))
    # Place 2 vision placeholder tokens per sample at cols 4, 5
    input_ids[:, 4:6] = 3
    attention_mask = torch.ones((bsz, seqlen), dtype=torch.long)
    attention_mask[0, :2] = 0  # left padding on row 0
    position_ids = torch.arange(seqlen).view(1, 1, -1).expand(3, bsz, -1).clone()
    img_idx = torch.nonzero((input_ids == 3).reshape(-1), as_tuple=False).squeeze(-1)

    tail_labels = input_ids[:, -sup_tail:].clone()
    tail_labels[:, :2] = IGNORE_INDEX
    tail_sup_mask = tail_labels.ne(IGNORE_INDEX).float()
    tail_loss_weights = torch.where(tail_sup_mask.bool(), torch.tensor(1.0), torch.tensor(0.0))
    tail_loss_weights[:, 2:4] = 0.2  # CoC text weight 0.2

    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "pixel_values": torch.randn(bsz * 2, 4),
        "image_grid_thw": torch.tensor([[1, 2, 2]] * bsz),
        "image_token_indices": img_idx,
        "anchor_columns": torch.tensor([seqlen - 5, seqlen - 5], dtype=torch.long),
        "tail_labels": tail_labels,
        "tail_loss_weights": tail_loss_weights,
        "tail_sup_mask": tail_sup_mask,
        "target_actions": torch.randn(bsz, horizon, 2),
    }

    # 1. Exact parity between grad_ckpt=False and grad_ckpt=True (loss & gradients)
    g1 = torch.Generator().manual_seed(77)
    loss_no_gc, ce1, exp1 = dense_av_joint_loss(model, batch, grad_ckpt=False, flow_generator=g1)
    loss_no_gc.backward()
    grads_no_gc = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert len(grads_no_gc) == sum(1 for _ in model.parameters())  # ALL params receive gradients!

    model.zero_grad(set_to_none=True)
    g2 = torch.Generator().manual_seed(77)
    loss_gc, ce2, exp2 = dense_av_joint_loss(model, batch, grad_ckpt=True, flow_generator=g2)
    loss_gc.backward()

    torch.testing.assert_close(loss_no_gc, loss_gc, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ce1, ce2, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(exp1, exp2, atol=1e-6, rtol=1e-6)
    for n, p in model.named_parameters():
        torch.testing.assert_close(grads_no_gc[n], p.grad, atol=1e-5, rtol=1e-5)

    # 2. Verify detached KV isolation: zero VLM CE weight -> ZERO gradients on VLM, nonzero on expert!
    model.zero_grad(set_to_none=True)
    g3 = torch.Generator().manual_seed(77)
    loss_exp_only, _, _ = dense_av_joint_loss(
        model, batch, grad_ckpt=False, flow_generator=g3, loss_w_others=0.0, loss_w_future_traj=1.0
    )
    loss_exp_only.backward()
    for n, p in model.named_parameters():
        if n.startswith("vlm."):
            assert p.grad is None or float(p.grad.abs().max()) == 0.0, f"KV leak into {n}"
        elif n.startswith("expert."):
            assert p.grad is not None and float(p.grad.abs().max()) > 0.0


def test_action_in_proj_bf16_bridge():
    proj = _DummyActionInProj(16).to(torch.bfloat16)
    n_hooks = install_action_in_proj_dtype_bridge(proj)
    assert n_hooks >= 1
    out = proj(torch.randn(2, 6, 2, dtype=torch.float32), torch.full((2, 1, 1), 0.5, dtype=torch.float32))
    assert out.dtype == torch.bfloat16
    assert out.shape == (2, 6, 16)


def test_av_cli_defaults():
    args = parse_args(["--run-name", "test_av", "--backend", "tpu", "--model-dir", "/tmp/m"])
    assert args.mode == "dense"
    assert args.optimizer == "host_adamw"
    assert args.pad_to_len == 3584
    assert args.micro_batch_size == 1
    assert args.global_batch_size == 16
    assert args.lr == pytest.approx(3.5e-6)
