"""Static-shape dense batched forward pass for Alpamayo 2 Edge for Robotics.

Why this exists:
The stock NVlabs/alpamayo2-edge-robotics forward pass packs valid tokens using boolean
indexing (`embeds[valid]`, `embeds[in_use]`) and loops per row over `int(cu_seqlens[row])`.
That works well with FlashAttention varlen on CUDA, but triggers dynamic shapes, device-to-host
syncs, and XLA recompilation on Cloud TPU (TorchTPU).

This module implements a mathematically identical dense batched forward pass using fixed-shape
(B, L) tensors, static `index_copy` for image embedding insertion, and batched
`F.scaled_dot_product_attention` with causal + padding masks. Supports gradient checkpointing
per backbone layer for fitting larger micro-batches inside TPU v6e's 32 GB HBM.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ACTION_DIM = 3
FLOW_TIME_MAX = 0.999


def unreached_parameter_names(model: torch.nn.Module) -> list[str]:
    """Match NVlabs alpamayo2edge_robotics_sft: freeze the 16 tensors unreached by indoor waypoint loss."""
    text = "vlm.model.language_model"
    last = f"{text}.layers.{len(model.vlm.model.language_model.layers) - 1}"
    prefixes = (
        f"{last}.self_attn.q_proj.",
        f"{last}.self_attn.o_proj.",
        f"{last}.post_attention_layernorm.",
        f"{last}.mlp.",
        f"{text}.norm.",
        "vlm.lm_head.",
        "expert.action_in_proj.dt_proj.",
        "expert.action_in_proj.history_proj.",
        "expert.action_in_proj.state_proj.weight",
    )
    parameters = [name for name, _ in model.named_parameters()]
    names: list[str] = []
    for prefix in prefixes:
        matches = [name for name in parameters if name.startswith(prefix)]
        if not matches:
            raise ValueError(f"Model has no parameter named {prefix}*")
        names.extend(matches)
    return sorted(names)


def freeze_unreached_parameters(model: torch.nn.Module) -> list[str]:
    names = unreached_parameter_names(model)
    params = dict(model.named_parameters())
    for name in names:
        params[name].requires_grad_(False)
    return names


def draw_flow(target: torch.Tensor, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw flow times t = 0.999 - 0.999 * Beta(1.5, 1.0) and Gaussian noise on target.device."""
    beta = torch.distributions.Beta(
        torch.tensor(1.5, dtype=torch.float32), torch.tensor(1.0, dtype=torch.float32)
    )
    flow_time = FLOW_TIME_MAX - FLOW_TIME_MAX * beta.sample((target.shape[0],))
    noise = torch.randn(target.shape, dtype=target.dtype, device="cpu", generator=generator)
    return flow_time.to(target.device).reshape(-1, 1, 1), noise.to(target.device)


def _apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to (B, L, H, D) tensors with (B, L, D) cos/sin."""
    from transformers.models.cosmos3_edge.modeling_cosmos3_edge import apply_rotary_pos_emb

    return apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)


def _project_dense(
    layer: torch.nn.Module, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return rotated (q, k) and v as (B, L, heads, head_dim) in v.dtype."""
    attn = layer.self_attn
    normed = layer.input_layernorm(hidden)
    bsz, seqlen, _ = normed.shape
    q = attn.q_proj(normed).view(bsz, seqlen, -1, attn.head_dim)
    k = attn.k_proj(normed).view(bsz, seqlen, -1, attn.head_dim)
    v = attn.v_proj(normed).view(bsz, seqlen, -1, attn.head_dim)
    q, k = _apply_rotary_pos_emb(q, k, cos, sin)
    return q.to(v.dtype), k.to(v.dtype), v


def _sdpa_dense(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Dense batched GQA scaled dot-product attention.

    q: (B, Lq, Hq, D), k/v: (B, Lk, Hkv, D), attn_mask: (B, 1, Lq, Lk) bool.
    Returns (B, Lq, Hq, D).
    """
    groups = q.shape[2] // k.shape[2]
    q_t = q.transpose(1, 2)  # (B, Hq, Lq, D)
    k_t = k.transpose(1, 2)  # (B, Hkv, Lk, D)
    v_t = v.transpose(1, 2)
    if groups > 1:
        k_t = k_t.repeat_interleave(groups, dim=1)
        v_t = v_t.repeat_interleave(groups, dim=1)
    out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask, scale=scale)
    return out.transpose(1, 2)


def _backbone_layer_step(
    layer: torch.nn.Module,
    hidden: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    attn_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one non-final backbone layer, returning (next_hidden, k, v)."""
    q, k, v = _project_dense(layer, hidden, cos, sin)
    attended = _sdpa_dense(q, k, v, attn_mask, layer.self_attn.scaling)
    bsz, seqlen = hidden.shape[0], hidden.shape[1]
    hidden = hidden + layer.self_attn.o_proj(attended.reshape(bsz, seqlen, -1))
    hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    return hidden, k, v


def _expert_layer_step(
    layer: torch.nn.Module,
    hidden: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    prefix_k: torch.Tensor,
    prefix_v: torch.Tensor,
    attn_mask: torch.Tensor,
) -> torch.Tensor:
    """Run one action-expert decoder layer attending to prefix KV + own KV."""
    q, k, v = _project_dense(layer, hidden, cos, sin)
    k_all = torch.cat([prefix_k, k], dim=1)
    v_all = torch.cat([prefix_v, v], dim=1)
    attended = _sdpa_dense(q, k_all, v_all, attn_mask, layer.self_attn.scaling)
    bsz, seqlen = hidden.shape[0], hidden.shape[1]
    hidden = hidden + layer.self_attn.o_proj(attended.reshape(bsz, seqlen, -1))
    hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    return hidden


def _encode_action_tokens_indoor(
    action_in_proj: torch.nn.Module,
    noisy_actions: torch.Tensor,
    flow_time: torch.Tensor,
    embodiment_id: torch.Tensor,
) -> torch.Tensor:
    """Static-shape ActionInputProjection for indoor embodiment (no clock, no pose history).

    Avoids `features[measured]` boolean indexing when `pose_history_mask` is all False.
    """
    bsz, horizon, _ = noisy_actions.shape
    dtype = action_in_proj.token_proj.weight.dtype
    flags = noisy_actions.new_ones(bsz, horizon, ACTION_DIM * 2 + 1)
    hidden = action_in_proj.token_proj(torch.cat([noisy_actions, flags], dim=-1).to(dtype))
    hidden = hidden + action_in_proj.time_mlp(flow_time.expand(bsz, horizon, 1).to(dtype))
    hidden = hidden + action_in_proj.embodiment_embedding(embodiment_id)[:, None, :]
    hidden = hidden + action_in_proj.state_proj(noisy_actions.new_zeros(bsz, 1).to(dtype))[:, None, :]
    # For indoor, action_interval_s == 0 -> timed == 0 -> dt_proj term is identically zero.
    return action_in_proj.out_norm(hidden).to(dtype)


def _run_backbone_and_expert(
    model: torch.nn.Module,
    embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    noisy: torch.Tensor,
    flow_time: torch.Tensor,
    target: torch.Tensor,
    noise: torch.Tensor,
    embodiment_id: torch.Tensor,
    grad_ckpt: bool,
) -> torch.Tensor:
    """Pure static-shape backbone + action expert forward & MSE loss (zero host syncs, XLA-compilable)."""
    device = embeds.device
    bsz, seqlen, _ = embeds.shape
    text = model.vlm.model.language_model

    cos, sin = text.rotary_emb(embeds, position_ids)

    valid = attention_mask.bool()  # (B, L)
    causal = torch.tril(torch.ones((seqlen, seqlen), dtype=torch.bool, device=device))[None, None]
    diag = torch.eye(seqlen, dtype=torch.bool, device=device)[None, None]
    valid_k = valid[:, None, None, :]  # (B, 1, 1, L)
    valid_q = valid[:, None, :, None]  # (B, 1, L, 1)
    backbone_mask = (causal & valid_k) | (~valid_q & diag)

    hidden = embeds
    prefix_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
    num_layers = len(text.layers)
    for idx, layer in enumerate(text.layers):
        if idx == num_layers - 1:
            _, k, v = _project_dense(layer, hidden, cos, sin)
            prefix_kvs.append((k, v))
            break
        if grad_ckpt and hidden.requires_grad:
            hidden, k, v = checkpoint(
                _backbone_layer_step, layer, hidden, cos, sin, backbone_mask, use_reentrant=False
            )
        else:
            hidden, k, v = _backbone_layer_step(layer, hidden, cos, sin, backbone_mask)
        prefix_kvs.append((k, v))

    valid_pos = torch.where(valid[None, :, :], position_ids, torch.zeros_like(position_ids))
    next_position = valid_pos.max(dim=2).values.max(dim=0).values + 1  # (B,)

    decoder = model.expert.expert
    horizon = noisy.shape[1]
    action_embeds = _encode_action_tokens_indoor(
        model.expert.action_in_proj, noisy, flow_time, embodiment_id
    )
    steps = torch.arange(horizon, device=device)
    exp_pos = (next_position[:, None] + steps[None, :])[None].expand(3, -1, -1)
    exp_cos, exp_sin = decoder.rotary_emb(action_embeds, exp_pos)

    action_valid = torch.ones((bsz, 1, horizon, horizon), dtype=torch.bool, device=device)
    expert_mask = torch.cat([valid_k.expand(bsz, 1, horizon, seqlen), action_valid], dim=-1)

    exp_hidden = action_embeds
    for layer, (pk, pv) in zip(decoder.layers, prefix_kvs, strict=True):
        exp_hidden = _expert_layer_step(layer, exp_hidden, exp_cos, exp_sin, pk, pv, expert_mask)
    exp_hidden = decoder.norm(exp_hidden)
    velocity = model.expert.action_out_proj(exp_hidden).to(noisy.dtype)

    return ((velocity.float() - (target - noise)) ** 2).mean(dim=(1, 2)).mean()


def dense_flow_matching_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    grad_ckpt: bool = False,
    flow_time: torch.Tensor | None = None,
    noise: torch.Tensor | None = None,
    flow_generator: torch.Generator | None = None,
    action_mean: torch.Tensor | None = None,
    action_std: torch.Tensor | None = None,
    core_fn: Any = None,
) -> torch.Tensor:
    """Compute exact flow-matching MSE loss with 100% static dense shapes (TPU-friendly).

    Args:
        model: Alpamayo2EdgeRobotics instance.
        batch: Dict with input_ids, attention_mask, mm_token_type_ids, pixel_values,
            image_grid_thw, embodiment_id, waypoints, and optionally precomputed
            `image_token_indices` and `position_ids`.
        grad_ckpt: Apply activation checkpointing to each backbone decoder layer.
        flow_time / noise: Optional explicit flow samples for deterministic parity tests.
        action_mean / action_std: Optional pre-transferred (num_emb, 3) FP32 tensors.
        core_fn: Optional compiled replacement for `_run_backbone_and_expert`.
    """
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    waypoints = batch["waypoints"]
    embodiment_id = batch["embodiment_id"]
    device = input_ids.device
    bsz, seqlen = input_ids.shape

    if action_mean is None:
        action_mean = torch.tensor(model.config.action_mean, dtype=torch.float32, device=device)
    if action_std is None:
        action_std = torch.tensor(model.config.action_std, dtype=torch.float32, device=device)
    mean = action_mean[embodiment_id][:, None, :]
    std = action_std[embodiment_id][:, None, :]
    target = (waypoints.float() - mean) / std
    if flow_time is None or noise is None:
        flow_time, noise = draw_flow(target, generator=flow_generator)
    flow_time = flow_time.float()
    noise = noise.float()
    noisy = flow_time * target + (1.0 - flow_time) * noise

    # 1. Vision + text embeddings
    vlm = model.vlm.model
    text = vlm.language_model
    embeds = text.embed_tokens(input_ids)  # (B, L, D)
    images_out = vlm.get_image_features(batch["pixel_values"], batch["image_grid_thw"])
    if hasattr(images_out, "pooler_output"):
        images = torch.cat(images_out.pooler_output, dim=0).to(embeds.device, embeds.dtype)
    elif isinstance(images_out, (tuple, list)):
        images = torch.cat(images_out, dim=0).to(embeds.device, embeds.dtype)
    else:
        images = images_out.to(embeds.device, embeds.dtype)

    if "image_token_indices" in batch:
        flat = embeds.reshape(bsz * seqlen, embeds.shape[-1])
        flat = flat.index_copy(0, batch["image_token_indices"], images)
        embeds = flat.reshape(bsz, seqlen, embeds.shape[-1])
    else:
        image_mask, _ = vlm.get_placeholder_mask(
            input_ids, inputs_embeds=embeds, image_features=images
        )
        embeds = embeds.masked_scatter(image_mask, images)

    # 2. RoPE positions
    if "position_ids" in batch:
        position_ids = batch["position_ids"]
    else:
        position_ids, _ = vlm.get_rope_index(
            input_ids,
            mm_token_type_ids=batch["mm_token_type_ids"],
            image_grid_thw=batch["image_grid_thw"],
            attention_mask=attention_mask,
        )

    runner = _run_backbone_and_expert if core_fn is None else core_fn
    return runner(
        model,
        embeds,
        attention_mask,
        position_ids,
        noisy,
        flow_time,
        target,
        noise,
        embodiment_id,
        grad_ckpt,
    )
