"""Static-shape dense batched joint SFT forward pass for 6-camera Alpamayo 2 Edge (AV).

Why this exists:
1. Official NVlabs `Alpamayo2EdgeSFTMixin._forward_joint` forbids `gradient_checkpointing`
   because Hugging Face's native VLM cannot export `past_key_values` when checkpointed,
   forcing 8x H100 DeepSpeed ZeRO-3 at MB=1.
2. Official `_vlm_loss` and `_forward_joint` also use dynamic boolean indexing
   (`last_hidden_state[:, :-1][predictor_mask]`) and `.item()` cache-length syncs that
   trigger XLA recompilation and D2H stalls on Cloud TPU v6e (TorchTPU).

This module implements a mathematically identical static-shape `(B, L)` joint forward pass:
- Static `index_copy` vision token scatter (zero boolean masked_scatter)
- 28-layer Cosmos3-Edge LLM backbone with optional per-layer `checkpoint(..., use_reentrant=False)`
  that STILL exports detached `(k, v)` prefix caches for the trajectory expert
- Static right-tail `lm_head` slice (`sup_tail`, e.g. 256 tokens instead of 3,584 -> 14x less logit
  memory) with exact official per-token weights (`future_traj=1.0`, `text/CoC=0.2`)
- Static detached-KV trajectory expert attending to VLM prefix through `<|traj_future_start|>`
  with non-causal self-attention over 64 unicycle `(accel, curvature)` flow-matching action tokens
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

IGNORE_INDEX = -100
FLOW_TIME_MAX = 0.999


def draw_av_flow(
    action: torch.Tensor,
    generator: torch.Generator | None = None,
    sampler: str = "beta",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw flow-matching timesteps and Gaussian noise matching Alpamayo2EdgeSFTMixin."""
    bsz = action.shape[0]
    if sampler == "beta":
        # Sample on CPU for deterministic cross-backend (TPU vs CUDA) RNG parity.
        # torch.distributions.Beta uses global CPU RNG; draw uniform if generator given,
        # else standard Beta(1.5, 1.0) matching official recipe.
        if generator is not None:
            # Inverse-CDF of Beta(1.5, 1.0): F(u) = u^1.5 -> u = U^(2/3)
            u = torch.rand((bsz,), dtype=torch.float32, device="cpu", generator=generator).clamp(1e-7, 1.0 - 1e-7)
            timesteps = FLOW_TIME_MAX - FLOW_TIME_MAX * (u ** (2.0 / 3.0))
        else:
            beta = torch.distributions.Beta(
                torch.tensor(1.5, dtype=torch.float32), torch.tensor(1.0, dtype=torch.float32)
            )
            timesteps = FLOW_TIME_MAX - FLOW_TIME_MAX * beta.sample((bsz,))
    elif sampler == "uniform":
        timesteps = torch.rand((bsz,), dtype=torch.float32, device="cpu", generator=generator)
    else:
        raise ValueError(f"Unsupported flow-matching sampler: {sampler!r}")

    timesteps = timesteps.reshape(-1, *([1] * (action.ndim - 1))).to(action.device)
    noise = torch.randn(action.shape, dtype=torch.float32, device="cpu", generator=generator).to(action.device)
    return timesteps, noise


def restore_av_fp32_buffers(model: torch.nn.Module) -> None:
    """Restore FP32 rotary inv_freq, Fourier action freqs, and action-space constants after BF16 cast."""
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    for module in model.modules():
        inv_freq = getattr(module, "inv_freq", None)
        if not isinstance(inv_freq, torch.Tensor):
            continue
        rope_type = getattr(module, "rope_type", None)
        if rope_type == "axial" and hasattr(module, "compute_axial_rope_parameters"):
            init_fn = module.compute_axial_rope_parameters
        elif rope_type == "default" and hasattr(module, "compute_default_rope_parameters"):
            init_fn = module.compute_default_rope_parameters
        else:
            init_fn = ROPE_INIT_FUNCTIONS.get(rope_type)
        if init_fn is None:
            continue
        with torch.device("cpu"):
            values, scaling = init_fn(module.config, seq_len=getattr(module, "max_seq_len_cached", None))
            if hasattr(module, "original_inv_freq"):
                orig, _ = init_fn(module.config, seq_len=getattr(module, "original_max_seq_len", None))
                module.original_inv_freq = orig.to(inv_freq.device, dtype=torch.float32)
        module.inv_freq = values.to(inv_freq.device, dtype=torch.float32)
        module.attention_scaling = scaling

    if hasattr(model, "expert") and hasattr(model.expert, "action_in_proj"):
        proj = model.expert.action_in_proj
        default_max_freq = 100.0
        if hasattr(model, "config") and hasattr(model.config, "expert_config"):
            cfg_dict = getattr(model.config.expert_config, "action_in_proj_cfg", None) or {}
            default_max_freq = float(cfg_dict.get("max_freq", 100.0))
        encoders = list(getattr(proj, "sinus", []))
        ts_enc = getattr(proj, "timestep_fourier_encoder", None)
        if ts_enc is not None:
            encoders.append(ts_enc)
        for enc in encoders:
            if not hasattr(enc, "freqs"):
                continue
            max_freq = float(getattr(enc, "max_freq", default_max_freq) or default_max_freq)
            enc.freqs = torch.logspace(
                0,
                math.log10(max_freq),
                steps=enc.out_dim // 2,
                device="cpu",
                dtype=torch.float32,
            ).to(enc.freqs.device)[None, :]

    action_spaces = []
    if hasattr(model, "expert") and hasattr(model.expert, "action_space"):
        cfg_dict = getattr(getattr(model.config, "expert_config", None), "action_space_cfg", {}) or {}
        action_spaces.append((model.expert.action_space, cfg_dict))
    ftok = getattr(model, "future_traj_tokenizer", None)
    if ftok is not None and hasattr(ftok, "action_space"):
        ftok_cfg = (getattr(model.config, "future_traj_tokenizer_cfg", None) or {}).get("action_space_cfg", {})
        action_spaces.append((ftok.action_space, ftok_cfg))

    for space, cfg_dict in action_spaces:
        for name in ("accel_mean", "accel_std", "curvature_mean", "curvature_std"):
            buf = getattr(space, name, None)
            if not isinstance(buf, torch.Tensor):
                continue
            dev = torch.device("cpu") if buf.is_meta else buf.device
            default = 1.0 if name.endswith("std") else 0.0
            setattr(
                space,
                name,
                torch.tensor(cfg_dict.get(name, default), device="cpu", dtype=torch.float32).to(dev),
            )


def install_action_in_proj_dtype_bridge(action_in_proj: torch.nn.Module) -> int:
    """Keep Fourier encoding in FP32 while automatically matching Linear/Norm input dtype to weights.

    Avoids Float-vs-BFloat16 matmul errors on TorchTPU (without requiring torch.autocast("tpu")).
    Idempotent across repeated calls.
    """
    if getattr(action_in_proj, "_dtype_bridge_installed", False):
        return 0
    count = 0

    def _cast_input_to_weight_dtype(module: torch.nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
        weight = getattr(module, "weight", None)
        if weight is None or not args or not isinstance(args[0], torch.Tensor):
            return None
        x = args[0]
        if x.is_floating_point() and x.dtype != weight.dtype:
            return (x.to(dtype=weight.dtype), *args[1:])
        return None

    for mod in action_in_proj.modules():
        if isinstance(mod, torch.nn.Linear) or hasattr(mod, "weight"):
            if isinstance(getattr(mod, "weight", None), torch.Tensor):
                mod.register_forward_pre_hook(_cast_input_to_weight_dtype)
                count += 1
    action_in_proj._dtype_bridge_installed = True
    return count


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to (B, L, H, D) tensors with (B, L, D) cos/sin."""
    try:
        from transformers.models.cosmos3_edge.modeling_cosmos3_edge import apply_rotary_pos_emb

        return apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
    except Exception:
        cos_u = cos.unsqueeze(2)
        sin_u = sin.unsqueeze(2)
        q_embed = (q * cos_u) + (_rotate_half(q) * sin_u)
        k_embed = (k * cos_u) + (_rotate_half(k) * sin_u)
        return q_embed, k_embed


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
    if getattr(attn, "q_norm", None) is not None:
        q = attn.q_norm(q)
    if getattr(attn, "k_norm", None) is not None:
        k = attn.k_norm(k)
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
    q_t = q.transpose(1, 2)
    k_t = k.transpose(1, 2)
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
    """Run one VLM backbone decoder layer, returning (next_hidden, k, v)."""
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
    """Run one trajectory-expert decoder layer attending to detached prefix KV + own KV."""
    q, k, v = _project_dense(layer, hidden, cos, sin)
    k_all = torch.cat([prefix_k, k], dim=1)
    v_all = torch.cat([prefix_v, v], dim=1)
    attended = _sdpa_dense(q, k_all, v_all, attn_mask, layer.self_attn.scaling)
    bsz, seqlen = hidden.shape[0], hidden.shape[1]
    hidden = hidden + layer.self_attn.o_proj(attended.reshape(bsz, seqlen, -1))
    hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    return hidden


def _run_av_backbone_and_expert(
    model: torch.nn.Module,
    embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    anchor_columns: torch.Tensor,
    tail_labels: torch.Tensor,
    tail_loss_weights: torch.Tensor,
    tail_sup_mask: torch.Tensor,
    action_embeds: torch.Tensor,
    target_actions: torch.Tensor,
    noise: torch.Tensor,
    grad_ckpt: bool,
    expert_noncausal: bool,
    logit_cap: float,
    loss_w_others: float,
    loss_w_future_traj: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure static-shape joint VLM + detached-KV trajectory expert forward & loss (XLA-compilable)."""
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

    # 1. Run ALL VLM backbone layers; detach KV caches so expert grads never update VLM
    hidden = embeds
    prefix_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer in text.layers:
        if grad_ckpt and hidden.requires_grad:
            hidden, k, v = checkpoint(
                _backbone_layer_step, layer, hidden, cos, sin, backbone_mask, use_reentrant=False
            )
        else:
            hidden, k, v = _backbone_layer_step(layer, hidden, cos, sin, backbone_mask)
        prefix_kvs.append((k.detach(), v.detach()))

    last_hidden = text.norm(hidden)

    # 2. Static right-tail VLM Cross-Entropy (zero boolean indexing, pure log_softmax+gather for TPU/XLA)
    sup_tail = tail_labels.shape[1]
    tail_hidden = last_hidden[:, -(sup_tail + 1) : -1, :]
    tail_logits = model.vlm.lm_head(tail_hidden)
    if logit_cap > 0.0:
        tail_logits = logit_cap * torch.tanh(tail_logits / logit_cap)
    safe_labels = tail_labels.clamp_min(0)
    log_probs = F.log_softmax(tail_logits.float(), dim=-1)
    per_tok = -log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    denom = tail_sup_mask.sum().clamp_min(1.0)
    vlm_ce = (per_tok * tail_loss_weights).sum() / denom * loss_w_others

    # 3. Detached-KV Trajectory Expert Flow Matching
    decoder = model.expert.expert
    horizon = action_embeds.shape[1]
    anchor_idx = anchor_columns.view(1, bsz, 1).expand(3, bsz, 1)
    expert_start = position_ids.gather(2, anchor_idx).squeeze(2).amax(dim=0) + 1  # (B,)
    steps = torch.arange(horizon, device=device)
    exp_pos = (expert_start[:, None] + steps[None, :])[None].expand(3, -1, -1)
    exp_cos, exp_sin = decoder.rotary_emb(action_embeds, exp_pos)

    col_idx = torch.arange(seqlen, device=device)[None, :]
    prefix_visible = valid & (col_idx <= anchor_columns[:, None])  # (B, L)
    if expert_noncausal:
        action_self_mask = torch.ones((bsz, 1, horizon, horizon), dtype=torch.bool, device=device)
    else:
        action_self_mask = torch.tril(
            torch.ones((horizon, horizon), dtype=torch.bool, device=device)
        )[None, None].expand(bsz, 1, horizon, horizon)
    expert_mask = torch.cat(
        [prefix_visible[:, None, None, :].expand(bsz, 1, horizon, seqlen), action_self_mask],
        dim=-1,
    )

    exp_hidden = action_embeds
    for layer, (pk, pv) in zip(decoder.layers, prefix_kvs, strict=True):
        if grad_ckpt and exp_hidden.requires_grad:
            exp_hidden = checkpoint(
                _expert_layer_step,
                layer,
                exp_hidden,
                exp_cos,
                exp_sin,
                pk,
                pv,
                expert_mask,
                use_reentrant=False,
            )
        else:
            exp_hidden = _expert_layer_step(layer, exp_hidden, exp_cos, exp_sin, pk, pv, expert_mask)
    exp_hidden = decoder.norm(exp_hidden)
    pred = model.expert.action_out_proj(exp_hidden).reshape(bsz, *target_actions.shape[1:])
    expert_loss = ((pred.float() - (target_actions.float() - noise.float())) ** 2).mean() * loss_w_future_traj

    total_loss = vlm_ce + expert_loss
    return total_loss, vlm_ce.detach(), expert_loss.detach()


def dense_av_joint_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    grad_ckpt: bool = False,
    flow_time: torch.Tensor | None = None,
    noise: torch.Tensor | None = None,
    flow_generator: torch.Generator | None = None,
    core_fn: Any = None,
    loss_w_others: float = 1.0,
    loss_w_future_traj: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact joint VLM CE + detached-KV trajectory FM loss with 100% static shapes."""
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    target_actions = batch["target_actions"].float()
    bsz, seqlen = input_ids.shape

    diffusion_cfg = getattr(getattr(model.config, "expert_config", None), "diffusion_cfg", None) or {}
    sampler = diffusion_cfg.get("train_timestep_sampler", "beta")
    if flow_time is None or noise is None:
        flow_time, noise = draw_av_flow(target_actions, generator=flow_generator, sampler=sampler)
    flow_time = flow_time.float()
    noise = noise.float()
    noisy_actions = flow_time * target_actions + (1.0 - flow_time) * noise

    # 1. Vision + text embeddings
    vlm = model.vlm.model
    text = vlm.language_model
    embeds = text.embed_tokens(input_ids)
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
        image_mask, _ = vlm.get_placeholder_mask(input_ids, inputs_embeds=embeds, image_features=images)
        embeds = embeds.masked_scatter(image_mask, images)

    # 2. RoPE positions
    if "position_ids" in batch:
        position_ids = batch["position_ids"]
    else:
        position_ids, _ = vlm.get_rope_index(
            input_ids=input_ids,
            mm_token_type_ids=batch["mm_token_type_ids"],
            image_grid_thw=batch["image_grid_thw"],
            attention_mask=attention_mask.bool(),
        )
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).contiguous()

    # 3. Action encoder (FP32 Fourier -> BF16 trunk via dtype bridge)
    install_action_in_proj_dtype_bridge(model.expert.action_in_proj)
    action_embeds = model.expert.action_in_proj(noisy_actions, flow_time).to(embeds.dtype)

    expert_noncausal = bool(getattr(model.expert.config, "expert_non_causal_attention", True))
    logit_cap = float(getattr(model.config, "logit_cap", 0.0) or 0.0)

    runner = _run_av_backbone_and_expert if core_fn is None else core_fn
    return runner(
        model,
        embeds,
        attention_mask,
        position_ids,
        batch["anchor_columns"],
        batch["tail_labels"],
        batch["tail_loss_weights"],
        batch["tail_sup_mask"],
        action_embeds,
        target_actions,
        noise,
        grad_ckpt,
        expert_noncausal,
        logit_cap,
        loss_w_others,
        loss_w_future_traj,
    )
