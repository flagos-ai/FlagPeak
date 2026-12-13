"""Reference implementation of the recurrent KDA inference operator.

KDA (key-dimension attention) is the state-space attention used by recent
linear-attention models.  This implementation intentionally uses ordinary
PyTorch operations so it is usable as a correctness fallback on every device;
vendor backends can replace the inner recurrence without changing the API.
"""

from __future__ import annotations

import torch


def fused_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run recurrent KDA for batched inference.

    Inputs have shape ``[batch, tokens, heads, key_dim]`` for ``q``/``k`` and
    ``[batch, tokens, heads, value_dim]`` for ``v``. ``gate`` and ``beta`` may
    be shaped ``[B,T,H]`` or ``[B,T,H,1]``. The state is ``[B,H,K,V]``.

    At each token, the state is decayed by ``exp(gate)`` and updated with the
    delta ``beta * (v - state^T @ k)``. The output is the read ``state^T @ q``
    after the update, matching FlagOS's fused recurrent KDA convention.
    """
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4:
        raise ValueError("q and k must be [B,T,H,K], and v must be [B,T,H,V]")
    if v.shape[:3] != q.shape[:3]:
        raise ValueError("q, k, and v batch/token/head dimensions must match")
    if gate.shape[:3] != q.shape[:3] or beta.shape[:3] != q.shape[:3]:
        raise ValueError("gate and beta must have [B,T,H] leading dimensions")
    if gate.ndim not in (3, 4) or beta.ndim not in (3, 4):
        raise ValueError("gate and beta must be [B,T,H] or [B,T,H,1]")
    if gate.ndim == 4 and gate.shape[-1] != 1 or beta.ndim == 4 and beta.shape[-1] != 1:
        raise ValueError("4-D gate and beta tensors must have a singleton last dimension")
    bsz, tokens, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    if scale is None:
        scale = key_dim ** -0.5
    if use_qk_l2norm_in_kernel:
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
    if initial_state is None:
        state = torch.zeros(bsz, heads, key_dim, value_dim, dtype=torch.float32, device=q.device)
    else:
        expected = (bsz, heads, key_dim, value_dim)
        if tuple(initial_state.shape) != expected:
            raise ValueError(f"initial_state must have shape {expected}")
        state = initial_state if inplace_final_state else initial_state.clone()
        if not state.is_floating_point():
            raise TypeError("initial_state must be floating point")
    out = torch.empty_like(v)
    for t in range(tokens):
        qt = q[:, t].float()
        kt = k[:, t].float()
        vt = v[:, t].float()
        gt = gate[:, t].float().reshape(bsz, heads, 1, 1)
        bt = beta[:, t].float().reshape(bsz, heads, 1, 1)
        decay = torch.exp(gt)
        state.mul_(decay)
        prediction = torch.einsum("bhkv,bhk->bhv", state, kt)
        state.add_(bt * torch.einsum("bhk,bhv->bhkv", kt, vt - prediction))
        out[:, t] = torch.einsum("bhkv,bhk->bhv", state, qt * scale).to(v.dtype)
    return out, state if output_final_state else None
