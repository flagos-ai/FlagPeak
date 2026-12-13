# FlagPeak

This branch adds `fused_recurrent_kda`, the recurrent KDA inference operator
used by FlagOS/FlagGems for decode and short-sequence execution. It provides a
portable PyTorch fallback with per-request state, optional Q/K normalization,
and in-place state updates for serving loops.

```python
from flagpeak import fused_recurrent_kda
output, state = fused_recurrent_kda(q, k, v, gate, beta)
```

The reference implementation computes in FP32 and casts output back to the
value dtype. Vendor-specific kernels can use the same signature.
