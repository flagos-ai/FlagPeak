# FlagPeak

FlagPeak contains a portable PyTorch reference implementation of recurrent
KDA and a standalone Ascend Triton backend.

```python
from flagpeak import fused_recurrent_kda
output, state = fused_recurrent_kda(q, k, v, gate, beta)
```

The portable reference is available from `flagpeak`. The Ascend implementation
is exported from `flagpeak.runtime.backend._ascend.FLA` and includes tiled
decode, speculative decode, variable-length sequences, state-slot indexing,
and optional in-kernel safe-gate and beta-sigmoid activation paths. It is a
self-contained implementation with local validation and launch configuration.
An Ascend-enabled PyTorch and Triton installation is required to run it.

```python
from flagpeak.runtime.backend._ascend.FLA import fused_recurrent_kda

output, state = fused_recurrent_kda(q, k, v, gate, beta, initial_state=state)
```
