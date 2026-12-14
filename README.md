# FlagPeak

FlagPeak contains a portable PyTorch reference implementation of recurrent
KDA and an Ascend Triton backend ported from FlagGems-vllm.

```python
from flagpeak import fused_recurrent_kda
output, state = fused_recurrent_kda(q, k, v, gate, beta)
```

The portable reference is available from `flagpeak`. The Ascend implementation
is exported from `flagpeak.runtime.backend._ascend.FLA` and includes tiled
decode, speculative decode, variable-length sequences, state-slot indexing,
and optional in-kernel safe-gate and beta-sigmoid activation paths. It is a
direct backend port and relies on FlagGems' shared KDA validation/launch
helpers and the Ascend Triton backend; those dependencies must be installed
when running on an Ascend NPU.

```python
from flagpeak.runtime.backend._ascend.FLA import fused_recurrent_kda

output, state = fused_recurrent_kda(q, k, v, gate, beta, initial_state=state)
```
