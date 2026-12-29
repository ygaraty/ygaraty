# Runtime

Local forward, backward and optimizer execution (`local.py`, `kernels.py`,
`convolution_kernels.py`, `factorization_kernels.py`, `sequence_kernels.py`,
`transformer_kernels.py`). `evaluate` evaluates a Tape; `execute_plan` runs its
compiled task plan.

Research-only memory-budget, capture, and scheduler helpers live under
`experimental/` (`budget.py`, `capture.py`, `scheduler.py`) with
backwards-compatible aliases at the package root.
