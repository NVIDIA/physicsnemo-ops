<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
SPDX-FileCopyrightText: All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Compiler integration tests

Per-op compile behaviour (inline vs opaque node, compiled vs eager numerics,
static and dynamic shapes) is checked for every implementation by
`tests/test_conformance.py`. Tests here cover what spans ops: graph rewrite
passes that substitute physicsnemo-ops ops into user graphs (pattern-matcher
counters), fusion across ops and JAX jit-level rewrites.
`test_rewrites.py` covers the `physicsnemo` torch.compile backend
(`physicsnemo_ops/torch/compiler.py`).
