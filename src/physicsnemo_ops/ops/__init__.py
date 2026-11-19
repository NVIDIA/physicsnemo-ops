# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
The definition of every public op (framework-free).

One module per op family, named like the frontend modules. Each registers an
``OpDef`` whose ``name`` is the public function name. Every frontend validates
its calls and takes output shapes and dtypes from these definitions.
Importing this package populates the ``OPS`` registry.
"""

from physicsnemo_ops._core.registry import OPS

from .knn import KNN
from .radius_search import RADIUS_SEARCH

__all__ = [
    "KNN",
    "OPS",
    "RADIUS_SEARCH",
]
