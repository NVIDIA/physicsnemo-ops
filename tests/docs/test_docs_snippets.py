# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Run every code snippet referenced by the Fern docs so examples stay working."""

from __future__ import annotations

import re
import runpy
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_PAGES = REPO_ROOT / "docs" / "pages"
SNIPPETS_DIR = Path(__file__).resolve().parent / "snippets"

_CODE_SRC_RE = re.compile(r'<Code\s+[^>]*src="([^"]+)"')

# Every snippet under tests/docs/snippets/ mapped to the pytest markers it needs.
SNIPPET_MARKERS: dict[str, tuple[pytest.MarkDecorator, ...]] = {
    "quickstart_scatter_torch.py": (pytest.mark.torch,),
    "quickstart_scatter_jax.py": (pytest.mark.jax,),
    "quickstart_scatter_cupy.py": (pytest.mark.cupy, pytest.mark.gpu),
    "quickstart_compose_torch.py": (pytest.mark.torch,),
    "quickstart_compose_jax.py": (pytest.mark.jax,),
    "example_knn_layer_torch.py": (pytest.mark.torch,),
    "example_knn_jax.py": (pytest.mark.jax,),
    "example_radius_search_gnn.py": (pytest.mark.torch,),
    "example_flare_torch.py": (pytest.mark.torch,),
    "example_flare_plus_torch.py": (pytest.mark.torch,),
}


def test_all_doc_code_references_are_tested() -> None:
    """Every <Code src=...> in docs/pages must point to a tested snippet (and vice versa)."""
    referenced: set[str] = set()
    for mdx in sorted(DOCS_PAGES.rglob("*.mdx")):
        text = mdx.read_text(encoding="utf-8")
        for match in _CODE_SRC_RE.finditer(text):
            target = (mdx.parent / match.group(1)).resolve()
            assert target.is_file(), f"{mdx}: missing <Code src={match.group(1)!r}>"
            assert target.parent == SNIPPETS_DIR, (
                f"{mdx}: <Code src={match.group(1)!r}> must live in {SNIPPETS_DIR}"
            )
            referenced.add(target.name)

    on_disk = {p.name for p in SNIPPETS_DIR.glob("*.py")}
    assert on_disk == set(SNIPPET_MARKERS), (
        f"SNIPPET_MARKERS out of sync with {SNIPPETS_DIR}: "
        f"missing={on_disk - set(SNIPPET_MARKERS)}, extra={set(SNIPPET_MARKERS) - on_disk}"
    )
    assert referenced == on_disk, (
        f"Unreferenced snippet files in {SNIPPETS_DIR}: {on_disk - referenced}"
    )


@pytest.mark.parametrize(
    "snippet",
    [
        pytest.param(name, marks=marks, id=name.removesuffix(".py"))
        for name, marks in sorted(SNIPPET_MARKERS.items())
    ],
)
def test_doc_snippet_runs(snippet: str) -> None:
    """Execute one documentation snippet end to end."""
    runpy.run_path(str(SNIPPETS_DIR / snippet), run_name="__main__")
