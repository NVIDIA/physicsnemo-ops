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

"""Add a past release to the version selector in ``docs/fern/docs.yml``.

Run it after pushing the release's tag, then open a pull request with the
change::

    make -C docs add-version VERSION=v1.2.0

Fern builds the version from the tag each time the site is published, so the
tag must contain ``docs/fern/``. The new entry goes after the first one
("Latest"), which keeps the list newest first.
"""

import argparse
import subprocess
from pathlib import Path

FERN_DIR = Path(__file__).resolve().parent.parent


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=FERN_DIR, capture_output=True, text=True)


def add_entry(docs_yml: str, ref: str, name: str) -> str:
    """Return ``docs_yml`` with a version built from ``ref`` after the first version."""
    lines = docs_yml.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if line.rstrip() == "versions:"), None)
    if start is None:
        raise SystemExit("error: docs.yml has no top-level `versions:` list")
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].strip() and not lines[i][0].isspace()),
        len(lines),
    )
    if any(line.strip() in (f"ref: {ref}", f"slug: {name}") for line in lines[start:end]):
        raise SystemExit(f"error: docs.yml already lists {name}")
    entries = [i for i in range(start + 1, end) if lines[i].startswith("  - ")]
    if not entries:
        raise SystemExit("error: the `versions:` list in docs.yml is empty")
    at = entries[1] if len(entries) > 1 else end
    while at > entries[0] + 1 and not lines[at - 1].strip():
        at -= 1  # before blank lines that end the list
    if not lines[at - 1].endswith("\n"):
        lines[at - 1] += "\n"
    entry = f"  - display-name: {name}\n    ref: {ref}\n    slug: {name}\n"
    return "".join(lines[:at]) + entry + "".join(lines[at:])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ref", help="the release's git tag, for example v1.2.0")
    parser.add_argument("--name", help="label and URL segment of the version (default: the tag)")
    args = parser.parse_args(argv)
    name = args.name or args.ref

    if git("rev-parse", "--verify", "--quiet", f"{args.ref}^{{commit}}").returncode != 0:
        raise SystemExit(f"error: no git ref {args.ref}; create or fetch the tag first")
    if git("cat-file", "-e", f"{args.ref}:./docs.yml").returncode != 0:
        raise SystemExit(
            f"error: {args.ref} has no docs/fern/docs.yml, so Fern can't build it; "
            "link that release's docs from a page instead"
        )
    docs_yml = FERN_DIR / "docs.yml"
    docs_yml.write_text(add_entry(docs_yml.read_text(), args.ref, name))
    print(f"Added {name}, built from {args.ref}, to docs/fern/docs.yml.")
    if git("ls-remote", "--exit-code", "origin", args.ref).returncode != 0:
        print(f"Push the tag before merging, or CI can't build the version: git push origin {args.ref}")


if __name__ == "__main__":
    main()
