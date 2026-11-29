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

"""Check that copyright headers exist in source files.

Ported from physicsnemo's ``test/ci_tests/header_check.py``. Accepts filenames
as positional arguments (the interface pre-commit uses); file discovery,
extension filtering, and exclusions are handled by ``files:``/``exclude:`` in
``.pre-commit-config.yaml``.
"""

import argparse
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

_COPYRIGHT_RE = re.compile(r"Copyright.*NVIDIA.*", re.IGNORECASE)

_COPYRIGHT_TEMPLATE = Path(__file__).parent / "copyright.txt"

_COMMENT_PREFIXES = ("#", "//")


class HeaderCheckResult(NamedTuple):
    """Result of checking a single file's copyright header."""

    is_problematic: bool
    has_gpl: bool
    error_msg: str | None


def read_header_comments(filepath: Path, *, max_lines: int) -> list[str]:
    """Read leading comment lines from the top of a file.

    Parameters
    ----------
    filepath : Path
        File to read.
    max_lines : int
        Stop after this many physical lines regardless of content.

    Returns
    -------
    list[str]
        The leading comment lines (``#`` or ``//`` style, whichever the
        file opens with). Stops at the first non-blank, non-comment line.
    """
    comments: list[str] = []
    prefix: str | None = None
    with open(filepath, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_lines:
                break
            if line.strip() == "":
                continue
            if prefix is None:
                for candidate in _COMMENT_PREFIXES:
                    if line.startswith(candidate):
                        prefix = candidate
                        break
                if prefix is None:
                    break
            if line.startswith(prefix):
                comments.append(line)
            else:
                break
    return comments


def check_file_header(
    filename: Path,
    header_lines: list[str],
    starting_year: int,
    current_year: int,
) -> HeaderCheckResult:
    """Check a single file for a proper copyright header.

    Parameters
    ----------
    filename : Path
        File to check.
    header_lines : list[str]
        Template lines from ``copyright.txt`` (with ``{CURRENT_YEAR}``
        placeholder in the first line).
    starting_year : int
        Oldest acceptable copyright year.
    current_year : int
        Newest acceptable copyright year.

    Returns
    -------
    HeaderCheckResult
        Whether the file is problematic, whether it mentions GPL, and an
        error message when problematic.
    """
    max_lines = 3 * len(header_lines)
    try:
        data = read_header_comments(filename, max_lines=max_lines)
    except (OSError, UnicodeDecodeError) as e:
        return HeaderCheckResult(True, False, f"Could not read file: {e}")

    if data and "ignore_header_test" in data[0]:
        return HeaderCheckResult(False, False, None)

    if len(data) < len(header_lines) - 1:
        return HeaderCheckResult(True, False, "has fewer header lines than the copyright template")

    # `//` files carry the same header text with the comment marker swapped.
    normalized = [line.replace("//", "#", 1) if line.startswith("//") else line for line in data]

    found = False
    is_problematic = False
    error_msg: str | None = None

    for line in normalized:
        if _COPYRIGHT_RE.search(line):
            found = True
            year_good = False
            for year in range(starting_year, current_year + 1):
                year_line = header_lines[0].format(CURRENT_YEAR=year)
                if year_line.strip("\n") in line:
                    year_good = True
                    break
                head, _, tail = year_line.partition(".")
                if (head + " & AFFILIATES." + tail).strip("\n") in line:
                    year_good = True
                    break
            if not year_good:
                is_problematic = True
                error_msg = "had an error with the year"
            break

    if not found:
        is_problematic = True
        error_msg = "did not match the regex: `Copyright.*NVIDIA.*`"

    has_gpl = any("gpl" in line.lower() for line in normalized)

    return HeaderCheckResult(is_problematic, has_gpl, error_msg)


def main() -> int:
    """Check copyright headers of the files passed on the command line.

    Returns
    -------
    int
        Process exit code: 0 when every file passes, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description="Check copyright headers in files.")
    parser.add_argument("filenames", nargs="*", help="Filenames to check (passed by pre-commit).")
    args = parser.parse_args()

    if not args.filenames:
        print("No files to check.")
        return 0

    current_year = datetime.now(tz=UTC).year
    starting_year = 2026

    with open(_COPYRIGHT_TEMPLATE, encoding="utf-8") as f:
        header_lines: list[str] = f.read().split("\n")

    problematic_files: list[Path] = []
    gpl_files: list[Path] = []

    for filename in (Path(f) for f in args.filenames):
        result = check_file_header(filename, header_lines, starting_year, current_year)
        if result.is_problematic:
            print(f"{filename} {result.error_msg}")
            problematic_files.append(filename)
        if result.has_gpl:
            gpl_files.append(filename)

    if problematic_files:
        print("header_check.py found files that might not have a copyright header:")
        for path in problematic_files:
            print(f"  {path}")
    if gpl_files:
        print("header_check.py found files that might have GPL copyright:")
        for path in gpl_files:
            print(f"  {path}")

    return 1 if (problematic_files or gpl_files) else 0


if __name__ == "__main__":
    sys.exit(main())
