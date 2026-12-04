#!/usr/bin/env bash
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

# The commands every CI job runs, in one place (GitHub Actions calls this; so
# can a developer). Usage: scripts/ci.sh <job> [pytest args...]
#
#   lint           pre-commit (format, lint, licenses) + mypy
#   build          pure-Python wheel + sdist; install the wheel alone and
#                  import every frontend
#   test <mode>    the suite in one implementation mode, with a route report
#                  under reports/routes/<mode>.json:
#                    native   PNO_IMPL=-backend (the implementations in this repo)
#                    backend  the installed physicsnemo-ops-backend
#                  and coverage data under reports/coverage/
#   routes         merge reports/routes/*.json; fail if a registered
#                  implementation never ran on CPU or CUDA
#   coverage       combine reports/coverage/ and print a Markdown report
#
# GPU tests run when a CUDA device is visible; set PNO_REQUIRE_GPU=1 to make
# a missing GPU an error. `slow` tests are excluded unless PNO_CI_SLOW=1.
set -euo pipefail
cd "$(dirname "$0")/.."

job="${1:?usage: scripts/ci.sh <lint|build|test <mode>|routes|coverage>}"
shift

case "$job" in
  lint)
    uvx pre-commit run --all-files --show-diff-on-failure
    uv run --no-sync mypy src
    ;;
  build)
    rm -rf dist
    uv build -o dist
    uv venv -q --clear /tmp/pno-wheel-check
    uv pip install -q --python /tmp/pno-wheel-check dist/*.whl
    /tmp/pno-wheel-check/bin/python -c \
      "import physicsnemo_ops, physicsnemo_ops.ops, physicsnemo_ops.cuda; \
       from physicsnemo_ops import _backend; print('installed:', _backend.installed())"
    ;;
  test)
    mode="${1:?usage: scripts/ci.sh test <native|backend> [pytest args...]}"
    shift
    case "$mode" in
      native) export PNO_IMPL=-backend ;;
      backend)
        uv run --no-sync python -c \
          "from physicsnemo_ops import _backend; assert _backend.installed(), 'no backend installed'"
        ;;
      *) echo "unknown mode: $mode" >&2; exit 2 ;;
    esac
    marker="not slow"
    if [[ "${PNO_CI_SLOW:-0}" == "1" ]]; then marker=""; fi
    # Explicit paths: tests/conftest.py (which adds --route-report) only loads
    # before option parsing when the run names it.
    if [[ $# -eq 0 ]]; then set -- tests scripts/tests; fi
    mkdir -p reports/coverage
    COVERAGE_FILE="reports/coverage/.coverage.$mode" \
      uv run --no-sync pytest -p no:cacheprovider -n "${PNO_CI_WORKERS:-2}" \
      ${marker:+-m "$marker"} --route-report "reports/routes/$mode.json" \
      --cov --cov-report= "$@"
    ;;
  routes)
    (cd tests && uv run --no-sync python -m support.route_coverage merge ../reports/routes --check "$@")
    ;;
  coverage)
    # One data file per test job, possibly in per-artifact subfolders.
    export COVERAGE_FILE=reports/coverage/.coverage
    find reports/coverage -name '.coverage.*' -print0 | xargs -0 uvx coverage combine --keep >&2
    uvx coverage report --format=markdown
    ;;
  *)
    echo "unknown job: $job" >&2; exit 2
    ;;
esac
