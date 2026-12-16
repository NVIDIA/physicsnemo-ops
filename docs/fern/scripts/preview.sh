#!/usr/bin/env bash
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

# Managed by the PhysicsNeMo docs template. Pull updates with `copier update`.
#
# Publishes a Fern preview of the docs for a pull request and links it in a
# comment there; `preview.sh delete` deletes the preview. The docs workflows run
# it from the repository root, after `make -C docs setup`, with PR (the pull
# request number), SHA (its head commit), FERN_TOKEN and GH_TOKEN set.
set -euo pipefail

# Preview IDs are shared by every repo in the Fern organization, so the ID names
# the repo. Reusing it on each run keeps one URL per pull request.
id="${GITHUB_REPOSITORY//\//-}-pr-$PR"
comments="repos/$GITHUB_REPOSITORY/issues/$PR/comments"
marker="<!-- docs-preview -->"

# This script's comment on the pull request, if there is one.
existing=$(gh api "$comments" --paginate --jq '.[]
  | select(.user.login == "github-actions[bot]" and (.body | startswith("<!-- docs-preview -->")))
  | .id')
existing=${existing%%$'\n'*}

if [[ "${1:-}" == delete ]]; then
  [[ -n "$existing" ]] || exit 0  # no preview was published
  if (cd docs && fern docs preview delete --id "$id"); then
    gh api --method PATCH "repos/$GITHUB_REPOSITORY/issues/comments/$existing" \
      -f body="$marker"$'\n'"The docs preview was deleted when this pull request closed." > /dev/null
  else
    echo "::warning::Couldn't delete the docs preview $id."
  fi
  exit 0
fi

if [[ -z "${FERN_TOKEN:-}" ]]; then
  echo "::warning::No docs preview: the DOCS_FERN_TOKEN secret isn't set."
  exit 0
fi

log=$(mktemp)
# The build runs the pull request's code, which has no use for the GitHub token.
env -u GH_TOKEN -u GITHUB_TOKEN make -C docs preview PREVIEW_ID="$id" 2>&1 | tee "$log"
# Fern prints "Published docs to <url> (<url>)", in color in CI.
url=$(sed $'s/\x1b\\[[0-9;]*m//g' "$log" | grep -o 'Published docs to https://[^ ]*' | tail -n 1 | cut -d ' ' -f 4) || true
if [[ -z "$url" ]]; then
  echo "::error::Fern's output has no preview URL."
  exit 1
fi

body="$marker
**Docs preview:** $url

Built from $SHA. The preview is deleted when this pull request closes."
if [[ -n "$existing" ]]; then
  gh api --method PATCH "repos/$GITHUB_REPOSITORY/issues/comments/$existing" -f body="$body" > /dev/null
else
  gh api "$comments" -f body="$body" > /dev/null
fi
echo "Docs preview: $url" >> "${GITHUB_STEP_SUMMARY:-/dev/null}"
