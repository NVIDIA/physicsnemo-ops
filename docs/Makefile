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
PYTHON ?= python3
VENV := .venv
FERN_PORT ?= 3000
# Extra arguments for building the pages, for example make pages PAGES_ARGS=--strict
PAGES_ARGS ?=
# ID for `make preview`. The same ID keeps the same preview URL.
PREVIEW_ID ?=

.PHONY: setup pages check serve preview publish add-version

setup:
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --quiet -r requirements.txt

# The API pages, from docs/api.
pages:
	$(VENV)/bin/python fern/scripts/build_reference.py $(PAGES_ARGS)

# Checks the docs as CI does. Warnings from building the pages, such as
# cross-references to undocumented objects, fail it, and so do pages missing
# from the PhysicsNeMo outline (fern/outline.yml). `fern check` only warns
# about MDX that does not parse. `fern docs md check` fails on it.
check: PAGES_ARGS += --strict
check: pages
	$(VENV)/bin/python fern/scripts/check_outline.py
	fern check
	fern docs md check
	fern docs broken-links

serve: pages
	fern docs dev --port $(FERN_PORT)

# Publishing builds each past release listed with `ref:` in fern/docs.yml from
# a temporary checkout of its tag. Meanwhile git takes its hooks from
# fern/scripts/git-hooks, which builds that release's pages there.
preview publish: export GIT_CONFIG_COUNT = 1
preview publish: export GIT_CONFIG_KEY_0 = core.hooksPath
preview publish: export GIT_CONFIG_VALUE_0 = $(CURDIR)/fern/scripts/git-hooks
preview publish: export DOCS_PYTHON = $(CURDIR)/$(VENV)/bin/python

# A preview site. It needs FERN_TOKEN or `fern login`.
preview: pages
	fern generate --docs --preview $(if $(PREVIEW_ID),--id "$(PREVIEW_ID)")

# Publishes the site. CI does this on merges to main, with FERN_TOKEN.
publish: pages
	fern generate --docs

# Lists a past release in the version selector: make add-version VERSION=v1.2.0
add-version:
	$(PYTHON) fern/scripts/add_version.py $(VERSION)
