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

"""Generate Fern API reference pages from Markdown pages with ``:::`` directives.

Each page in the source folder (``docs/api`` by default) is Markdown with
``::: dotted.path`` lines. Every directive is expanded with griffe, the loader
mkdocstrings uses, which reads the source statically: nothing is imported, so
no GPU or heavy dependencies are needed. Directive options use mkdocstrings
names, so the same pages also build with mkdocstrings in MkDocs.

Settings come from ``docs/api/reference.yml`` (owned by each repo), then from
the command line. Output goes to ``docs/fern/generated/api-reference`` and is
not committed.

Links to a section of an API page (``/api-reference/<page>#<anchor>``) from
the hand-written pages in ``docs/pages`` and from the API pages themselves are
checked too: ``fern docs broken-links`` checks pages, not anchors.

Managed by the PhysicsNeMo docs template; pull updates with ``copier update``.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import griffe
import yaml

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Defaults for every ``:::`` directive. Repos override them in reference.yml
# (``options:``) or per directive, with the same names as mkdocstrings.
DEFAULT_OPTIONS: dict[str, Any] = {
    "heading_level": 2,
    "show_root_heading": True,
    "show_root_full_path": False,
    "show_signature": True,
    "show_bases": True,
    "merge_init_into_class": True,
    "members": None,  # None: public members; a list: exactly these; false: none
    "inherited_members": False,  # true, or a list of inherited names to include
    "filters": ["!^_[^_]"],  # regexes; "!" excludes. Default hides _private names
    "members_order": "source",  # or "alphabetical"
    "show_if_no_docstring": False,
    "line_length": 76,
    "docstring_style": None,  # None: the repo-wide docstring_style
}

# mkdocstrings options that do not apply to Fern pages; accepted silently so
# the same pages work in both engines.
IGNORED_OPTIONS = {
    "docstring_section_style",
    "group_by_category",
    "separate_signature",
    "show_category_heading",
    "show_object_full_path",
    "show_root_members_full_path",
    "show_root_toc_entry",
    "show_signature_annotations",
    "show_source",
    "show_symbol_type_heading",
    "show_symbol_type_toc",
    "signature_crossrefs",
}


@dataclass
class Settings:
    """Where to read and write, and how to load the package."""

    root: Path
    source: Path
    output: Path
    pages: Path  # hand-written pages, whose links to API pages are checked
    route_prefix: str = "/api-reference"
    packages: list[str] = field(default_factory=list)
    search_paths: list[Path] = field(default_factory=list)
    extensions: list[str] = field(default_factory=list)
    docstring_style: str = "numpy"
    skip: set[str] = field(default_factory=set)
    page_routes: dict[str, str] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)
    strict: bool = False


def find_root(start: Path) -> Path:
    """Return the nearest folder above ``start`` that holds ``.git``."""
    for folder in (start, *start.parents):
        if (folder / ".git").exists():
            return folder
    return start


def load_settings(argv: list[str] | None = None) -> Settings:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="settings file (default: <source>/reference.yml)")
    parser.add_argument("--root", type=Path, help="repository root (default: nearest folder with .git)")
    parser.add_argument("--source", type=Path, help="folder of Markdown pages with ::: directives")
    parser.add_argument("--output", type=Path, help="folder for the generated MDX pages")
    parser.add_argument("--route-prefix", help="site path of the output folder, e.g. /api-reference")
    parser.add_argument("--package", action="append", default=[], help="import path to load (repeatable)")
    parser.add_argument("--strict", action="store_true", help="exit with an error on warnings")
    args = parser.parse_args(argv)

    root = (args.root or find_root(Path.cwd())).resolve()
    source = (root / (args.source or Path("docs/api"))).resolve()
    config_path = args.config or source / "reference.yml"
    config: dict[str, Any] = {}
    if config_path.exists():
        config = yaml.safe_load(config_path.read_text()) or {}
    elif args.config:
        raise SystemExit(f"error: settings file {config_path} not found")
    if args.source is None and config.get("source"):
        source = (root / config["source"]).resolve()

    def relative(value: str | Path) -> Path:
        return (root / value).resolve()

    unknown = set(config) - {
        "source", "output", "pages", "route_prefix", "packages", "search_paths", "extensions",
        "docstring_style", "skip", "page_routes", "options",
    }
    for key in sorted(unknown):
        print(f"warning: {config_path.name}: unknown setting {key!r} ignored", file=sys.stderr)

    return Settings(
        root=root,
        source=source,
        output=relative(args.output or config.get("output", "docs/fern/generated/api-reference")),
        pages=relative(config.get("pages", "docs/pages")),
        route_prefix="/" + str(args.route_prefix or config.get("route_prefix", "/api-reference")).strip("/"),
        packages=[*config.get("packages", []), *args.package],
        search_paths=[relative(p) for p in config.get("search_paths", ["."])],
        extensions=[str(e) for e in config.get("extensions", [])],
        docstring_style=config.get("docstring_style", "numpy"),
        skip=set(config.get("skip", [])),
        page_routes={str(k): str(v) for k, v in (config.get("page_routes") or {}).items()},
        options={**DEFAULT_OPTIONS, **(config.get("options") or {})},
        strict=args.strict,
    )


class Log:
    """Collects warnings so a run can fail on them with ``--strict``."""

    def __init__(self) -> None:
        self.warnings: list[str] = []

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)
            print(f"warning: {message}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Docstring clean-up (runs inside griffe, before sections are parsed)
# ---------------------------------------------------------------------------

SPHINX_ROLE = re.compile(
    r":(?:(?:py|std):)?(?P<role>class|func|meth|attr|mod|obj|data|exc|const|ref):`(?P<target>[^`]+)`"
)
LEGACY_HEADING = re.compile(
    r"^(?P<indent>[ \t]*)(?P<name>Parameters|Other Parameters|Returns|Yields|Receives|Raises|Warns|Attributes"
    r"|Notes|Examples|Warnings|See Also|References):[ \t]*\n(?P=indent)(?P<rule>-+)[ \t]*$",
    flags=re.MULTILINE,
)


def sphinx_role(match: re.Match[str]) -> str:
    """``:class:`~a.b.C``` -> ``[`C`][a.b.C]``; resolved to a link later."""
    target = match["target"].strip()
    explicit = re.fullmatch(r"(?P<label>.+?)\s*<(?P<target>[^<>]+)>", target)
    if explicit:
        label, target = explicit["label"].strip(), explicit["target"].strip()
    else:
        label = target
    if target.startswith("~"):
        target = target[1:]
        label = target.rsplit(".", 1)[-1]
    label = label.lstrip("~").removesuffix("()")
    target = target.removesuffix("()")
    if match["role"] == "ref":
        return f"`{label}`"
    return f"[`{label}`][{target}]"


class DocstringCleanup(griffe.Extension):
    """Normalize Sphinx-flavored NumPy docstrings for Markdown rendering.

    Converts inline roles such as ``:class:`~pkg.Name``` into cross-references
    and fixes section headings written with a trailing colon.
    """

    def on_instance(self, *, obj: griffe.Object, **kwargs: Any) -> None:
        if obj.docstring is None:
            return
        value = LEGACY_HEADING.sub(r"\g<indent>\g<name>\n\g<indent>\g<rule>", obj.docstring.value)
        obj.docstring.value = SPHINX_ROLE.sub(sphinx_role, value)


# ---------------------------------------------------------------------------
# Source pages
# ---------------------------------------------------------------------------

DIRECTIVE = re.compile(r"^:::[ \t]+(?P<path>[\w.]+)[ \t]*$")
FRONT_MATTER = re.compile(r"\A---\n(?P<yaml>.*?)\n---\n", re.S)
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)


@dataclass
class Directive:
    path: str
    options: dict[str, Any]
    line: int  # line of the ::: directive in the source page (after front matter)


@dataclass
class Page:
    source: Path
    title: str
    description: str = ""
    blocks: list[str | Directive] = field(default_factory=list)
    route: str = ""  # the page's full site path, for pages converted by build_pages.py

    @property
    def slug(self) -> str:
        return slugify(self.source.stem)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def parse_page(path: Path, log: Log) -> Page:
    text = path.read_text(encoding="utf-8")
    meta: dict[str, Any] = {}
    match = FRONT_MATTER.match(text)
    if match:
        meta = yaml.safe_load(match["yaml"]) or {}
        text = text[match.end() :]
    text = HTML_COMMENT.sub("", text)  # MDX does not allow HTML comments
    lines = text.split("\n")
    page = Page(source=path, title=str(meta.get("title") or ""), description=str(meta.get("description") or ""))
    prose: list[str] = []
    index = 0
    fence = None  # the marker of the code block being read, if any
    while index < len(lines):
        line = lines[index]
        if fence is not None or FENCE.match(line):
            if fence is None:
                fence = FENCE.match(line)["marker"]
            elif line.strip().startswith(fence) and not line.strip().strip(fence[0]):
                fence = None
            prose.append(line)
            index += 1
            continue
        if not page.title and line.startswith("# "):
            page.title = line[2:].strip().strip("`")
            index += 1
            continue
        match = DIRECTIVE.match(line)
        if not match:
            prose.append(line)
            index += 1
            continue
        if prose:
            page.blocks.append("\n".join(prose))
            prose = []
        directive_line = index + 1
        options_lines: list[str] = []
        index += 1
        while index < len(lines) and (lines[index].startswith("    ") or not lines[index].strip()):
            if not lines[index].strip() and not any(l.startswith("    ") for l in lines[index + 1 : index + 2]):
                break
            options_lines.append(lines[index][4:])
            index += 1
        try:
            config = (yaml.safe_load("\n".join(options_lines)) if options_lines else None) or {}
        except yaml.YAMLError as error:
            log.warn(f"{path.name}: options of ::: {match['path']} are not valid YAML ({error})")
            config = {}
        options = config.get("options", {}) if isinstance(config, dict) else {}
        page.blocks.append(Directive(match["path"], options or {}, directive_line))
    if prose:
        page.blocks.append("\n".join(prose))
    if not page.title:
        page.title = path.stem.replace("-", " ").replace("_", " ").title()
    return page


# ---------------------------------------------------------------------------
# Markdown to MDX
# ---------------------------------------------------------------------------

PLACEHOLDER = "\u0000{}\u0000"
PLACEHOLDER_RE = re.compile("\u0000(\\d+)\u0000")
FENCE = re.compile(r"^(?P<indent>[ \t]*)(?P<marker>`{3,}|~{3,})")
INLINE_CODE = re.compile(r"(?<![\\`])(?P<ticks>`+)(?!`)(?P<code>.+?)(?<!`)(?P=ticks)(?!`)", re.S)
AUTOREF = re.compile(r"\[(?P<text>(?:[^\[\]]|\[[^\]]*\])+?)\]\[(?P<target>[\w.:-]*)\]")
MD_LINK = re.compile(r"(?<!!)\[(?P<text>(?:[^\[\]]|\[[^\]]*\])*)\]\((?P<href>[^)\s]+)(?P<title>\s+\"[^\"]*\")?\)")
MATH = re.compile(r"\$\$.+?\$\$|(?<![\\$\w])\$(?=\S)[^$\n]+?(?<=\S)\$(?![\w$])", re.S)
MATH_ROLE = re.compile(r":math:`(?P<math>[^`]+)`")
ADMONITION = re.compile(r'^(?P<indent>[ \t]*)(?P<marker>!!!|\?\?\?\+?)[ \t]+(?P<kind>[\w-]+)(?:[ \t]+"(?P<title>[^"]*)")?[ \t]*$')
RST_DIRECTIVE = re.compile(r"^(?P<indent>[ \t]*)\.\.[ \t]+(?P<name>[\w-]+)::[ \t]*(?P<argument>.*)$")
CALLOUTS = {
    "note": "Note", "notes": "Note", "abstract": "Info", "info": "Info", "todo": "Info",
    "tip": "Tip", "hint": "Tip", "success": "Check", "check": "Check",
    "important": "Info", "seealso": "Info", "see-also": "Info", "see also": "Info",
    "question": "Info", "example": "Info", "quote": "Note",
    "warning": "Warning", "warnings": "Warning", "caution": "Warning", "attention": "Warning",
    "danger": "Error", "error": "Error", "failure": "Error", "bug": "Error",
    "deprecated": "Warning", "versionchanged": "Info", "versionadded": "Info",
}
CALLOUT_TITLES = {"seealso": "See also", "deprecated": "Deprecated", "versionadded": "Added", "versionchanged": "Changed"}


class Markdown:
    """Turns Markdown (and RST-flavored docstring text) into MDX.

    JSX and code are stashed behind placeholders while the text is escaped,
    so only prose is touched by the MDX escaping.
    """

    def __init__(self, resolve: Any, link: Any) -> None:
        self.resolve = resolve  # dotted path -> site URL or None
        self.link = link  # Markdown href -> site URL
        self.stash: list[str] = []

    def keep(self, text: str) -> str:
        self.stash.append(text)
        return PLACEHOLDER.format(len(self.stash) - 1)

    def convert(self, text: str) -> str:
        text = self.blocks(text.strip("\n"))
        text = self.inline(text)
        for _ in range(20):  # placeholders can be nested
            restored = PLACEHOLDER_RE.sub(lambda m: self.stash[int(m.group(1))], text)
            if restored == text:
                break
            text = restored
        return re.sub(r"\n{3,}", "\n\n", text).strip("\n")

    # Blocks ---------------------------------------------------------------

    def blocks(self, text: str) -> str:
        lines = text.split("\n")
        out: list[str] = []
        index = 0
        while index < len(lines):
            line = lines[index]
            fence = FENCE.match(line)
            if fence:
                block, index = self.take_fence(lines, index, fence["marker"])
                out.append(self.keep("\n".join(block)))
                continue
            if line.lstrip().startswith(">>>"):
                block = []
                while index < len(lines) and lines[index].strip():
                    block.append(lines[index].strip() if not block else lines[index][len(line) - len(line.lstrip()) :])
                    index += 1
                out.append(self.keep("```python\n" + "\n".join(block) + "\n```"))
                continue
            admonition = ADMONITION.match(line)
            if admonition:
                indent = len(admonition["indent"])
                body, index = self.take_indented(lines, index + 1, indent + 1)
                kind = admonition["kind"].lower()
                title = admonition["title"] if admonition["title"] is not None else kind.replace("-", " ").capitalize()
                out.append(self.callout(kind, title, "\n".join(body), collapsible=admonition["marker"].startswith("???")))
                continue
            directive = RST_DIRECTIVE.match(line)
            if directive:
                indent = len(directive["indent"])
                body, index = self.take_indented(lines, index + 1, indent + 1)
                out.append(self.rst_directive(directive["name"].lower(), directive["argument"].strip(), body))
                continue
            if line.rstrip().endswith("::") and not line.strip().startswith(".."):
                # RST literal block: "Example::" followed by an indented block.
                body, after = self.take_indented(lines, index + 1, len(line) - len(line.lstrip()) + 1)
                if body and any(b.strip() for b in body):
                    text_line = line.rstrip()[:-1]
                    out.extend([text_line if text_line.strip() != ":" else "", ""])
                    out.append(self.keep("```python\n" + "\n".join(body).strip("\n") + "\n```"))
                    index = after
                    continue
            out.append(line)
            index += 1
        return "\n".join(out)

    @staticmethod
    def take_fence(lines: list[str], start: int, marker: str) -> tuple[list[str], int]:
        block = [lines[start].strip()]
        language = block[0][len(marker) :].strip().split()
        if language and language[0] in {"pycon", "py", "python3"}:
            block[0] = marker + "python"
        indent = len(lines[start]) - len(lines[start].lstrip())
        index = start + 1
        while index < len(lines):
            current = lines[index]
            index += 1
            if current.strip().startswith(marker) and not current.strip().strip(marker[0]):
                block.append(current.strip())
                break
            block.append(current[indent:] if current[:indent].strip() == "" else current)
        return block, index

    @staticmethod
    def take_indented(lines: list[str], start: int, minimum: int) -> tuple[list[str], int]:
        """Lines indented at least ``minimum`` spaces (or blank), dedented."""
        body: list[str] = []
        index = start
        while index < len(lines):
            line = lines[index]
            if line.strip() and len(line) - len(line.lstrip()) < minimum:
                break
            body.append(line)
            index += 1
        while body and not body[-1].strip():
            body.pop()
            index -= 1
        nonblank = [len(b) - len(b.lstrip()) for b in body if b.strip()]
        cut = min(nonblank) if nonblank else 0
        return [b[cut:] for b in body], index

    def child(self) -> Markdown:
        """A converter for nested content, such as a callout's."""
        return Markdown(self.resolve, self.link)

    def callout(self, kind: str, title: str, body: str, collapsible: bool = False) -> str:
        content = self.child().convert(body)
        if collapsible:
            head, tail = f"<Accordion title={{{json.dumps(title)}}}>", "</Accordion>"
        else:
            component = CALLOUTS.get(kind, "Note")
            head = f"<{component} title={{{json.dumps(title)}}}>" if title else f"<{component}>"
            tail = f"</{component}>"
        return self.keep(f"{head}\n\n{content}\n\n{tail}")

    def rst_directive(self, name: str, argument: str, body: list[str]) -> str:
        text = "\n".join(body)
        if name in {"code-block", "code", "sourcecode"}:
            language = {"pycon": "python", "py": "python"}.get(argument, argument or "python")
            return self.keep(f"```{language}\n{text.strip()}\n```")
        if name == "math":
            return self.keep("$$\n" + (argument + "\n" if argument else "") + text.strip() + "\n$$")
        if name in CALLOUTS:
            title = CALLOUT_TITLES.get(name, name.capitalize())
            if name in {"deprecated", "versionadded", "versionchanged"} and argument:
                title = f"{title} in {argument}"
                argument = ""
            return self.callout(name, title, "\n".join(filter(None, [argument, text])))
        if name in {"rubric"}:
            return f"**{argument}**"
        # Unknown directive: keep its content, drop the markup.
        return "\n".join(filter(None, [argument, text]))

    # Inline ---------------------------------------------------------------

    def inline(self, text: str) -> str:
        # Sphinx's :math:`x` is math, not a code span.
        text = MATH_ROLE.sub(lambda m: self.keep(f"${m['math'].strip()}$"), text)
        # Code spans first, so links whose text contains code still match.
        text = INLINE_CODE.sub(lambda m: self.keep(m.group(0)), text)
        text = MATH.sub(lambda m: self.keep(m.group(0)), text)
        # [text][ref] with a "[ref]: url" line is an ordinary Markdown link.
        self.references = {m.lower() for m in re.findall(r"^[ \t]*\[([^\]]+)\]:[ \t]+\S", text, flags=re.M)}
        text = AUTOREF.sub(self.autoref, text)
        text = MD_LINK.sub(lambda m: self.keep(f"[{self.inline_text(m['text'])}]({self.link(m['href'])}{m['title'] or ''})"), text)
        text = re.sub(r"<(https?://[^>\s]+)>", lambda m: self.keep(f"[{m.group(1)}]({m.group(1)})"), text)
        return self.escape(text)

    def inline_text(self, text: str) -> str:
        return self.escape(text)

    def autoref(self, match: re.Match[str]) -> str:
        text = match["text"]
        if (match["target"] or text).lower() in getattr(self, "references", set()):
            return match.group(0)
        target = match["target"] or PLACEHOLDER_RE.sub(lambda m: self.stash[int(m.group(1))], text).strip("`")
        url = self.resolve(target)
        if url is None:
            return text  # plain text (inline code stays inline code)
        return self.keep(f"[{self.escape(text)}]({url})")

    @staticmethod
    def escape(text: str) -> str:
        # Fern reads $...$ as math, so dollar signs left after math is stashed
        # ("set $HOME and $PATH") are escaped too.
        text = re.sub(r"(?<!\\)([{}$])", r"\\\1", text)
        # Fern turns :name: into an emoji ("a:b:c" shows a b emoji), so such colons are split.
        text = re.sub(r":(?=[a-z0-9_+-]+:)", "\u0001", text)
        return text.replace("<", "&lt;").replace("\u0001", "<span>:</span>")


# ---------------------------------------------------------------------------
# Rendering objects
# ---------------------------------------------------------------------------

SECTION_LABELS = {
    "parameters": "Parameters",
    "other parameters": "Other parameters",
    "attributes": "Attributes",
    "returns": "Returns",
    "yields": "Yields",
    "receives": "Receives",
    "raises": "Raises",
    "warns": "Warns",
}
SECTION_ORDER = {
    "text": 0, "deprecated": 1, "parameters": 2, "other parameters": 3, "receives": 3, "attributes": 4,
    "returns": 5, "yields": 5, "raises": 6, "warns": 6, "admonition": 7, "examples": 8,
}
DECORATORS = [
    ("dataclass", "@dataclass"),
    ("classmethod", "@classmethod"),
    ("staticmethod", "@staticmethod"),
    ("abstractmethod", "@abstractmethod"),
    ("cached", "@cached_property"),
    ("property", "@property"),
]


@dataclass
class Node:
    """One object placed on a page, with its heading anchor and children."""

    obj: griffe.Object
    path: str  # dotted path as written, or parent path + name
    anchor: str
    level: int
    options: dict[str, Any]
    root: bool = False  # placed by a ::: directive (not a member)
    children: list[Node] = field(default_factory=list)


def target(obj: griffe.Object) -> griffe.Object:
    try:
        return obj.final_target if obj.is_alias else obj
    except griffe.AliasResolutionError:
        return obj


def has_docs(obj: griffe.Object) -> bool:
    if obj.docstring is not None and obj.docstring.value.strip():
        return True
    init = obj.members.get("__init__") if obj.is_class else None
    return bool(init is not None and target(init).docstring)


def passes_filters(name: str, filters: list[str]) -> bool:
    include = [f for f in filters if not f.startswith("!")]
    if any(re.search(f[1:], name) for f in filters if f.startswith("!")):
        return False
    return not include or any(re.search(f, name) for f in include)


class Site:
    """Loads the package and renders pages, keeping a map of symbol -> URL."""

    def __init__(self, settings: Settings, log: Log) -> None:
        self.settings = settings
        self.log = log
        for path in settings.search_paths:
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))  # for extensions shipped with the code
        extensions = [DocstringCleanup()]
        for spec in settings.extensions:
            name, _, rest = spec.partition(":")
            if name.endswith(".py"):
                spec = str((settings.root / name).resolve()) + (f":{rest}" if rest else "")
            extensions.append(spec)
        self.loader = griffe.GriffeLoader(
            search_paths=[str(p) for p in settings.search_paths],
            extensions=griffe.load_extensions(*extensions),
            docstring_parser=griffe.Parser(settings.docstring_style),
            allow_inspection=False,
        )
        self.loaded: set[str] = set()
        for package in settings.packages:
            self.load(package)
        self.urls: dict[str, str] = {}
        self.page_urls: dict[str, str] = {}

    def load(self, package: str) -> bool:
        if package in self.loaded:
            return True
        try:
            self.loader.load(package)
        except (ImportError, ModuleNotFoundError, griffe.LoadingError) as error:
            self.log.warn(f"cannot load {package!r}: {error}")
            return False
        self.loaded.add(package)
        self.loader.resolve_aliases(external=False, implicit=False)
        return True

    def lookup(self, path: str) -> griffe.Object | None:
        for attempt in range(2):
            try:
                return target(self.loader.modules_collection[path])
            except KeyError:
                if attempt == 0 and not self.load(path.split(".")[0]):
                    return None
        return None

    # Planning -------------------------------------------------------------

    def plan(self, page: Page, url: str) -> list[Node]:
        nodes = []
        used: set[str] = set()
        for block in page.blocks:
            if not isinstance(block, Directive):
                continue
            options = self.directive_options(block, page)
            obj = self.lookup(block.path)
            if obj is None:
                self.log.warn(f"{page.source.name}:{block.line}: ::: {block.path} not found")
                continue
            node = self.place(obj, block.path, options, int(options["heading_level"]), None, used)
            nodes.append(node)
            self.register(node, url)
        return nodes

    def directive_options(self, block: Directive, page: Page) -> dict[str, Any]:
        for key in block.options:
            if key not in DEFAULT_OPTIONS and key not in IGNORED_OPTIONS:
                self.log.warn(f"{page.source.name}: option {key!r} of ::: {block.path} is not supported (ignored)")
        return {**self.settings.options, **block.options}

    def place(self, obj: griffe.Object, path: str, options: dict, level: int, parent: Node | None, used: set[str]) -> Node:
        base = slugify(obj.name) if parent is None else f"{parent.anchor}-{slugify(obj.name)}"
        anchor = base if base and base not in used else slugify(obj.path)
        suffix = 2
        while anchor in used:
            anchor = f"{slugify(obj.path)}-{suffix}"
            suffix += 1
        used.add(anchor)
        node = Node(obj=obj, path=path, anchor=anchor, level=level, options=options, root=parent is None)
        if parent is None or options.get("_expand", False):
            child_options = {**options, "members": None, "inherited_members": False, "_expand": obj.is_module}
            # As in mkdocstrings: without a root heading, members take the root's level.
            hidden_root = parent is None and not options.get("show_root_heading", True)
            child_level = level if hidden_root else min(level + 1, 6)
            for member in self.members(obj, options):
                node.children.append(self.place(member, f"{path}.{member.name}", child_options, child_level, node, used))
        return node

    def members(self, obj: griffe.Object, options: dict) -> list[griffe.Object]:
        if not (obj.is_class or obj.is_module):
            return []
        names = options.get("members")
        if names is False:
            return []
        inherited = options.get("inherited_members", False)
        pool = dict(obj.members)
        if obj.is_class and inherited:
            for name, member in obj.all_members.items():
                if name not in pool and (inherited is True or name in inherited):
                    pool[name] = member
        if isinstance(names, list):
            chosen = []
            for name in names:
                member = pool.get(name) or (obj.all_members.get(name) if obj.is_class else None)
                if member is None:
                    self.log.warn(f"{obj.path} has no member {name!r}")
                    continue
                chosen.append(target(member))
            return chosen
        exports = set(obj.exports or []) if obj.is_module and obj.exports is not None else None
        # Attributes listed in the docstring's "Attributes" section are shown there already.
        listed = set()
        if obj.is_class and obj.docstring is not None:
            style = options.get("docstring_style") or self.settings.docstring_style
            for section in obj.docstring.parse(style):
                if section.kind.value == "attributes":
                    listed.update(item.name for item in section.value)
        chosen: list[tuple[bool, griffe.Object]] = []
        for name, member in pool.items():
            if obj.is_module and member.is_alias and (exports is None or name not in exports):
                continue  # imported names, unless listed in __all__
            if exports is not None and name not in exports:
                continue
            resolved = target(member)
            if resolved.is_module or (obj.is_class and resolved.is_class):
                continue
            if name == "__init__" and options.get("merge_init_into_class", True):
                continue
            if not passes_filters(name, options.get("filters") or []):
                continue
            if resolved.is_attribute and "property" not in resolved.labels:
                # Plain attributes need their own docstring: their name, type and
                # default are already in the class signature.
                if name in listed or not has_docs(resolved):
                    continue
            elif not options.get("show_if_no_docstring") and not has_docs(resolved):
                continue
            chosen.append((bool(getattr(member, "inherited", False)), resolved))
        if options.get("members_order") == "alphabetical":
            chosen.sort(key=lambda item: item[1].name)
        else:  # source order; inherited members after the class's own
            chosen.sort(key=lambda item: (item[0], item[1].lineno or 0))
        return [member for _, member in chosen]

    def register(self, node: Node, url: str) -> None:
        here = f"{url}#{node.anchor}"
        for name in {node.path, node.obj.path, node.obj.canonical_path}:
            self.urls.setdefault(name, here)
        for child in node.children:
            self.register(child, url)

    # Links ----------------------------------------------------------------

    def resolve(self, path: str, context: griffe.Object | None = None, quiet: bool = False) -> str | None:
        """Site URL for a dotted path, or None (rendered as plain text).

        Like Sphinx, a name that is not a full path is looked up relative to
        the object being documented: its class, then its module, and so on.
        """
        path = path.strip().strip("`").removesuffix("()").lstrip("~")
        candidates = [path]
        scope = context
        while scope is not None:
            candidates.append(f"{scope.path}.{path}")
            scope = scope.parent
        tops = {p.split(".")[0] for p in self.loaded}
        for candidate in candidates:
            if candidate in self.urls:
                return self.urls[candidate]
            if candidate.split(".")[0] not in tops:
                continue
            obj = self.lookup(candidate)
            if obj is None:
                continue
            for name in (obj.path, obj.canonical_path):
                if name in self.urls:
                    return self.urls[name]
            if obj.parent is not None and not obj.is_module:
                parent_url = self.urls.get(obj.parent.path) or self.urls.get(obj.parent.canonical_path)
                if parent_url:
                    return parent_url  # an undocumented member: link to its class
            break
        if not quiet and path.split(".")[0] in tops:
            self.log.warn(f"cross-reference to {path!r} has no documented target")
        return None

    def link_from(self, page: Page) -> Any:
        def link(href: str) -> str:
            if re.match(r"^(?:[a-z][\w+.-]*:|#|/)", href):
                return href
            path, _, fragment = href.partition("#")
            if path in self.settings.page_routes:
                url = self.settings.page_routes[path]
            elif path.endswith(".md"):
                resolved = PurePosixPath(page.source.relative_to(self.settings.source).parent.as_posix(), path)
                url = self.page_urls.get(PurePosixPath(*[p for p in resolved.parts if p != "."]).as_posix())
                if url is None:
                    self.log.warn(f"{page.source.name}: link to {href} is not an API page; add it to page_routes")
                    return href
            else:
                return href
            if fragment:
                url = self.urls.get(fragment, f"{url}#{fragment}") if "." in fragment else f"{url}#{fragment}"
            return url

        return link

    # Rendering ------------------------------------------------------------

    def render_page(self, page: Page, nodes: list[Node]) -> str:
        markdown = self.markdown(page)
        body: list[str] = []
        queue = list(nodes)
        for block in page.blocks:
            if isinstance(block, Directive):
                if queue and queue[0].path == block.path:
                    body.append(self.render_node(queue.pop(0), page))
            elif block.strip():
                body.append(markdown.convert(block))
        front = {"title": page.title}
        description = page.description or first_sentence(page, nodes)
        if description:
            front["description"] = description
        if page.route:
            front["slug"] = page.route.lstrip("/")
        relative = page.source.relative_to(self.settings.root).as_posix()
        header = "---\n" + yaml.safe_dump(front, sort_keys=False, allow_unicode=True, width=1000) + "---\n"
        return header + self.notice(relative) + "\n" + "\n\n".join(b for b in body if b.strip()) + "\n"

    @staticmethod
    def notice(source: str) -> str:
        return f"{{/* Generated by build_reference.py from {source}. Do not edit. */}}\n"

    def markdown(self, page: Page, context: griffe.Object | None = None) -> Markdown:
        return Markdown(lambda path: self.resolve(path, context), self.link_from(page))

    def text(self, value: str, page: Page, context: griffe.Object | None = None) -> str:
        return self.markdown(page, context).convert(value)

    def render_node(self, node: Node, page: Page) -> str:
        obj, options = node.obj, node.options
        blocks: list[str] = []
        if not (node.root and not options.get("show_root_heading", True)):
            name = obj.path if node.root and (obj.is_module or options.get("show_root_full_path")) else obj.name
            blocks.append(f"{'#' * node.level} {Markdown.escape(name).replace('_', chr(92) + '_')} [#{node.anchor}]")
        if options.get("show_signature", True) and not obj.is_module:
            blocks.append(f"```python\n{self.signature(obj, options)}\n```")
        if obj.is_class and options.get("show_bases", True):
            bases = [b for b in obj.bases if str(b) not in {"object", "Generic", "Protocol"} and not str(b).startswith("Generic[")]
            if bases:
                rendered = []
                for base in bases:
                    url = self.resolve(str(getattr(base, "canonical_path", base)), quiet=True)
                    rendered.append(f"[`{base}`]({url})" if url else f"`{base}`")
                blocks.append("Bases: " + ", ".join(rendered))
        merged = None
        if obj.is_class and options.get("merge_init_into_class", True):
            init = obj.members.get("__init__")
            merged = target(init) if init is not None else None
        blocks.extend(self.docstring(obj, merged, page, options))
        for child in node.children:
            blocks.append(self.render_node(child, page))
        return "\n\n".join(b.strip("\n") for b in blocks if b and b.strip())

    # Signatures ---------------------------------------------------------

    @staticmethod
    def parameter(parameter: griffe.Parameter) -> str:
        prefix = {"variadic positional": "*", "variadic keyword": "**", "var_positional": "*", "var_keyword": "**"}.get(parameter.kind.value, "")
        text = f"{prefix}{parameter.name}"
        if parameter.annotation is not None:
            text += f": {parameter.annotation}"
        if parameter.default is not None and not prefix:
            text += (" = " if parameter.annotation is not None else "=") + str(parameter.default)
        return text

    def signature(self, obj: griffe.Object, options: dict) -> str:
        decorators = [text for label, text in DECORATORS if label in obj.labels]
        if "cached" in obj.labels:
            decorators = [d for d in decorators if d != "@property"]
        if obj.is_attribute:
            annotation = obj.annotation
            text = f"{obj.name}: {annotation}" if annotation is not None else obj.name
            if obj.value is not None and "property" not in obj.labels:
                text += f" = {obj.value}"
            return "\n".join([*decorators, text])
        if obj.is_class:
            parameters = list(obj.parameters or [])
            head, returns = f"class {obj.name}", ""
        else:
            parameters = list(obj.parameters)
            head = f"{'async ' if 'async' in obj.labels else ''}def {obj.name}"
            returns = f" -> {obj.returns}" if obj.returns is not None else ""
        if parameters and parameters[0].name in {"self", "cls"} and (obj.is_class or obj.parent is not None and obj.parent.is_class):
            parameters = parameters[1:]
        parts: list[str] = []
        previous = None
        for parameter in parameters:
            kind = parameter.kind.value.replace("_", "-")
            if kind == "keyword-only" and previous not in {"keyword-only", "variadic positional"}:
                parts.append("*")
            if previous == "positional-only" and kind != "positional-only":
                parts.append("/")
            parts.append(self.parameter(parameter))
            previous = kind
        if previous == "positional-only":
            parts.append("/")
        if obj.is_class and not parts:
            return "\n".join([*decorators, head])
        single = f"{head}({', '.join(parts)}){returns}"
        if len(single) <= int(options.get("line_length", 76)) or not parts:
            body = single
        else:
            body = "\n".join([f"{head}(", *[f"    {part}," for part in parts], f"){returns}"])
        return "\n".join([*decorators, body])

    # Docstrings ---------------------------------------------------------

    def field(self, name: str, annotation: Any, default: Any, description: str, page: Page, required: bool = False, context: griffe.Object | None = None) -> str:
        attributes = [f"path={{{json.dumps(name)}}}"]
        if annotation is not None and str(annotation):
            attributes.append(f"type={{{json.dumps(str(annotation))}}}")
        if default is not None and str(default):
            attributes.append(f"default={{{json.dumps(str(default))}}}")
        if required:
            attributes.append("required")
        body = self.text(description, page, context) if description and description.strip() else ""
        if not body:
            return f"<ParamField {' '.join(attributes)} />"
        return f"<ParamField {' '.join(attributes)}>\n\n{body}\n\n</ParamField>"

    def typed_list(self, items: list[Any], page: Page, fallback: Any = None, context: griffe.Object | None = None) -> str:
        lines = []
        for item in items:
            annotation = item.annotation if item.annotation is not None else fallback
            parts = []
            if getattr(item, "name", ""):
                parts.append(f"**{Markdown.escape(item.name)}**")
            if annotation is not None and str(annotation):
                url = self.resolve(str(getattr(annotation, "canonical_path", annotation)), quiet=True)
                code = f"`{annotation}`"
                parts.append(f"[{code}]({url})" if url else code)
            text = self.text(item.description, page, context) if item.description else ""
            head = " ".join(parts)
            lines.append(f"- {head}: {text}" if head and text else f"- {head or text}")
        return "\n".join(lines)

    def docstring(self, obj: griffe.Object, merged: griffe.Object | None, page: Page, options: dict) -> list[str]:
        style = options.get("docstring_style") or self.settings.docstring_style
        sources = [d for d in (obj.docstring, merged.docstring if merged is not None else None) if d is not None]
        signature_owner = merged if merged is not None else obj
        signature = {p.name: p for p in (getattr(signature_owner, "parameters", None) or [])}
        sections = [section for docstring in sources for section in docstring.parse(style)]
        # NumPy order, also when the class and __init__ docstrings are merged.
        sections.sort(key=lambda s: SECTION_ORDER.get(s.kind.value, 5))
        blocks: list[str] = []
        for section in sections:
            kind = section.kind.value
            if kind == "text":
                blocks.append(self.text(section.value, page, obj))
            elif kind in {"parameters", "other parameters", "attributes"}:
                fields = []
                for item in section.value:
                    parameter = signature.get(item.name.lstrip("*"))
                    annotation = item.annotation if item.annotation is not None else (parameter.annotation if parameter else None)
                    default = getattr(item, "default", None)
                    if default is None and parameter is not None and parameter.default is not None:
                        default = parameter.default
                    required = bool(
                        kind == "parameters" and parameter is not None and parameter.default is None
                        and parameter.kind.value.replace("_", "-") not in {"variadic positional", "variadic keyword"}
                    )
                    fields.append(self.field(item.name, annotation, default, item.description, page, required, obj))
                blocks.append(f"**{SECTION_LABELS[kind]}**\n\n" + "\n\n".join(fields))
            elif kind in {"returns", "yields", "receives"}:
                fallback = obj.returns if obj.is_function and kind == "returns" else None
                blocks.append(f"**{SECTION_LABELS[kind]}**\n\n" + self.typed_list(section.value, page, fallback, obj))
            elif kind in {"raises", "warns"}:
                blocks.append(f"**{SECTION_LABELS[kind]}**\n\n" + self.typed_list(section.value, page, None, obj))
            elif kind == "examples":
                parts = []
                for sub_kind, value in section.value:
                    if sub_kind.value == "examples":
                        parts.append(f"```python\n{value.strip()}\n```")
                    else:
                        parts.append(self.text(value, page, obj))
                blocks.append("**Examples**\n\n" + "\n\n".join(parts))
            elif kind == "admonition":
                admonition = section.value
                callout_kind = str(admonition.kind).lower()
                title = section.title or callout_kind.replace("-", " ").capitalize()
                description = admonition.description
                if callout_kind in {"see-also", "see also", "seealso"}:
                    description = self.see_also(description)
                markdown = self.markdown(page, obj)
                blocks.append(markdown.convert(markdown.callout(callout_kind, title, description)))
            elif kind == "deprecated":
                version = getattr(section.value, "version", "")
                title = f"Deprecated in {version}" if version else "Deprecated"
                markdown = self.markdown(page, obj)
                blocks.append(markdown.convert(markdown.callout("deprecated", title, section.value.description)))
            else:
                self.log.warn(f"{obj.path}: docstring section {kind!r} is not rendered")
        return [b for b in blocks if b.strip()]

    @staticmethod
    def see_also(text: str) -> str:
        """NumPy "See Also" entries (``name, name : description``) as a list of references."""
        items: list[str] = []
        for line in text.split("\n"):
            entry = re.match(r"^(?P<names>[\w.~`]+(?:\s*,\s*[\w.~`]+)*)\s*(?::\s*(?P<description>.*))?$", line)
            if entry and not line.startswith((" ", "\t")):
                names = [n.strip().strip("`").lstrip("~") for n in entry["names"].split(",")]
                refs = ", ".join(f"[`{n.rsplit('.', 1)[-1] if n.startswith('~') else n}`][{n}]" for n in names)
                items.append(f"- {refs}" + (f": {entry['description']}" if entry["description"] else ""))
            elif line.strip() and items:
                items[-1] += " " + line.strip()
            elif line.strip():
                items.append(line)
        return "\n".join(items)


def first_sentence(page: Page, nodes: list[Node] = ()) -> str:
    """A description for search results: the first sentence of the page's text,
    or else of the first documented object's docstring."""
    paragraphs = [b.strip().split("\n\n", 1)[0] for b in page.blocks if isinstance(b, str) and b.strip()]
    paragraphs += [n.obj.docstring.value.strip().split("\n\n", 1)[0] for n in nodes if n.obj.docstring]
    for paragraph in paragraphs:
        if paragraph.lstrip().startswith(("!!!", "???", "```", "<", "|", "-", "*", "#", "{/*")):
            continue
        paragraph = re.sub(r"\[([^\]]+)\]\[[^\]]*\]|\[([^\]]+)\]\([^)]+\)", lambda m: m[1] or m[2], paragraph)
        paragraph = " ".join(paragraph.split())
        if paragraph:
            return re.split(r"(?<=[.!?])\s", paragraph, maxsplit=1)[0]
    return ""


# ---------------------------------------------------------------------------
# Links to sections of API pages
# ---------------------------------------------------------------------------

HEADING = re.compile(r"^#{1,6}[ \t]+(?P<text>.*?)(?:[ \t]+\[#(?P<id>[^\]\s]+)\])?[ \t]*$")
MDX_COMMENT = re.compile(r"\{/\*.*?\*/\}", re.S)


def unfenced_lines(text: str) -> Iterator[tuple[int, str]]:
    """Numbered lines outside fenced code blocks."""
    fence = None
    for number, line in enumerate(text.split("\n"), 1):
        if fence is None:
            match = FENCE.match(line)
            if match:
                fence = match["marker"]
            else:
                yield number, line
        elif line.strip().startswith(fence) and not line.strip().strip(fence[0]):
            fence = None


def heading_slug(text: str) -> str:
    """The anchor Fern gives a heading without ``[#id]``: GitHub's, e.g. "What's new? (v2)" -> "whats-new-v2"."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = html.unescape(re.sub(r"\\(.)", r"\1", text)).replace("`", "").replace("*", "")
    return re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-")


def heading_ids(text: str) -> set[str]:
    """Anchors of the sections of an MDX page."""
    ids: set[str] = set()
    seen: dict[str, int] = {}
    for _, line in unfenced_lines(FRONT_MATTER.sub("", text, count=1)):
        heading = HEADING.match(line)
        if heading is None:
            continue
        if heading["id"]:
            ids.add(heading["id"])
            continue
        slug = heading_slug(heading["text"])
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        ids.add(f"{slug}-{count}" if count else slug)
    return ids


def check_links(settings: Settings, log: Log, sections: dict[str, set[str]], rendered: list[tuple[Page, str]]) -> None:
    """Warn about links to an anchor that an API page doesn't have.

    ``sections`` maps each API page's URL to its anchors. Links to other pages
    are left to ``fern docs broken-links``.
    """
    link = re.compile(
        r"(?<=[(\"'])(?P<url>(?P<page>" + re.escape(settings.route_prefix.rstrip("/"))
        + r"(?:/[^\s\"'()#?]*)?)#(?P<anchor>[^\s\"')]+))"
    )

    def blank(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")  # keeps line numbers

    def broken(text: str) -> Iterator[tuple[int, str]]:
        text = MDX_COMMENT.sub(blank, HTML_COMMENT.sub(blank, text))
        for number, line in unfenced_lines(text):
            for match in link.finditer(INLINE_CODE.sub("", line)):
                anchors = sections.get(match["page"].rstrip("/") or "/")
                if anchors is not None and match["anchor"] not in anchors:
                    yield number, match["url"]

    hand_written = sorted(p for p in settings.pages.rglob("*") if p.suffix in {".md", ".mdx"}) if settings.pages.is_dir() else []
    for path in hand_written:
        try:
            shown = path.relative_to(settings.root).as_posix()
        except ValueError:
            shown = str(path)
        for number, url in broken(path.read_text(encoding="utf-8")):
            log.warn(f"{shown}:{number}: link to {url}: the API page has no such anchor")
    for page, text in rendered:
        for _, url in broken(text):
            log.warn(f"{page.source.name}: link to {url}: the API page has no such anchor")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build(settings: Settings, log: Log) -> int:
    sources = sorted(p for p in settings.source.rglob("*.md") if p.relative_to(settings.source).as_posix() not in settings.skip)
    if not sources:
        log.warn(f"no Markdown pages in {settings.source}")
    pages = [parse_page(path, log) for path in sources]
    site = Site(settings, log)

    def url_for(page: Page) -> str:
        parts = [slugify(p) for p in page.source.relative_to(settings.source).with_suffix("").parts]
        if parts[-1] == "index":
            parts = parts[:-1]
        return "/".join([settings.route_prefix.rstrip("/"), *parts]) or "/"

    for page in pages:
        site.page_urls[page.source.relative_to(settings.source).as_posix()] = url_for(page)
    plans = [(page, site.plan(page, url_for(page))) for page in pages]

    if settings.output.exists():
        shutil.rmtree(settings.output)
    settings.output.mkdir(parents=True)
    rendered = []
    for page, nodes in plans:
        destination = settings.output / page.source.relative_to(settings.source).with_suffix(".mdx")
        destination.parent.mkdir(parents=True, exist_ok=True)
        text = site.render_page(page, nodes)
        destination.write_text(text, encoding="utf-8")
        rendered.append((page, text))
    check_links(settings, log, {url_for(page): heading_ids(text) for page, text in rendered}, rendered)
    try:
        shown = settings.output.relative_to(Path.cwd())
    except ValueError:
        shown = settings.output
    print(f"Wrote {len(pages)} pages to {shown}" + (f" ({len(log.warnings)} warnings)" if log.warnings else ""))
    return 1 if settings.strict and log.warnings else 0


def main(argv: list[str] | None = None) -> int:
    settings = load_settings(argv)
    return build(settings, Log())


if __name__ == "__main__":
    sys.exit(main())
