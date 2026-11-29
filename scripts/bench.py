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

"""Local benchmark pipeline driver.

Usage:
    uv run python scripts/bench.py run [--cpu | --gpu] [--full] [--filter EXPR] [--peer-smoke]
    uv run python scripts/bench.py compare <dirA> <dirB> [--threshold 1.15]
    uv run python scripts/bench.py peers <dir> [--format md]
    uv run python scripts/bench.py render [dirs ...] [--serve]

`run` executes the pytest-benchmark suites for the selected streams and
writes python-{cpu,gpu}.json under bench-results/<sha>-<timestamp>/. Set
PNO_IMPL to choose the implementations measured (e.g. PNO_IMPL=-backend for
the native ones).
`compare` prints a ratio table (median vs median) across two result
directories.
`peers` prints, for one result directory, each `pno` case next to its
framework peers.
`render` builds a local chart page (bench-results/site/) from every result
directory, in the data layout github-action-benchmark uses; --serve opens it
on http://localhost:8000.
`run --peer-smoke` runs only the `peer_smoke` cases (one small case per op
family), a quick pno-vs-peer check.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import bench_extract  # sibling module: shared raw-JSON -> median extraction

REPO = Path(__file__).resolve().parent.parent


def _run(cmd: list[str], **kwargs) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, **kwargs)  # noqa: S603


def run_stream(
    stream: str, out_dir: Path, full: bool, expr: str | None, peer_smoke: bool = False
) -> None:
    """Run the benchmark suite for one stream ('cpu' or 'gpu')."""
    env = dict(os.environ)
    if full:
        env["PNO_BENCH_FULL"] = "1"

    marker = "gpu" if stream == "gpu" else "not gpu"
    if peer_smoke:
        marker = f"peer_smoke and {marker}"
    suites = [REPO / "benchmarks" / "python"]
    pytest_cmd = [
        "uv",
        "run",
        "--no-sync",
        "pytest",
        *map(str, suites),
        "-m",
        marker,
        "--benchmark-only",
        "-q",
        f"--benchmark-json={out_dir / f'python-{stream}.json'}",
    ]
    if expr is not None:
        pytest_cmd += ["-k", expr]
    _run(pytest_cmd, env=env)


def cmd_run(args: argparse.Namespace) -> int:
    sha = subprocess.run(  # noqa: S603
        ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    out_dir = (
        Path(args.out)
        if args.out
        else REPO / "bench-results" / f"{sha}-{time.strftime('%Y%m%d-%H%M%S')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    streams = ["cpu", "gpu"]
    if args.cpu:
        streams = ["cpu"]
    elif args.gpu:
        streams = ["gpu"]
    for stream in streams:
        run_stream(stream, out_dir, args.full, args.filter, args.peer_smoke)
    print(f"\nresults: {out_dir}")
    return 0


def _load_results(result_dir: Path) -> dict[str, float]:
    """Flatten a result dir to {benchmark name: seconds}."""
    out: dict[str, float] = {}
    for path in sorted(result_dir.glob("python-*.json")):
        doc = json.loads(path.read_text())
        for bench in doc.get("benchmarks", []):
            out[bench["fullname"]] = bench["stats"]["median"]
            for key, value in (bench.get("extra_info") or {}).items():
                if isinstance(value, (int, float)) and key.endswith("_s"):
                    out[f"{bench['fullname']}::{key}"] = float(value)
    return out


def cmd_compare(args: argparse.Namespace) -> int:
    a = _load_results(Path(args.dir_a))
    b = _load_results(Path(args.dir_b))
    common = sorted(set(a) & set(b))
    if not common:
        print("no common benchmarks between the two result directories")
        return 1

    regressions = 0
    width = max(len(name) for name in common)
    print(f"{'benchmark':<{width}}  {'A':>12}  {'B':>12}  {'B/A':>7}")
    for name in common:
        ratio = b[name] / a[name] if a[name] > 0 else float("inf")
        flag = ""
        if ratio >= args.threshold:
            flag = "  <-- slower"
            regressions += 1
        elif ratio <= 1.0 / args.threshold:
            flag = "  (faster)"
        print(
            f"{name:<{width}}  {a[name] * 1e3:>10.3f}ms  {b[name] * 1e3:>10.3f}ms"
            f"  {ratio:>6.2f}x{flag}"
        )
    only_a = sorted(set(a) - set(b))
    only_b = sorted(set(b) - set(a))
    if only_a:
        print(
            f"\nonly in A ({len(only_a)}): {', '.join(only_a[:5])}{' ...' if len(only_a) > 5 else ''}"
        )
    if only_b:
        print(
            f"only in B ({len(only_b)}): {', '.join(only_b[:5])}{' ...' if len(only_b) > 5 else ''}"
        )
    print(f"\n{regressions} regression(s) at threshold {args.threshold}x")
    return 1 if regressions else 0


# Longest-match-first so "pno-notrim" wins over "pno".
_PEER_IMPLS = [
    "pno-notrim",
    "pno",
    "torch-native",
    "torch-composite",
    "torch-sdpa",
    "torch_scatter",
    "torch-sort",
    "cuml-rbc",
    "cupyx-native",
    "jax-native",
    "scipy-ckdtree",
]


def _split_impl(params: str) -> tuple[str, str] | None:
    for impl in _PEER_IMPLS:
        if params == impl or params.startswith(impl + "-"):
            return impl, params[len(impl) + 1 :] or "-"
    return None


def cmd_peers(args: argparse.Namespace) -> int:
    """Per-case speedups of pno vs the framework-native peers, one run dir."""
    groups: dict[tuple[str, str], dict[str, float]] = {}
    for path in sorted(Path(args.result_dir).glob("python-*.json")):
        doc = json.loads(path.read_text())
        for bench in doc.get("benchmarks", []):
            full = bench["fullname"]  # file.py::func[params]
            if "[" not in full:
                continue
            head, params = full[:-1].split("[", 1)
            head = head.split("/")[-1].replace(".py::", "::")
            split = _split_impl(params)
            if split is None:
                continue
            impl, case = split
            groups.setdefault((head, case), {})[impl] = bench["stats"]["median"]

    md = args.format == "md"
    rows = 0
    if md:
        print("| benchmark | case | pno | peer | speedup |")
        print("| --- | --- | --- | --- | --- |")
    for (head, case), impls in sorted(groups.items()):
        base = impls.get("pno") or impls.get("pno-notrim")
        peers = {k: v for k, v in impls.items() if not k.startswith("pno")}
        if base is None or not peers:
            continue
        for peer, t in sorted(peers.items()):
            speedup = t / base
            rows += 1
            if md:
                print(
                    f"| {head} | {case} | {base * 1e3:.3f} ms "
                    f"| {peer} {t * 1e3:.3f} ms | {speedup:.2f}x |"
                )
            else:
                mark = "" if 0.9 <= speedup <= 1.1 else (" +" if speedup > 1.1 else " -")
                print(
                    f"{head:<44} {case:<32} pno {base * 1e3:>9.3f} ms | "
                    f"{peer:<15} {t * 1e3:>9.3f} ms  {speedup:>6.2f}x{mark}"
                )
    if rows == 0:
        print("no pno-vs-peer pairs found (needs python-*.json with impl params)")
        return 1
    return 0


def _suite_entries(run_dir: Path) -> dict[str, dict]:
    """One chart entry per suite in a run dir (BENCHMARK_DATA layout)."""
    sha = run_dir.name.split("-")[0]
    date_ms = int(run_dir.stat().st_mtime * 1000)
    entries: dict[str, dict] = {}
    for path in sorted(run_dir.glob("*.json")):
        suite = path.stem  # python-cpu / python-gpu
        doc = json.loads(path.read_text())
        # Same median extraction as scripts/bench_extract.py.
        commit = doc.get("commit_info") or {}
        sha = (commit.get("id") or sha)[:12]
        benches = bench_extract.pytest_medians(doc)
        if benches:
            entries[suite] = {
                "commit": {"id": sha, "message": run_dir.name, "url": "", "timestamp": ""},
                "date": date_ms,
                "tool": "customSmallerIsBetter",
                "benches": benches,
            }
    return entries


_SITE_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>physicsnemo-ops benchmarks (local)</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
 body { font-family: system-ui, sans-serif; margin: 2rem; }
 .chart { display: inline-block; width: 460px; margin: 8px; }
 input { width: 30em; padding: 4px; margin-bottom: 1rem; }
 details { margin-bottom: 1rem; } summary { font-size: 1.2rem; cursor: pointer; }
</style></head><body>
<h1>physicsnemo-ops benchmarks (local preview)</h1>
<p>All suites chart the median
time per iteration — smaller is better.</p>
<input id="filter" placeholder="filter benchmarks (substring)...">
<div id="suites"></div>
<script src="data.js"></script>
<script>
const data = window.BENCHMARK_DATA;
const root = document.getElementById('suites');
function render(filter) {
  root.innerHTML = '';
  for (const [suite, runs] of Object.entries(data.entries)) {
    const names = [...new Set(runs.flatMap(r => r.benches.map(b => b.name)))]
      .filter(n => n.toLowerCase().includes(filter));
    if (!names.length) continue;
    const det = document.createElement('details');
    det.open = filter !== '' || names.length <= 40;
    det.innerHTML = `<summary>${suite} (${names.length})</summary>`;
    const box = document.createElement('div');
    det.appendChild(box); root.appendChild(det);
    for (const name of names) {
      const div = document.createElement('div'); div.className = 'chart';
      const canvas = document.createElement('canvas');
      div.appendChild(canvas); box.appendChild(div);
      const points = runs.map(r => {
        const b = r.benches.find(b => b.name === name);
        return b ? b.value : null;
      });
      new Chart(canvas, {
        type: 'line',
        data: { labels: runs.map(r => r.commit.message),
                datasets: [{ label: name, data: points,
                             borderColor: '#76b900', tension: 0.15 }] },
        options: { animation: false,
                   scales: { y: { beginAtZero: true } },
                   plugins: { legend: { display: false },
                              title: { display: true, text: name,
                                       font: { size: 11 } } } },
      });
    }
  }
}
document.getElementById('filter').addEventListener('input',
  e => render(e.target.value.toLowerCase()));
render('');
</script></body></html>
"""


def cmd_render(args: argparse.Namespace) -> int:
    results_root = REPO / "bench-results"
    run_dirs = (
        [Path(d) for d in args.dirs]
        if args.dirs
        else sorted(d for d in results_root.iterdir() if d.is_dir() and d.name != "site")
    )
    entries: dict[str, list[dict]] = {}
    for run_dir in run_dirs:
        for suite, entry in _suite_entries(run_dir).items():
            entries.setdefault(suite, []).append(entry)
    if not entries:
        print("no result directories found — run `scripts/bench.py run` first")
        return 1

    site = results_root / "site"
    site.mkdir(parents=True, exist_ok=True)
    payload = {"lastUpdate": int(time.time() * 1000), "repoUrl": "", "entries": entries}
    (site / "data.js").write_text(f"window.BENCHMARK_DATA = {json.dumps(payload, indent=1)}\n")
    (site / "index.html").write_text(_SITE_HTML)
    n_runs = len(run_dirs)
    print(f"rendered {len(entries)} suites x {n_runs} run(s) -> {site}/index.html")

    if args.serve:
        import http.server

        os.chdir(site)
        print("serving http://localhost:8000 (Ctrl-C to stop)")
        http.server.HTTPServer(
            ("localhost", 8000), http.server.SimpleHTTPRequestHandler
        ).serve_forever()
    return 0


def main() -> int:
    """Parse arguments and dispatch to the chosen subcommand."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run the benchmark suites")
    stream = p_run.add_mutually_exclusive_group()
    stream.add_argument("--cpu", action="store_true", help="CPU stream only")
    stream.add_argument("--gpu", action="store_true", help="GPU stream only")
    p_run.add_argument("--full", action="store_true", help="PNO_BENCH_FULL=1 (the full tier)")
    p_run.add_argument("--filter", help="substring filter (pytest -k)")
    p_run.add_argument("--out", help="output directory (default bench-results/<sha>-<ts>)")
    p_run.add_argument(
        "--peer-smoke",
        action="store_true",
        help="peer_smoke cases only (pno cases also run if the backend is installed)",
    )
    p_run.set_defaults(func=cmd_run)

    p_cmp = sub.add_parser("compare", help="ratio table between two result dirs")
    p_cmp.add_argument("dir_a")
    p_cmp.add_argument("dir_b")
    p_cmp.add_argument("--threshold", type=float, default=1.15)
    p_cmp.set_defaults(func=cmd_compare)

    p_peers = sub.add_parser("peers", help="pno-vs-framework-native speedup table for one run")
    p_peers.add_argument("result_dir")
    p_peers.add_argument("--format", choices=["table", "md"], default="table")
    p_peers.set_defaults(func=cmd_peers)

    p_render = sub.add_parser("render", help="build the local chart page from result dirs")
    p_render.add_argument("dirs", nargs="*", help="result dirs (default: all of bench-results/)")
    p_render.add_argument("--serve", action="store_true", help="serve on http://localhost:8000")
    p_render.set_defaults(func=cmd_render)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
