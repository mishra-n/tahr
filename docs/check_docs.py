"""Check the documentation: run its code blocks and resolve its links.

    python docs/check_docs.py            # both checks
    python docs/check_docs.py --links    # links only (no tahr import needed)

Code blocks: every fenced ```python block of README.md and docs/*.md is executed, the
blocks of one file in order in one namespace, inside a temporary directory, with
matplotlib's Agg backend. A block preceded by the line ``<!-- illustrative -->`` is skipped
(it needs external software, data or a long run).

Links: every relative Markdown link in README.md, AGENTS.md, CLAUDE.md, CHANGELOG.md,
docs/, skills/ and the markdown cells of tutorials/*.ipynb must point to an existing file,
and a ``#fragment`` to a heading of that file (GitHub anchor rules).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
import traceback
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FENCE = re.compile(r"^```(\w*)[^\n]*\n(.*?)^```", re.S | re.M)
LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)\)")
ILLUSTRATIVE = "<!-- illustrative -->"


def code_blocks(path: Path):
    text = path.read_text()
    for m in FENCE.finditer(text):
        if m.group(1) != "python":
            continue
        before = text[: m.start()].rstrip().splitlines()
        skip = bool(before) and before[-1].strip() == ILLUSTRATIVE
        line = text[: m.start()].count("\n") + 1
        yield line, m.group(2), skip


def run_blocks(files) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    failures = 0
    cwd = os.getcwd()
    for path in files:
        blocks = list(code_blocks(path))
        if not blocks:
            continue
        # a registered module, so code that looks itself up in sys.modules (dataclasses) works
        module = types.ModuleType("__docs__")
        sys.modules["__docs__"] = module
        ns = module.__dict__
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                for line, src, skip in blocks:
                    rel = path.relative_to(ROOT)
                    if skip:
                        print(f"SKIP {rel}:{line} (illustrative)")
                        continue
                    t0 = time.perf_counter()
                    try:
                        exec(compile(src, f"{rel}:{line}", "exec"), ns)
                        print(f"OK   {rel}:{line} ({time.perf_counter() - t0:.1f} s)")
                    except Exception:
                        failures += 1
                        print(f"FAIL {rel}:{line}")
                        traceback.print_exc(limit=3)
                    plt.close("all")
            finally:
                os.chdir(cwd)
    return failures


def _slug(heading: str) -> str:
    s = heading.strip().lower()
    s = re.sub(r"[`*_]", "", s)
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    if path.suffix == ".ipynb":
        cells = json.loads(path.read_text())["cells"]
        text = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    else:
        text = FENCE.sub("", path.read_text())
    return {_slug(m.group(1)) for m in re.finditer(r"^#+\s+(.*)$", text, re.M)}


def _link_sources():
    names = ["README.md", "AGENTS.md", "CLAUDE.md", "CHANGELOG.md"]
    files = [ROOT / n for n in names if (ROOT / n).exists()]
    files += sorted((ROOT / "docs").glob("*.md")) + sorted((ROOT / "skills").glob("**/*.md"))
    for path in files:
        yield path, FENCE.sub("", path.read_text())
    for nb in sorted((ROOT / "tutorials").glob("*.ipynb")):
        cells = json.loads(nb.read_text())["cells"]
        yield nb, "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")


def check_links() -> int:
    bad = 0
    n = 0
    for path, text in _link_sources():
        for m in LINK.finditer(text):
            target = m.group(1)
            if re.match(r"^[a-z]+:", target):
                continue
            n += 1
            file_part, _, frag = target.partition("#")
            dest = path if not file_part else (path.parent / file_part).resolve()
            rel = path.relative_to(ROOT)
            if not dest.exists():
                print(f"BROKEN {rel}: {target} (no such file)")
                bad += 1
            elif frag and dest.is_file() and dest.suffix in (".md", ".ipynb") \
                    and frag not in _anchors(dest):
                print(f"BROKEN {rel}: {target} (no heading '#{frag}')")
                bad += 1
    print(f"links: {n} checked, {bad} broken")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--links", action="store_true", help="only check links")
    ap.add_argument("files", nargs="*", help="Markdown files to run (default: README.md and docs/*.md)")
    args = ap.parse_args(argv)
    bad = check_links()
    if not args.links:
        files = [Path(f).resolve() for f in args.files] or \
            [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md"))
        failed = run_blocks(files)
        print(f"code blocks: {failed} failed")
        bad += failed
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
