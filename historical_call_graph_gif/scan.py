# Copyright 2026 Joe Esquibel
# SPDX-License-Identifier: Apache-2.0
"""Run the GitGalaxy scanner (``galaxyscope``) once per snapshot."""
from __future__ import annotations

import os
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from .snapshots import Pick, _git, extract


def find_scanner() -> str:
    path = os.environ.get("GALAXYSCOPE_BIN") or shutil.which("galaxyscope")
    if not path:
        raise RuntimeError(
            "The GitGalaxy scanner 'galaxyscope' was not found. Install it with "
            "'pip install gitgalaxy' (or set GALAXYSCOPE_BIN=/path/to/galaxyscope)."
        )
    return path


def scanner_flags(scanner: str, vendor: bool = True) -> list[str]:
    """Extra options for this scanner version.

    By default the scanner leaves out folders that look like bundled third-party code, which includes folders named
    after a well-known library, even in that library's own repository (expat's ``expat/``). Newer scanners can be
    told to keep them; older ones reject the option, so it is only passed when ``--help`` lists it.
    """
    if not vendor:
        return []
    try:
        res = subprocess.run([scanner, "--help"], capture_output=True, text=True, errors="replace", timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return ["--include-vendor"] if "--include-vendor" in res.stdout else []


def scan_snapshot(repo: Path, pick: Pick, idx: int, work: Path, scanner: str, history: bool, flags=()) -> Path:
    """Extract one commit, scan it, return the path of its SQLite database."""
    name = f"snap_{idx:03d}"
    src = work / name
    db = work / f"{name}_galaxy_master.db"
    if db.exists():                      # resumable: a finished snapshot is kept
        return db
    if src.exists():
        shutil.rmtree(src)
    extract(repo, pick.commit, src)
    env = dict(os.environ)
    if not history:
        env["GITGALAXY_DISABLE_GIT_HISTORY"] = "1"   # structure only; far faster
    res = subprocess.run([scanner, str(src), "--db-only", *flags], cwd=work, env=env,
                         capture_output=True, text=True, errors="replace")
    shutil.rmtree(src, ignore_errors=True)
    if not db.exists():
        tail = (res.stdout + res.stderr)[-600:]
        raise RuntimeError(f"scan of {pick.commit[:10]} produced no database:\n{tail}")
    return db


def scan_all(repo: Path, picks: list[Pick], work: Path, jobs: int = 3, history: bool = False,
             progress=print, vendor: bool = True) -> tuple[list[Pick], list[Path]]:
    """Scan every snapshot; a snapshot that fails is skipped with a warning, not fatal.

    Returns the picks that were scanned and their databases, in order.
    """
    scanner = find_scanner()
    flags = scanner_flags(scanner, vendor)
    work.mkdir(parents=True, exist_ok=True)
    dbs: list[Path | None] = [None] * len(picks)

    def one(i: int) -> None:
        try:
            dbs[i] = scan_snapshot(repo, picks[i], i, work, scanner, history, flags)
            progress(f"  scanned {i + 1}/{len(picks)}  {picks[i].label}  {picks[i].commit[:10]}")
        except RuntimeError as e:
            progress(f"  skipped {i + 1}/{len(picks)}  {picks[i].label}  {picks[i].commit[:10]}: {str(e).splitlines()[0]}")

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        list(ex.map(one, range(len(picks))))
    ok = [(p, d) for p, d in zip(picks, dbs) if d is not None]
    if not ok:
        raise RuntimeError("no snapshot could be scanned")
    return [p for p, _ in ok], [d for _, d in ok]


_CODE = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cs", ".java", ".kt", ".scala", ".py", ".rb", ".php", ".pl", ".go",
         ".rs", ".zig", ".swift", ".js", ".jsx", ".ts", ".tsx", ".f", ".f90", ".jl", ".lua", ".scm", ".cbl", ".cob"}


def missing_source(repo: Path, snaps, sources: list[set]) -> list[str]:
    """Warning lines when the scanner read less than half of the source files in a snapshot (else empty).

    ``sources`` holds the paths the scanner read, per snapshot. Small trees (under 5 source files) are not judged.
    """
    bad, folders = [], Counter()
    for sn, read in zip(snaps, sources):
        names = _git(repo, "ls-tree", "-r", "--name-only", "-z", sn.commit).split("\0")
        code = [p for p in names if PurePosixPath(p).suffix.lower() in _CODE]
        lost = [p for p in code if p not in read]
        if len(code) >= 5 and 2 * len(lost) > len(code):
            bad.append((len(lost), len(code), sn.label))
            folders.update(p.split("/")[0] + "/" if "/" in p else "the top folder" for p in lost)
    if not bad:
        return []
    lost, total, label = max(bad, key=lambda b: b[0] / b[1])
    return [f"WARNING: the scanner left out most source files in {len(bad)} of {len(sources)} snapshots "
            f"(worst: {label}, {lost} of {total}; mostly in {folders.most_common(1)[0][0]}).",
            "  The picture will be missing that code. Folders that look like bundled third-party code are skipped by "
            "scanners without --include-vendor (and by --no-vendor); a newer gitgalaxy may fix this."]
