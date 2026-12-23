# Copyright 2026 Joe Esquibel
# SPDX-License-Identifier: Apache-2.0
"""Follow functions through renames and moves between two consecutive snapshots.

Path-and-name identity records a renamed or moved function as a death plus a birth. This module links the two.
It is adapted from the function ledger of structural-fingerprint-scanner by the same author, who licenses this
version under Apache-2.0. It uses only git and function text: the original's structural model is not included.

Stages, applied to the functions that (path, name) left over, strongest evidence first:

1. ``file``: same name, in the file git says the old file became.
2. ``name``: a name carried by exactly one dead and one new function, verified by text.
3. ``text``: mutual best match on body text; candidates in the same (git-mapped) file are preferred. Ties are skipped.

"Verified by text" means the bodies overlap (Jaccard of 4-token shingles, own name masked, comments stripped) or the
docstrings do. Without a git repository there is no body text, and only docstrings can verify a link.
Splits and merges are not linked.
"""
from __future__ import annotations

import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

MIN_BODY = 0.5
MIN_DOC = 0.5
MIN_TOKENS = 8               # shorter bodies are no evidence
MIN_TOKENS_RENAME = 16       # a changed name needs more text: one-line getters all look alike
COMMON = 40                  # a shingle shared by more new functions than this proposes nothing
_TOKEN = re.compile(r"[A-Za-z_]\w*|\d+|[^\s\w]")
_WORD = re.compile(r"[A-Za-z]{3,}")
_HASH_COMMENT = (".py", ".rb", ".sh", ".pl", ".r", ".jl", ".ex", ".exs", ".yml", ".yaml")


@dataclass(frozen=True)
class Func:
    """One function in one snapshot."""

    path: str
    name: str
    start: int = 0
    loc: int = 0
    doc: str = ""


class GitText:
    """Reads files and file renames from the object database; never checks anything out."""

    def __init__(self, repo: Path):
        self.repo = str(repo)
        self._proc = None
        self._files: dict = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self._proc:
            self._proc.stdin.close()
            self._proc.stdout.close()
            self._proc.wait()
            self._proc = None

    def lines(self, commit: str, path: str) -> list[str] | None:
        key = (commit, path)
        if key not in self._files:
            self._files[key] = self._read(f"{commit}:{path}")
        return self._files[key]

    def _read(self, spec: str) -> list[str] | None:
        if "\n" in spec:
            return None
        if self._proc is None:
            self._proc = subprocess.Popen(["git", "-C", self.repo, "cat-file", "--batch"], stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._proc.stdin.write(spec.encode("utf-8", "surrogateescape") + b"\n")
        self._proc.stdin.flush()
        head = self._proc.stdout.readline().rstrip(b"\n")
        m = re.search(rb"^[0-9a-f]{40,64} (\w+) (\d+)$", head)
        if not m:                                            # "<spec> missing"
            return None
        data = self._proc.stdout.read(int(m.group(2)) + 1)[:-1]
        return data.decode("utf-8", "replace").splitlines() if m.group(1) == b"blob" else None

    def renames(self, old: str, new: str) -> dict[str, str]:
        """old path -> new path for files git sees as renamed (at least 50% similar)."""
        res = subprocess.run(["git", "-C", self.repo, "diff", "-M50%", "--diff-filter=R", "--name-status", "-z", old, new],
                             capture_output=True, text=True, errors="surrogateescape")
        parts = res.stdout.split("\0") if res.returncode == 0 else []
        return {parts[i + 1]: parts[i + 2] for i in range(0, len(parts) - 2, 3)}

    def forget(self, commit: str) -> None:
        self._files = {k: v for k, v in self._files.items() if k[0] != commit}


def body_tokens(lines, f: Func) -> list[str]:
    """Tokens of one function's text: comments stripped, its own name masked as ``@``."""
    if not lines or f.start < 1:
        return []
    txt = "\n".join(lines[f.start - 1:f.start - 1 + max(f.loc, 1)])
    if f.path.lower().endswith(_HASH_COMMENT):
        txt = re.sub(r"#.*", "", txt)
    else:
        txt = re.sub(r"//.*", "", re.sub(r"/\*.*?\*/", "", txt, flags=re.DOTALL))
    return ["@" if t == f.name else t for t in _TOKEN.findall(txt)]


def _jaccard(a, b) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


class _Side:
    """Leftover functions of one snapshot, with their text prepared on demand."""

    def __init__(self, funcs: dict, commit: str, git: GitText | None):
        self.funcs, self.commit, self.git = funcs, commit, git
        self._body: dict = {}

    def body(self, i):
        """(token count, shingles)"""
        if i not in self._body:
            f = self.funcs[i]
            t = body_tokens(self.git.lines(self.commit, f.path), f) if self.git else []
            sh = frozenset(tuple(t[k:k + 4]) for k in range(len(t) - 3)) if len(t) >= MIN_TOKENS else frozenset()
            self._body[i] = (len(t), sh)
        return self._body[i]

    def words(self, i):
        f = self.funcs[i]
        w = {x.lower() for x in _WORD.findall(f.doc)} - {f.name.lower()}
        return w if len(w) >= 4 else set()


def match(dead: dict, born: dict, old_commit: str = "", new_commit: str = "", git: GitText | None = None) -> dict:
    """Link functions that disappeared to functions that appeared. Both map an id to a :class:`Func`.

    Returns dead id -> (born id, stage)."""
    if not dead or not born:
        return {}
    a, b = _Side(dead, old_commit, git), _Side(born, new_commit, git)
    files = git.renames(old_commit, new_commit) if git else {}
    link: dict = {}
    used: set = set()

    def take(x, y, stage):
        link[x] = (y, stage)
        used.add(y)

    # 1. same name in the file git says the old one became
    old, new = defaultdict(list), defaultdict(list)
    for x, f in dead.items():
        if f.path in files:
            old[(files[f.path], f.name)].append(x)
    for y, f in born.items():
        new[(f.path, f.name)].append(y)
    for key, xs in old.items():
        if len(xs) == len(new.get(key, ())):
            for x, y in zip(xs, new[key]):
                take(x, y, "file")

    # 2. a name that exactly one dead and one new function carry, verified by text
    left = [x for x in dead if x not in link]
    fresh = [y for y in born if y not in used]
    dn, bn = Counter(dead[x].name for x in left), Counter(born[y].name for y in fresh)
    by_name = {born[y].name: y for y in fresh}
    for x in left:
        name = dead[x].name
        if dn[name] == 1 and bn[name] == 1:
            y = by_name[name]
            if _jaccard(a.body(x)[1], b.body(y)[1]) >= MIN_BODY or _jaccard(a.words(x), b.words(y)) >= MIN_DOC:
                take(x, y, "name")

    # 3. mutual best body text among the rest
    left = [x for x in left if x not in link]
    fresh = [y for y in fresh if y not in used]
    index = defaultdict(list)
    for y in fresh:
        for sh in b.body(y)[1]:
            index[sh].append(y)
    best_x: dict = defaultdict(list)
    best_y: dict = defaultdict(list)
    for x in left:
        n, sx = a.body(x)
        cands = {y for sh in sx if len(index.get(sh, ())) <= COMMON for y in index.get(sh, ())}
        fx = dead[x]
        for y in cands:
            fy = born[y]
            m, sy = b.body(y)
            if fx.name != fy.name and min(n, m) < MIN_TOKENS_RENAME:
                continue
            score = _jaccard(sx, sy)
            if score < MIN_BODY:
                continue
            rank = (score + 0.2 * (files.get(fx.path, fx.path) == fy.path) + 0.2 * (fx.name == fy.name))
            best_x[x].append((rank, y))
            best_y[y].append((rank, x))

    def winner(cands):
        cands.sort(key=lambda c: -c[0])
        return None if len(cands) > 1 and cands[0][0] - cands[1][0] < 1e-9 else cands[0][1]

    win_y = {y: winner(c) for y, c in best_y.items()}
    for x, c in best_x.items():
        y = winner(c)
        if y is not None and win_y[y] == x:
            take(x, y, "text")
    return link
