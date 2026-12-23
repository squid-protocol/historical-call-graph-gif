# Copyright 2026 Joe Esquibel
# SPDX-License-Identifier: Apache-2.0
"""Read GitGalaxy scan databases into one history-wide ``Dataset``.

A function is identified across snapshots by (file path, name, nth same-name
function in that file). Functions that this leaves unmatched between two
snapshots go through :mod:`.identity`: one renamed inside its file keeps its
record, and one that moved to another file is a second record linked to the first
(a position belongs to one file, so a move cannot stay the same dot).
"""
from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from . import identity

# function_data columns that are metadata, not keyword/signal counters
_BASE = {
    "id", "file_id", "parent_class_id", "func_name", "complexity", "loc", "start_line", "args",
    "usage_status", "keyword_density", "func_archetype", "func_z_score", "docstring",
    "calls_out_to", "token_mass", "is_public", "is_documented",
}
_FILE_COLS = ["file_archetype", "language", "total_loc", "risk_cognitive_load", "risk_safety_score",
              "risk_tech_debt", "risk_verification", "risk_api_exposure", "risk_concurrency",
              "risk_state_flux", "risk_dead_code", "risk_spec_match", "risk_stability",
              "risk_churn", "risk_documentation", "risk_secrets_risk"]


@dataclass
class Snapshot:
    label: str
    date: str
    commit: str


@dataclass
class FuncRec:
    path: str
    name: str
    nth: int
    first: int
    last: int
    info: dict = field(default_factory=dict)      # metrics from the last snapshot it was seen in
    names: list = field(default_factory=list)     # [(snapshot, name)] when it was renamed; the first entry is its original name


@dataclass
class Dataset:
    title: str
    snaps: list[Snapshot]
    funcs: list[FuncRec] = field(default_factory=list)
    alive: list[set] = field(default_factory=list)            # per snapshot: set of func idx
    calls: list[set] = field(default_factory=list)            # per snapshot: set of (src, dst)
    files: dict = field(default_factory=dict)                 # path -> info dict (latest)
    renamed: list[set] = field(default_factory=list)          # per snapshot: funcs that arrived under a new name
    moved: list[dict] = field(default_factory=list)           # per snapshot: new func idx -> old func idx, other file
    sources: list[set] = field(default_factory=list)          # per snapshot: paths of the files the scanner read
    tracked: bool = False                                     # were renames and moves looked for?
    _index: dict = field(default_factory=dict)
    _where: dict = field(default_factory=dict)                # func idx -> (start line, loc, docstring), latest snapshot

    def __post_init__(self):
        n = len(self.snaps)
        if not self.alive:
            self.alive = [set() for _ in range(n)]
            self.calls = [set() for _ in range(n)]
        self.renamed = self.renamed or [set() for _ in range(n)]
        self.moved = self.moved or [{} for _ in range(n)]
        self.sources = self.sources or [set() for _ in range(n)]


def drop_leading_empty(ds: Dataset) -> Dataset:
    """Remove leading snapshots that contain no functions yet (e.g. a repo that began as docs only)."""
    k = 0
    while k < len(ds.snaps) - 1 and not ds.alive[k]:
        k += 1
    if k:
        ds.snaps, ds.alive, ds.calls = ds.snaps[k:], ds.alive[k:], ds.calls[k:]
        ds.renamed, ds.moved, ds.sources = ds.renamed[k:], ds.moved[k:], ds.sources[k:]
        for f in ds.funcs:
            f.first, f.last = max(0, f.first - k), max(0, f.last - k)
            f.names = [(max(0, s - k), name) for s, name in f.names]
    return ds


def _cols(con: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in con.execute(f"PRAGMA table_info({table})")]


def _parse_calls(v) -> list:
    if not v:
        return []
    try:
        out = json.loads(v)
        return out if isinstance(out, list) else []
    except (ValueError, TypeError):
        return []


def _ingest(ds: Dataset, s: int, file_map: dict, rows, cols: list[str]) -> None:
    """Add one snapshot's functions. ``rows`` are function_data rows in ``cols`` order."""
    c = {name: i for i, name in enumerate(cols)}
    sig_cols = [n for n in cols if n not in _BASE]
    per_file = defaultdict(list)
    for r in rows:
        fm = file_map.get(r[c["file_id"]])
        if fm is None:
            continue
        per_file[fm[0]].append(r)
    by_name_global = defaultdict(list)
    pending_calls = []
    names_in_file = defaultdict(dict)
    ds._where = {}
    ds.sources[s] = {fm[0] for fm in file_map.values()}
    for path, frows in per_file.items():
        frows.sort(key=lambda r: (r[c["start_line"]] or 0) if "start_line" in c else 0)
        seen = defaultdict(int)
        for r in frows:
            name = r[c["func_name"]]
            nth = seen[name]
            seen[name] += 1
            key = (path, name, nth)
            idx = ds._index.get(key)
            if idx is None:
                idx = len(ds.funcs)
                ds._index[key] = idx
                ds.funcs.append(FuncRec(path, name, nth, s, s))
            rec = ds.funcs[idx]
            rec.last = s
            sig = {n: int(r[c[n]]) for n in sig_cols if isinstance(r[c[n]], (int, float)) and r[c[n]]}
            rec.info = {
                "loc": r[c["loc"]] or 0,
                "cx": r[c["complexity"]] or 0,
                "args": r[c["args"]] or 0,
                "arch": (r[c["func_archetype"]] if "func_archetype" in c else "") or "",
                "z": round(float(r[c["func_z_score"]] or 0.0), 2) if "func_z_score" in c else 0.0,
                "pub": int(r[c["is_public"]] or 0) if "is_public" in c else 0,
                "doc": int(r[c["is_documented"]] or 0) if "is_documented" in c else 0,
                "tok": r[c["token_mass"]] or 0 if "token_mass" in c else 0,
                "sig": sig,
            }
            ds._where[idx] = (int((r[c["start_line"]] if "start_line" in c else 0) or 0), int(r[c["loc"]] or 0),
                              str((r[c["docstring"]] if "docstring" in c else "") or ""))
            ds.alive[s].add(idx)
            names_in_file[path].setdefault(name, idx)
            by_name_global[name].append(idx)
            pending_calls.append((idx, path, _parse_calls(r[c["calls_out_to"]]) if "calls_out_to" in c else []))
    edges = ds.calls[s]
    for idx, path, callees in pending_calls:
        own = ds.funcs[idx].name
        for cn in set(callees):
            if cn == own:
                continue
            tgt = names_in_file[path].get(cn)
            if tgt is None:
                cands = by_name_global.get(cn)
                if cands and len(cands) == 1:
                    tgt = cands[0]
            if tgt is not None and tgt != idx:
                edges.add((idx, tgt))


def _track(ds: Dataset, s: int, before: dict, git: identity.GitText | None) -> None:
    """Link the functions that vanished before snapshot ``s`` to the ones that appeared in it."""
    def funcs(ids, where):
        return {i: identity.Func(ds.funcs[i].path, ds.funcs[i].name, *where[i]) for i in sorted(ids)}

    dead, born = ds.alive[s - 1] - ds.alive[s], ds.alive[s] - ds.alive[s - 1]
    links = identity.match(funcs(dead, before), funcs(born, ds._where), ds.snaps[s - 1].commit, ds.snaps[s].commit, git)
    same = {}                                  # new record -> the older record it continues
    for x, (y, _stage) in links.items():
        old, new = ds.funcs[x], ds.funcs[y]
        if old.path != new.path or new.first != s:
            ds.moved[s][y] = x
            continue
        same[y] = x
        ds.renamed[s].add(x)
        old.names = (old.names or [(old.first, old.name)]) + [(s, new.name)]
        # the old name is free again: a later function that takes it is another function
        ds._index.pop((old.path, old.name, old.nth), None)
        ds._index[(new.path, new.name, new.nth)] = x
        old.name, old.nth, old.last, old.info = new.name, new.nth, s, new.info
        ds._where[x] = ds._where.pop(y)
    if same:
        ds.alive[s] = {same.get(i, i) for i in ds.alive[s]}
        ds.calls[s] = {(same.get(a, a), same.get(b, b)) for a, b in ds.calls[s]}


def _compact(ds: Dataset) -> None:
    """Drop the records that were folded into an older one and renumber the rest."""
    live = set().union(*ds.alive) if ds.alive else set()
    new = {old: k for k, old in enumerate(sorted(live))}
    ds.funcs = [ds.funcs[i] for i in sorted(live)]
    ds.alive = [{new[i] for i in a} for a in ds.alive]
    ds.calls = [{(new[a], new[b]) for a, b in c} for c in ds.calls]
    ds.renamed = [{new[i] for i in r} for r in ds.renamed]
    ds.moved = [{new[y]: new[x] for y, x in m.items()} for m in ds.moved]
    ds._index = {k: new[i] for k, i in ds._index.items() if i in new}
    ds._where = {}


def _build(ds: Dataset, load, repo: Path | None, track: bool) -> Dataset:
    """Ingest every snapshot in order; ``load(s)`` returns (file map, function rows, columns)."""
    ds.tracked = track

    def run(git):
        before: dict = {}
        for s in range(len(ds.snaps)):
            _ingest(ds, s, *load(s))
            if track and s:
                _track(ds, s, before, git)
                if git:
                    git.forget(ds.snaps[s - 1].commit)
            before = ds._where

    if track and repo:
        with identity.GitText(repo) as git:
            run(git)
    else:
        run(None)
    _compact(ds)
    return ds


def _file_info(con: sqlite3.Connection) -> dict:
    have = _cols(con, "file_data")
    sel = [x for x in _FILE_COLS if x in have]
    out = {}
    for row in con.execute(f"SELECT file_path, {', '.join(sel)} FROM file_data"):
        out[row[0]] = dict(zip(sel, row[1:]))
    return out


def _fold_files(ds: Dataset, info: dict) -> None:
    for p, d in info.items():
        ds.files[p] = d


def from_snapshot_dbs(title: str, picks, dbs: list[Path], repo: Path | None = None, track: bool = True) -> Dataset:
    """Per-snapshot databases (what ``historical-call-graph-gif make`` produces).

    ``repo`` is the git repository the snapshots came from; with it, renames and moves are followed by text.
    """
    ds = Dataset(title, [Snapshot(p.label, p.date, p.commit) for p in picks])

    def load(s):
        con = sqlite3.connect(f"file:{dbs[s]}?mode=ro", uri=True)
        try:
            file_map = {i: (p, l) for i, p, l in con.execute("SELECT id, file_path, language FROM file_data")}
            cols = _cols(con, "function_data")
            rows = con.execute(f"SELECT {', '.join(cols)} FROM function_data").fetchall()
            _fold_files(ds, _file_info(con))
            return file_map, rows, cols
        finally:
            con.close()

    return _build(ds, load, repo, track)


def from_master_db(title: str, db: Path, commits: list[tuple[str, str, str]], repo: Path | None = None,
                   track: bool = True) -> Dataset:
    """A multi-commit database (one ``repo_data`` row per commit, e.g. a temporal-crucible DB).

    ``commits``: (label, date, commit_hash) per snapshot, oldest first.
    """
    ds = Dataset(title, [Snapshot(*c) for c in commits])
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    want = {h: i for i, (_, _, h) in enumerate(commits)}
    fmaps = defaultdict(dict)
    for fid, h, p, lang in con.execute("SELECT id, commit_hash, file_path, language FROM file_data"):
        if h in want:
            fmaps[want[h]][fid] = (p, lang)
    cols = _cols(con, "function_data")

    def load(s):
        ids = list(fmaps[s])
        rows = []
        for k in range(0, len(ids), 400):
            chunk = ids[k:k + 400]
            rows += con.execute(
                f"SELECT {', '.join(cols)} FROM function_data WHERE file_id IN ({','.join('?' * len(chunk))})", chunk
            ).fetchall()
        return fmaps[s], rows, cols

    try:
        return _build(ds, load, repo, track)
    finally:
        con.close()


def master_db_commits(db: Path, n="auto", repo_name: str | None = None) -> list[tuple[str, str, str]]:
    """Snapshot commits chosen from a multi-commit database, oldest first: (label, date, commit_hash)."""
    import datetime as dt
    from .plan import choose_indices, make_labels
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    cols = _cols(con, "repo_data")
    q = "SELECT commit_date, commit_hash" + (", total_files" if "total_files" in cols else ", 0") + " FROM repo_data"
    args: tuple = ()
    if repo_name:
        q += " WHERE repo_name = ?"
        args = (repo_name,)
    rows = sorted(con.execute(q + " ORDER BY commit_date", args).fetchall())
    con.close()
    if not rows:
        raise RuntimeError("no commits in database")
    times = [dt.datetime.fromisoformat(r[0][:10]).replace(tzinfo=dt.timezone.utc).timestamp() for r in rows]
    idx, _note = choose_indices(times, n, None, "time", int(rows[-1][2] or 0))
    labels = make_labels([times[i] for i in idx])
    return [(lab, rows[i][0][:10], rows[i][1]) for i, lab in zip(idx, labels)]
