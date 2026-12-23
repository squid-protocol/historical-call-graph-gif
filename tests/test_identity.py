# Copyright 2026 Joe Esquibel
# SPDX-License-Identifier: Apache-2.0
import os
import sqlite3
import subprocess

import pytest

from historical_call_graph_gif import collect, html, identity, layout, scan, scene, snapshots


def fn(name, k):
    """A function whose body is particular to ``k``."""
    return "\n".join([f"def {name}(arg_{k}):", f"    total_{k} = arg_{k} * {k}", f"    for step_{k} in range({k}):",
                      f"        total_{k} += step_{k} // {k + 1}", f"    return total_{k} - {k}", "", ""])


def fake_scan(repo, commit, db):
    """What the scanner would record, for Python files made of top-level functions."""
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE file_data (id INTEGER, file_path TEXT, language TEXT)")
    con.execute("CREATE TABLE function_data (id INTEGER, file_id INTEGER, func_name TEXT, complexity INTEGER, loc INTEGER,"
                " start_line INTEGER, args INTEGER, calls_out_to TEXT, docstring TEXT)")
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True).stdout
    k = 0
    for fid, path in enumerate(git("ls-tree", "-r", "--name-only", commit).split(), 1):
        con.execute("INSERT INTO file_data VALUES (?,?,'python')", (fid, path))
        lines = git("show", f"{commit}:{path}").splitlines()
        starts = [i for i, t in enumerate(lines) if t.startswith("def ")]
        for a, b in zip(starts, starts[1:] + [len(lines)]):
            k += 1
            name = lines[a][4:].split("(")[0]
            con.execute("INSERT INTO function_data VALUES (?,?,?,1,?,?,1,'[]','')", (k, fid, name, b - a, a + 1))
    con.commit()
    con.close()


def history(tmp_path, *trees):
    """A repository with one commit per tree ({path: text}); returns (repo, picks, dbs)."""
    repo = tmp_path / "r"
    repo.mkdir()
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "a@b.c", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "a@b.c"}
    run = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True, env=env).stdout
    run("init", "-q")
    picks, dbs = [], []
    for i, tree in enumerate(trees):
        for p in run("ls-files").split():
            (repo / p).unlink()
        for p, text in tree.items():
            (repo / p).parent.mkdir(parents=True, exist_ok=True)
            (repo / p).write_text(text)
        run("add", "-A")
        run("commit", "-q", "--allow-empty", "-m", str(i))
        sha = run("rev-parse", "HEAD").strip()
        picks.append(snapshots.Pick(sha, f"20{10 + i}-01-01", f"s{i}"))
        dbs.append(tmp_path / f"{i}.db")
        fake_scan(repo, sha, dbs[-1])
    return repo, picks, dbs


def dataset(tmp_path, *trees, **kw):
    repo, picks, dbs = history(tmp_path, *trees)
    return collect.from_snapshot_dbs("t", picks, dbs, repo=repo, **kw)


def moves(ds, s):
    return {(ds.funcs[x].path, ds.funcs[x].name, ds.funcs[y].path, ds.funcs[y].name) for y, x in ds.moved[s].items()}


def test_rename_keeps_one_record_with_its_history(tmp_path):
    ds = dataset(tmp_path, {"a.py": fn("old", 3) + fn("stay", 4)}, {"a.py": fn("new", 3) + fn("stay", 4)},
                 {"a.py": fn("newer", 3) + fn("stay", 4)})
    assert len(ds.funcs) == 2
    f = next(f for f in ds.funcs if f.name == "newer")
    assert f.names == [(0, "old"), (1, "new"), (2, "newer")] and (f.first, f.last) == (0, 2)
    assert all(len(a) == 2 for a in ds.alive) and [len(r) for r in ds.renamed] == [0, 1, 1]


def test_moves_are_linked_across_files(tmp_path):
    ds = dataset(tmp_path,
                 {"a.py": fn("one", 3) + fn("two", 4) + fn("three", 5), "whole.py": fn("w", 6) + fn("x", 7)},
                 {"a.py": fn("one", 3), "b.py": fn("two", 4) + fn("three_b", 5), "moved.py": fn("w", 6) + fn("x", 7)})
    assert moves(ds, 1) == {("a.py", "two", "b.py", "two"), ("a.py", "three", "b.py", "three_b"),
                            ("whole.py", "w", "moved.py", "w"), ("whole.py", "x", "moved.py", "x")}


def test_replacement_by_different_code_is_not_a_rename(tmp_path):
    ds = dataset(tmp_path, {"a.py": fn("old", 3) + fn("same", 8)},
                 {"a.py": fn("new", 9), "b.py": "def same(q):\n    while q.busy():\n        q.wait(1)\n    return q.close()\n"})
    assert not ds.moved[1] and not ds.renamed[1] and len(ds.funcs) == 4


def test_short_lookalikes_and_ties_are_not_linked(tmp_path):
    getter = "def {}(self):\n    return self.x\n"
    ds = dataset(tmp_path, {"a.py": getter.format("a") + fn("p", 3)}, {"a.py": getter.format("b") + fn("q", 3) + fn("r", 3)})
    assert not ds.moved[1] and not ds.renamed[1]


def test_a_reused_name_is_a_new_function(tmp_path):
    ds = dataset(tmp_path, {"a.py": fn("f", 3)}, {"a.py": fn("g", 3)}, {"a.py": fn("g", 3) + fn("f", 9)})
    assert sorted(f.name for f in ds.funcs) == ["f", "g"]
    assert next(f for f in ds.funcs if f.name == "f").first == 2 and [len(a) for a in ds.alive] == [1, 1, 2]


def test_no_track_shows_a_death_and_a_birth(tmp_path):
    ds = dataset(tmp_path, {"a.py": fn("old", 3)}, {"a.py": fn("new", 3)}, track=False)
    assert len(ds.funcs) == 2 and not ds.tracked and not ds.renamed[1]


def test_docstrings_verify_without_a_repository():
    doc = "Collapse repeated whitespace between printable words"
    old, other = identity.Func("a.py", "f", 1, 5, doc), identity.Func("b.py", "f", 1, 5, "Open the network socket and wait for data")
    assert identity.match({1: old}, {2: identity.Func("b.py", "f", 9, 5, doc)}) == {1: (2, "name")}
    assert identity.match({1: old}, {2: other}) == {}


def test_counts_captions_and_page_data(tmp_path):
    ds = dataset(tmp_path, {"a.py": fn("old", 3) + fn("mv", 4) + fn("gone", 5)},
                 {"a.py": fn("new", 3), "b.py": fn("mv", 4) + fn("fresh", 9)})
    sc = scene.build_scene(ds, layout.build(ds, iterations=20))
    st = sc.stats[1]
    assert (st["born"], st["died"], st["moved"], st["renamed"]) == (1, 1, 1, 1)
    assert "1 born, 1 died, 1 moved, 1 renamed." in sc.captions[1]
    fs = html.scene_to_dict(sc)["funcs"]
    extra = {(f[0], k) for f in fs for k in f[15]}
    assert extra == {("new", "names"), ("mv", "from"), ("mv", "to")}
    i = next(i for i, f in enumerate(fs) if "from" in f[15])
    assert fs[fs[i][15]["from"][0][1]][15]["to"] == [[1, i]]


def test_dropping_leading_snapshots_shifts_the_history(tmp_path):
    ds = dataset(tmp_path, {"README": "x"}, {"a.py": fn("old", 3)}, {"a.py": fn("new", 3)})
    collect.drop_leading_empty(ds)
    assert ds.funcs[0].names == [(0, "old"), (1, "new")] and [len(r) for r in ds.renamed] == [0, 1]


def test_warns_when_the_scanner_left_out_most_source(tmp_path):
    repo, picks, _ = history(tmp_path, {f"expat/f{i}.c": "x" for i in range(6)})
    lines = scan.missing_source(repo, picks, [{"expat/f0.c"}])
    assert "1 of 1 snapshots" in lines[0] and "5 of 6" in lines[0] and "expat/" in lines[0]
    assert scan.missing_source(repo, picks, [{f"expat/f{i}.c" for i in range(6)}]) == []


@pytest.mark.parametrize("text,expected", [("--db-only --include-vendor", ["--include-vendor"]), ("--db-only", [])])
def test_vendor_flag_only_when_the_scanner_has_it(tmp_path, text, expected):
    exe = tmp_path / "scanner"
    exe.write_text(f"#!/bin/sh\necho '{text}'\n")
    exe.chmod(0o755)
    assert scan.scanner_flags(str(exe)) == expected
    assert scan.scanner_flags(str(exe), vendor=False) == []
