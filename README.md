# historical-call-graph-gif

![curl's call network from 1999 to 2026, growing from 409 to 6,977 functions](https://raw.githubusercontent.com/squid-protocol/historical-call-graph-gif/master/docs/media/curl.gif)

*curl, 1999 to 2026: from 409 functions to 6,977. Watch late 2014, when the TLS code moves into `lib/vtls` (violet).*

Turn a git repository's history into a road map of its call network:

* an animated **GIF** and **MP4**, and
* a **self-hosted interactive page** (one HTML file, no network needed) you can pause, scrub, zoom and click.

Every file is a circle, every function a dot in it. Files that call each other sit near each other, and calls between
files are merged into **roads**: road width is how many calls it carries, road colour is its age (green when new,
blue when old). New functions flash green, removed ones flash amber, moved or renamed ones violet. Click any function to see what
[GitGalaxy](https://gitgalaxy.io) knows about it.

The layout is computed once for the whole history, so nothing moves between frames: you see the same city
being built, widened and rebuilt.

## Examples

| flask (Python), 2010 to 2026 | expat (C), 2001 to 2026 |
|---|---|
| ![flask's call network over time](https://raw.githubusercontent.com/squid-protocol/historical-call-graph-gif/master/docs/media/flask.gif) | ![expat's call network over time](https://raw.githubusercontent.com/squid-protocol/historical-call-graph-gif/master/docs/media/expat.gif) |
| Between early 2019 and mid 2020 the package moves from `flask/` to `src/flask/`: 322 functions move, 84 die. | Between 2022 and 2024 one big test file is split up: 466 functions move, 17 die. |

Made from full clones of each repository with:

```bash
historical-call-graph-gif make curl  -n 24 --preset square --gif-width 800
historical-call-graph-gif make flask -n 14 --preset square --gif-width 640
historical-call-graph-gif make expat -n 14 --preset square --gif-width 640     # needs a scanner with --include-vendor
```

## Install

```bash
pip install historical-call-graph-gif gitgalaxy      # gitgalaxy provides the scanner, 'galaxyscope'
```

The short command `hcg-gif` is an alias for `historical-call-graph-gif`. `ffmpeg` is optional (needed for MP4 and for the best-quality GIF; without it you still get a GIF and the HTML page).

## Use

```bash
historical-call-graph-gif make path/to/your/repo -o roads-out     # or a clone URL
historical-call-graph-gif serve roads-out                               # http://127.0.0.1:8765/
```

`make` chooses how many snapshots to take from the history itself (see below), extracts each with `git archive`
(your working tree, branches and index are never touched), scans each with GalaxyScope, and writes
`roads-out/<name>.gif`, `.mp4` and `.html`.

### Video, shape and size (YouTube Shorts, Reels, TikTok)

```bash
# a phone video: 1080x1920, 9:16, 45 seconds, H.264 MP4, titles kept clear of the app's own buttons
historical-call-graph-gif make repo --preset shorts --title "10 years of my repo"

historical-call-graph-gif make repo --preset landscape --quality high      # 1920x1080
historical-call-graph-gif make repo --size 1280x720 --formats gif          # any size you like
```

| `--preset` | size | default output | notes |
|---|---|---|---|
| `default` | 1000x1280 | gif, mp4, html | the original shape |
| `landscape` (`youtube`, `wide`) | 1920x1080 | gif, mp4, html | 16:9 |
| `square` | 1080x1080 | gif, mp4, html | |
| `portrait` (`instagram`) | 1080x1350 | gif, mp4, html | 4:5 |
| `shorts` (`phone`, `vertical`, `reels`, `tiktok`, `story`) | 1080x1920 | mp4 | 9:16, 45 s, 1.45x text, safe margins (170 / 420 px) |

Outputs get the preset as a suffix (`repo-shorts.mp4`), so one run directory can hold several shapes.
The `shorts` preset keeps the title below the top bar and the captions above the bottom fifth of the screen, where
YouTube, Instagram and TikTok draw their own buttons and description. Published safe-area figures disagree, so the
margins (170 px top, 420 px bottom) are a middle course: tune them with `--safe-top` and `--safe-bottom`. At the time
of writing YouTube accepts vertical 9:16 videos of up to 3 minutes as Shorts (check YouTube's current rules). Upload the
MP4 as is.

**Titles and text:** `--title`, `--subtitle` (replaces the one-line explanation), `--credit "@handle"` (bottom
right), `--no-captions`, `--no-legend`, `--text-scale 1.2`.

**Framing:** `--fit contain|fill` (whole map, or crop to fill the frame), `--zoom 1.5`, and
`--focus lib/` to frame one folder or file prefix, which is a good way to make a second video about one subsystem.

**Timing:** `--duration 30` (seconds of animation), `--hold 3` (seconds on the final frame),
`--frames-per-snapshot 8` (smoother and slower to render). MP4s dissolve between the rendered frames up to 30 fps;
`--no-smooth` keeps them as hard steps.

**Quality:** `--quality draft|standard|high|max` sets the H.264 quality and GIF palette and width; `--gif-width 600`
overrides the GIF width. `--formats` also accepts `png` (a still of the final state, handy as a thumbnail) and
`frames` (every frame as a PNG).

### How many snapshots, and when

By default the count is **automatic**: about one snapshot per quarter for the first six years of history and
roughly one per 2.5 quarters after that (a 3-year repo gets 12, a 26-year one up to 56), never more than the number
of quarters that actually had commits, and capped by repository size because every snapshot is a full scan (48 for
small repositories, 32 for mid-sized, 20 for big). The choice is printed so you can see why.

```bash
historical-call-graph-gif make repo -n 40            # a fixed number
historical-call-graph-gif make repo --every 6m       # one per interval: 90d, 2w, 3m, 1y
historical-call-graph-gif make repo --spacing activity   # evenly in commit count: busy periods get more frames
historical-call-graph-gif make repo --since 2022-01-01   # only part of the history
```

Snapshots are spaced evenly in time by default, so a quiet year and a busy year get the same room. Labels
follow the spacing (quarters, months or dates).

Other options: `--ref main`, `--until`, `--formats html` (skip the GIF), `--jobs 4`, `--history`
(let GitGalaxy read git history too; slower, adds churn and stability to the file risk scores),
`--no-vendor` (leave out bundled third-party code), `--keep-scans` (keep the per-snapshot databases), `--max-files 4000`.

Already have a multi-commit GitGalaxy database (one `repo_data` row per commit)?

```bash
historical-call-graph-gif from-db path/to/master.db --repo curl --git path/to/curl
```

`--git` is optional; without it, renames and moves can only be confirmed by docstrings.

## The interactive page

* **Play / pause** (space), step with the arrow keys, drag the slider, change speed.
* **Click a function**: name, file, archetype, lines, complexity, arguments, z-score, public/documented, who calls
  it and what it calls (click to jump), callers over time, its keyword signals, and its file's GitGalaxy risk
  scores. Its callers are drawn in white and its callees in blue.
* **Click a file** for its largest functions and risk scores. **Search** a function by name (Enter).
* Wheel to zoom, drag to pan, double-click to reset. Link straight to a view with `page.html#t=12&f=345`.
* Self-hosting: `historical-call-graph-gif serve` is a plain static server (`--host 0.0.0.0` to share on your network). The HTML
  file also works opened directly from disk or dropped on any static host.

Metrics in the panel are from the last snapshot the function appeared in.

## How to read it

* **Renames and moves are followed.** A function renamed inside its file keeps its dot. One that moves to another
  file gets a new dot there, and the two are linked in the page. Both flash violet and are counted apart from births
  and deaths. A link needs evidence: the same name in a file git reports as renamed, or matching body text or
  docstrings between the two snapshots. Functions that were renamed and heavily rewritten, split or merged, or too short
  to tell apart, still show as a death plus a birth. `--no-track` turns this off.
* A *road* is all calls between one pair of files, merged. Calls are matched by name (same file first, otherwise a
  name that is unique in the snapshot), so ambiguous names are skipped.
* Positions are a force-directed sketch: heavily connected files are pulled towards the centre, but distance is a
  hint, not a measurement.
* Roads follow a small street network (junctions between nearby files, express lines for the busiest pairs) so
  that neighbours get direct routes and only long trips share highways.

## Limits

Tested on C, C++, Java, Python, Go, Rust, Zig, TypeScript, Ruby, PHP, Perl, MATLAB, Fortran and Scheme
repositories, up to about 100,000 functions (OpenCV). Histories with more than `--max-files` files keep the files
with the most functions and say how many are not drawn. Scan time is GalaxyScope's, per snapshot.

The scanner skips folders that look like bundled third-party code, and older versions do so even when the folder is
the project's own (`expat/` in expat). The tool asks newer scanners to keep those folders, and warns when most of a
snapshot's source files were left out.

## Licence

This tool is licensed under the [Apache License 2.0](LICENSE).

It runs the GitGalaxy scanner (`galaxyscope`) as a separate program and does not include or link to any GitGalaxy
code. **The scanner is licensed separately** (PolyForm Noncommercial 1.0.0 for the community tier), and scanning
with it is subject to those terms: using this tool commercially means holding a commercial GitGalaxy licence key.
The optional `ffmpeg` is likewise a separate program under its own licence.
