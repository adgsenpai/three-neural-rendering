#!/usr/bin/env python3
"""Recompute every measured number in the paper from ../results/*.json.

Writes generated/numbers.tex (macros), generated/*.tex (table bodies) and
generated/trace.dat (plot data). Standard library only. Run from the repository root: python3 paper/numbers.py
(this file shares its name with a standard module, so do not run other Python
scripts from inside paper/).
Medians average the two central values. Other quantiles interpolate linearly.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT = HERE / "generated"
OUT.mkdir(exist_ok=True)
SCENES = ["Brass knot", "Ceramics", "Relief", "Radial fins"]
BUDGET = 20
macros = {}


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def quantile(values, p):
    v = sorted(values)
    assert v and all(math.isfinite(x) for x in v)
    k = (len(v) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def median(values):
    return quantile(values, 0.5)


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def put(name, value, digits=None):
    assert name.isalpha() and name not in macros, name
    macros[name] = f"{value:.{digits}f}" if digits is not None else f"{value:,}".replace(",", "{,}")


def table(name, rows):
    (OUT / f"{name}.tex").write_text("".join(" & ".join(map(str, r)) + r" \\" + "\n" for r in rows))


def data(name, header, rows):
    (OUT / f"{name}.dat").write_text("\n".join(" ".join(map(str, r)) for r in [header, *rows]) + "\n")


def series(frames, key, mask=None):
    return [f[key] for f in frames if mask is None or f["mask"] == mask]


put("BUDGET", BUDGET)

# 1. Reference network, 512 x 320
teacher, comparison = load("teacher"), load("comparison")
rows = []
for r, c in zip(teacher["results"], comparison):
    assert r["id"] == c["id"]
    w, g = series(r["frames"], "wall"), series(r["frames"], "gpu")
    rows.append([SCENES[r["id"]], *(f"{x:.1f}" for x in (median(g), median(w), quantile(w, .95), max(w))),
                 *(f"{x:.2f}" for x in c["mae"])])
table("full", rows)
wall = [f["wall"] for r in teacher["results"] for f in r["frames"]]
gpu = [f["gpu"] for r in teacher["results"] for f in r["frames"]]
put("FullFrames", len(wall))
assert all(x >= BUDGET for x in wall)  # the text says no frame met the budget
put("FullMin", min(wall), 1)
put("FullBestMedian", min(median(series(r["frames"], "wall")) for r in teacher["results"]), 1)
put("FullWorstMedian", max(median(series(r["frames"], "wall")) for r in teacher["results"]), 1)
put("SetupSeconds", teacher["setupMs"] / 1000, 1)
data("trace", ["n", "gpu"], [[i, round(x, 2)] for i, x in enumerate(gpu)])
knot = series(teacher["results"][0]["frames"], "gpu")
put("KnotEarly", median(knot[:4]), 1)
put("KnotLate", median(knot[-20:]), 1)
put("KnotRatio", median(knot[-20:]) / median(knot[:4]), 2)
mae = [c["mae"] for c in comparison]
put("FitMinRatio", min(a / b for a, b in mae), 1)
put("FitMaxRatio", max(a / b for a, b in mae), 1)

# 2. Compact shader
compact = load("compact")
rows = []
for width, height in [(512, 320), (1280, 720), (1920, 1080)]:
    s = [x for r in compact if r["width"] == width for x in r["samples"]]
    rows.append([rf"${width}\times{height}$", len(s),
                 *(f"{x:.1f}" for x in (median(s), quantile(s, .95), max(s))), sum(x >= BUDGET for x in s)])
table("compact", rows)
every = [x for r in compact for x in r["samples"]]
put("CompactFrames", len(every))
put("CompactMax", max(every), 1)
assert max(every) < BUDGET

# 3. Full-graph kernels, 512 x 320
hot = load("hotbench")
names = {0: "Reference", 1: "FP8 matrix kernels", 2: "Window attention", 3: "Both", 7: "Both and FP16 projections"}
frames = [f for r in hot["results"] for f in r["frames"]]
base = median(series(frames, "wall", 0))
rows, bars = [], []
for m, name in names.items():
    w, g = series(frames, "wall", m), series(frames, "gpu", m)
    rows.append([m, name, len(w), *(f"{x:.2f}" for x in (median(g), median(w), quantile(w, .95))),
                 rf"{base / median(w):.2f}$\times$"])
    bars.append((round(median(w), 2), name))
table("hot", rows)
macros["BarCoords"] = " ".join(f"({w},{n})" for w, n in bars)
fast = median(series(frames, "wall", 7))
put("HotBase", base, 2)
put("HotFast", fast, 2)
put("HotSpeed", base / fast, 2)
put("HotGap", fast / BUDGET, 2)
# First block of scene 0 ran before the slowdown visible in the trace
first = {f["mask"]: f["gpu"] for f in hot["results"][0]["frames"][:4]}
later = [f for r in hot["results"][1:] for f in r["frames"]]
put("BoostBase", first[0], 1)
put("BoostBoth", first[3], 1)
put("BoostRatio", first[0] / first[3], 2)
put("LateRatio", median(series(later, "gpu", 0)) / median(series(later, "gpu", 3)), 2)
put("FPCalls", hot["counts"][0])
put("AttnCalls", hot["counts"][1])


def prof(mask, name):
    return mean(next(t for t in p["times"] if t["name"] == name)["milliseconds"]
                for p in hot["profiles"] if p["mask"] == mask)


rows = []
for name, label, calls in [("gemm_fp8", "FP8 matrix multiplication", hot["counts"][0]),
                           ("window_attend", "Shifted-window attention", hot["counts"][1])]:
    a, b = prof(0, name), prof(7, name)
    rows.append([label, calls, f"{a:.2f}", f"{b:.2f}", rf"{a / b:.2f}$\times$"])
table("profile", rows)
total = mean(sum(t["milliseconds"] for t in p["times"]) for p in hot["profiles"] if p["mask"] == 0)
put("TwoShare", 100 * (prof(0, "gemm_fp8") + prof(0, "window_attend")) / total, 1)
rows = []
for r in hot["results"]:
    d = next(c for c in r["checks"] if c["mask"] == 7)["diff"]["image"]
    z = next(c for c in r["checks"] if c["mask"] == 0)["diff"]["image"]
    assert z["different"] == 0
    rows.append([SCENES[r["id"]], f"{d['mae']:.3f}", d["max"], f"{100 * d['different'] / d['count']:.1f}"])
table("pixels", rows)

# 4. FP16 projections
proj, temporal = load("projections"), load("temporal")
rows = []
for k in proj["kernels"]:
    a, b = median([s["base"] for s in k["samples"]]), median([s["fast"] for s in k["samples"]])
    rows.append([k["name"].capitalize(), f"{a:.3f}", f"{b:.3f}", rf"{a / b:.2f}$\times$"])
for key, label in (("gpu", "Network GPU time"), ("wall", "Frame")):
    f = [x for r in proj["results"] for x in r["frames"]]
    a, b = median(series(f, key, 0)), median(series(f, key, 3))
    rows.append([label, f"{a:.2f}", f"{b:.2f}", rf"{a / b:.2f}$\times$"])
table("projections", rows)
f = [x for r in temporal["results"] for x in r["frames"]]
put("TemporalBase", median(series(f, "wall", 0)), 1)
put("TemporalFast", median(series(f, "wall", 3)), 1)
put("EightDifferent", sum(r["frozen"][0]["e4"]["different"] for r in proj["results"]))
put("EightCount", sum(r["frozen"][0]["e4"]["count"] for r in proj["results"]))

# 5. Continuous motion, 320 x 320
motion = load("motion")
frames = [f for r in motion["results"] for f in r["frames"]]
rows = []
for m, name in ((0, "Reference"), (7, "Approximate")):
    w = series(frames, "wall", m)
    rows.append([name, len(w), *(f"{x:.1f}" for x in (median(w), quantile(w, .95), max(w))), sum(x < BUDGET for x in w)])
table("motion", rows)
a, b = median(series(frames, "wall", 0)), median(series(frames, "wall", 7))
put("MotionBase", a, 1)
put("MotionFast", b, 1)
put("MotionSpeed", a / b, 2)
checks = [c for r in motion["results"] for c in r["checks"]]
put("MotionChecks", len(checks))
put("MotionMaeMin", min(c["mae"] for c in checks), 2)
put("MotionMaeMax", max(c["mae"] for c in checks), 2)
put("MotionPeak", max(c["max"] for c in checks))

# 6. Static trace
tiles = load("tile-count")
table("tiles", [[rf"${t['width']}\times{t['height']}$", f"{t['before'] / 1e9:.2f}", f"{t['after'] / 1e9:.2f}",
                 rf"{100 * (1 - t['after'] / t['before']):.1f}\%", f"{t['removedBarriers']:,}".replace(",", "{,}")] for t in tiles])
assert len({t["selected"] for t in tiles}) == 1
put("TileSelected", tiles[0]["selected"])

# 7. Accumulator retention, 320 x 320, paired with the previous approximate kernels
retain, replay = load("retain-motion"), load("retain-sequence")
frames = [f for r in retain["results"] for f in r["frames"]]
rows = []
for m, name in ((7, "Approximate"), (15, "With retained sums")):
    w, g = series(frames, "wall", m), series(frames, "gpu", m)
    rows.append([name, len(w), *(f"{x:.2f}" for x in (median(g), median(w), quantile(w, .95))), sum(x < BUDGET for x in w)])
table("retain", rows)
a, b = median(series(frames, "wall", 7)), median(series(frames, "wall", 15))
put("RetainBase", a, 2)
put("RetainFast", b, 2)
put("RetainSaving", 100 * (1 - b / a), 1)
assert all(median(series(r["frames"], "wall", 15)) < median(series(r["frames"], "wall", 7)) for r in retain["results"])
checks = [c for r in replay["results"] for c in r["checks"]]
assert all(c["changed"] == 0 and c["max"] == 0 for c in checks)
put("RetainImages", len(checks))

(OUT / "numbers.tex").write_text("% Generated by numbers.py. Do not edit.\n" + "".join(
    rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in macros.items()))
for k, v in macros.items():
    print(k, v)
for p in sorted(OUT.glob("*.tex")):
    if p.name != "numbers.tex":
        print("\n" + p.name + "\n" + p.read_text(), end="")
