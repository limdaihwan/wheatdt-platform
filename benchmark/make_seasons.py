"""Generate the fault-free seasons used by the benchmark (tuning seeds 1-5, test seeds 101-120).

    python benchmark/make_seasons.py            # writes to $WHEATDT_BENCH (default /home/claude/bench)
    python benchmark/make_seasons.py 101 102    # selected seeds only
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from wheatdt.synthetic import generate

BENCH = os.environ.get("WHEATDT_BENCH", "/home/claude/bench")
seeds = [int(x) for x in sys.argv[1:]] or [1, 2, 3, 4, 5] + list(range(101, 121))
for s in seeds:
    out = os.path.join(BENCH, f"s{s}")
    if os.path.exists(os.path.join(out, "soil_sensor.csv")):
        continue
    generate(out, seed=s, faults=False)
    print("season", s, "->", out, flush=True)
