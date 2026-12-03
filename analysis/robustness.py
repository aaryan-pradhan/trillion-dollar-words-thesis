"""Robustness checks on the QQQ trade, from analysis/out/qqq_trade.csv.

Run after recompute.py:  python3 analysis/robustness.py
Needs only the standard library. Prints:
  1. hit rates: how often each side, and buy and hold, had the right sign;
  2. per-period volatility and maximum drawdown of both value paths;
  3. a permutation test: keep the 16 shorts but place them on random
     periods, and count how often the result is at least the strategy's;
  4. trading costs: the position changes only a few times, so charge
     10 basis points per unit of value traded (in, each flip twice, out);
  5. writes out/equity_curve.csv, the two value paths by date, for the report.
"""
import csv
import random
from pathlib import Path

rows = list(csv.DictReader(open(Path(__file__).parent / "out" / "qqq_trade.csv")))
pos = [int(float(r["position"])) for r in rows]
ret = [float(r["r"]) for r in rows]


def grow(positions):
    v = 100.0
    path = []
    for p, r in zip(positions, ret):
        v *= 1 + p * r
        path.append(v)
    return path


def drawdown(path):
    peak, worst = 100.0, 0.0
    for v in path:
        peak = max(peak, v)
        worst = min(worst, v / peak - 1)
    return worst


def sd(xs):
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


strat, hold = grow(pos), grow([1] * len(ret))
n = len(ret)
longs = [r for p, r in zip(pos, ret) if p == 1]
shorts = [r for p, r in zip(pos, ret) if p == -1]
right = sum(p * r > 0 for p, r in zip(pos, ret))
up = sum(r > 0 for r in ret)

print(f"periods {n}: long {len(longs)} (QQQ up in {sum(r > 0 for r in longs)}), "
      f"short {len(shorts)} (QQQ down in {sum(r < 0 for r in shorts)})")
print(f"right sign: strategy {right}/{n}, buy and hold {up}/{n}")
print(f"final value: strategy {strat[-1]:.2f}, buy and hold {hold[-1]:.2f}")
print(f"sd of period returns: strategy {sd([p * r for p, r in zip(pos, ret)]):.4f}, "
      f"buy and hold {sd(ret):.4f}")
print(f"max drawdown: strategy {drawdown(strat):.4f}, buy and hold {drawdown(hold):.4f}")

random.seed(5768)
draws, k = 100_000, len(shorts)
beat = 0
for _ in range(draws):
    p = [1] * n
    for i in random.sample(range(n), k):
        p[i] = -1
    beat += grow(p)[-1] >= strat[-1]
print(f"permutation test, {k} shorts on random periods: "
      f"{beat}/{draws} = {beat / draws:.4f} end at or above {strat[-1]:.2f}")

flips = sum(a != b for a, b in zip(pos, pos[1:]))
units = 1 + 2 * flips + 1
cost = 0.999 ** units
print(f"position changes {flips}; at 10 bp per unit traded ({units} units): "
      f"strategy {strat[-1] * cost:.2f}, buy and hold {hold[-1] * 0.999 ** 2:.2f}")

assert abs(strat[-1] - 673.29) < 0.01 and abs(hold[-1] - 509.89) < 0.01

# Equity curve for the report's figure. Each value is dated at the end of its
# holding period, which is the next conference; the last ends on 21 Sep 2022.
dates = [r["EndDate"] for r in rows] + ["2022-09-21"]
with open(Path(__file__).parent / "out" / "equity_curve.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["date", "strategy", "buyhold"])
    w.writerow([dates[0], 100, 100])
    for d, r in zip(dates[1:], rows):
        w.writerow([d, f"{float(r['V_strategy']):.2f}", f"{float(r['V_buyhold']):.2f}"])
