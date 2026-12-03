# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "openpyxl", "scipy", "yfinance"]
# ///
"""Recompute Aaryan's finance results from the paper's released scores.

No model is trained here. The paper's authors ran RoBERTa-large over every
filtered sentence and released one hawkishness score per document. We take
those scores and rebuild two results ourselves:

  1. Table 6: correlation of the meeting-minutes score with the next CPI and
     PPI reading, for the full sample and for each Fed chair.
  2. Figure 2: the QQQ long/short strategy on the press-conference score.

Run:  uv run analysis/recompute.py
Writes analysis/out/*.csv and prints every number next to the paper's value.
"""
import io
import urllib.request
from pathlib import Path

import pandas as pd
import yfinance as yf
from scipy import stats

PAPER = "https://raw.githubusercontent.com/gtfintechlab/fomc-hawkish-dovish/main/data/market_analysis_data/"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
OUT = Path(__file__).parent / "out"


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return io.BytesIO(r.read())


def yoy(series_id, csv=None):
    """Monthly index -> % change from the same month a year earlier."""
    df = pd.read_csv(csv or fetch(FRED + series_id))
    df.columns = ["DATE", "level"]
    df["DATE"] = pd.to_datetime(df["DATE"])
    df["yoy"] = df["level"].pct_change(12) * 100
    return df[(df.DATE >= "1996-01-01") & (df.DATE <= "2022-12-31")].reset_index(drop=True)


def next_reading(dates, infl):
    """For each date, the first monthly reading dated on or after it (the paper's pairing)."""
    out, j = [], 0
    for d in dates:
        while infl.DATE[j] < d:
            j += 1
        out.append(infl.yoy[j])
    return out


def correlations():
    mm = pd.read_excel(fetch(PAPER + "aggregate_measure_mm.xlsx"))
    mm["EndDate"] = pd.to_datetime(mm["EndDate"], format="%B/%d/%Y")
    mm["ReleaseDate"] = pd.to_datetime(mm["ReleaseDate"])
    mm["delay"] = (mm.ReleaseDate - mm.EndDate).dt.days
    cpi = yoy("CPIAUCSL", fetch(PAPER + "CPIAUCSL.csv"))  # the paper's own CPI vintage
    ppi = yoy("PPIACO")  # not in the paper's repo, so taken from FRED today

    # Chair boundaries by meeting index, as in the paper's notebook.
    chairs = {"Full sample": (0, None), "Greenspan": (0, 81), "Bernanke": (81, 145),
              "Yellen": (145, 177), "Powell": (177, None)}
    paper = {"Full sample": (0.54, 0.45), "Greenspan": (0.46, 0.42), "Bernanke": (0.51, 0.40),
             "Yellen": (0.55, 0.57), "Powell": (0.81, 0.71)}
    c = next_reading(mm.ReleaseDate, cpi)
    p = next_reading(mm.ReleaseDate, ppi)
    rows = []
    for name, (a, b) in chairs.items():
        m = mm.our_measure[a:b].tolist()
        rc, pc = stats.pearsonr(m, c[a:b])
        rp, pp = stats.pearsonr(m, p[a:b])
        rows.append(dict(sample=name, n=len(m), rho_cpi=round(rc, 4), p_cpi=f"{pc:.1e}",
                         rho_ppi=round(rp, 4), p_ppi=f"{pp:.1e}",
                         delay_days=round(mm.delay[a:b].mean(), 2),
                         paper_cpi=paper[name][0], paper_ppi=paper[name][1]))
    table = pd.DataFrame(rows)
    mm.assign(next_cpi=c, next_ppi=p)[["ReleaseDate", "our_measure", "next_cpi", "next_ppi"]] \
        .to_csv(OUT / "minutes_score_vs_inflation.csv", index=False)
    return table


def trade(on_or_after=False):
    """QQQ long/short on the press-conference score.

    on_or_after=False replicates the paper's notebook: the close is looked up
    on the conference date itself. The emergency conference of Sunday
    15 Mar 2020 has no close, the gap spreads to its neighbours, and both
    series sit out 3 Mar -> 29 Apr 2020. That leaves 60 holding periods.
    on_or_after=True uses the first trading day on or after each conference
    instead, so no window is skipped (62 periods).
    """
    pc = pd.read_excel(fetch(PAPER + "aggregate_measure_pc.xlsx"))
    pc["EndDate"] = pd.to_datetime(pc["EndDate"], format="%B/%d/%Y")
    pc = pc.sort_values("EndDate").reset_index(drop=True)
    # Dividend-adjusted close, as the paper used. auto_adjust=True gives a
    # different series and does not reproduce the paper.
    qqq = yf.download("QQQ", start="2011-04-01", end="2022-09-30", auto_adjust=False, progress=False)
    close = qqq["Adj Close"].squeeze()
    close.index = pd.to_datetime(close.index).tz_localize(None)

    # Holding period k runs from press conference k to press conference k+1,
    # close to close. Position is set by the score of conference k.
    pc["close"] = close.reindex(pc.EndDate, method="bfill" if on_or_after else None).values
    pc["r"] = pc.close.pct_change(fill_method=None).shift(-1)  # QQQ return until the next conference
    pc = pc.dropna(subset=["r"]).reset_index(drop=True)
    pc["position"] = pc.our_measure.apply(lambda m: 1 if m <= 0 else -1)  # score 0 counts as long
    pc["V_strategy"] = 100 * (1 + pc.position * pc.r).cumprod()
    pc["V_buyhold"] = 100 * (1 + pc.r).cumprod()
    name = "qqq_trade_next_day.csv" if on_or_after else "qqq_trade.csv"
    pc[["EndDate", "our_measure", "position", "r", "V_strategy", "V_buyhold"]].to_csv(OUT / name, index=False)
    return pc


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)

    t = correlations()
    print("Table 6, meeting minutes vs next CPI/PPI\n", t.to_string(index=False))

    pc = trade()
    vs, vb = pc.V_strategy.iloc[-1], pc.V_buyhold.iloc[-1]
    print(f"\nFigure 2, $100 from {pc.EndDate.iloc[0]:%d %b %Y} over {len(pc)} holding periods")
    print(f"  strategy     ${vs:,.2f}   (paper $673.29)")
    print(f"  buy and hold ${vb:,.2f}   (paper $509.89)")
    print(f"  gap          ${vs - vb:,.2f}   (paper $163.40)")
    print(f"  periods long {int((pc.position == 1).sum())}, short {int((pc.position == -1).sum())}")

    fix = trade(on_or_after=True)
    print(f"\nCorrected: next trading day for the Sunday 15 Mar 2020 conference, {len(fix)} periods")
    print(f"  strategy     ${fix.V_strategy.iloc[-1]:,.2f}")
    print(f"  buy and hold ${fix.V_buyhold.iloc[-1]:,.2f}")

    print("\n2022 holding periods (worked example; r is QQQ return to the next conference)\n",
          pc[pc.EndDate >= "2021-12-01"][["EndDate", "our_measure", "position", "r",
                                           "V_strategy", "V_buyhold"]].round(4).to_string(index=False))

    # The check: our numbers must land on the paper's.
    assert abs(t.rho_cpi[0] - 0.54) < 0.01 and abs(t.rho_cpi[4] - 0.81) < 0.01, "CPI correlation drifted"
    assert abs(vb - 509.89) < 0.01 and abs(vs - 673.29) < 0.01, "trade does not match the paper"
    print("\nAll recomputed numbers match the paper.")
