"""
Dual-Side Straddle Backtest — Long+Short simultaneous, isolated 15x, compounding pool
======================================================================================
Strategy:
  - Per coin, maintain a pool P (starts at $50).
  - Open Long = P/2 and Short = P/2, isolated margin, 15x leverage, at current price.
  - Every 1m bar, check both sides:
      TP:  either side reaches +5% ROI  (= 0.3333% price move in its favor) -> close
           BOTH sides, pool += tp_profit, reopen fresh 50/50 at new price. reason='tp'
      LIQ: either side reaches -100% ROI (= ~6.6667% adverse move, minus fees)
           -> that side is wiped (loses its full half). The OTHER (surviving) side
           is then closed at a locked-in +90% ROI stop (reason='liq'). Pool is
           updated by (-P/2 + 0.90 * P/2), reopen fresh 50/50 at new price.
  - No other SL. No max-hold. Runs continuously through all available 1m candles.
  - If data runs out mid-cycle -> close both sides at last close price, reason='eod'
    (not counted in win rate, flagged separately).

Win rate = tp_cycles / (tp_cycles + liq_cycles)  [eod cycles excluded from win rate]

Stats: per-coin + aggregate: total_cycles, tp_cycles, liq_cycles, win_rate,
profit_factor, net_pnl ($ and %), max_drawdown, sharpe_ratio (annualized from
daily mark-to-market returns), win_streak, lose_streak, avg_win, avg_loss,
expectancy, monthly breakdown, final pool value.
"""

import csv
import io
import json
import math
import sys
import time
import urllib.request
import urllib.error
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

# ───────────────────────── Config ─────────────────────────

ALL_SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "XRPUSDT",
    "1000BONKUSDT",
    "1000SHIBUSDT",
    "1000PEPEUSDT",
    "DOGEUSDT",
]

NUM_SHARDS = 8          # kept at 8 per standard template even though we have 7 coins
WORKERS = 16
TIMEFRAME = "1m"
START_YM = (2023, 12)
END_YM = (2025, 11)

LEVERAGE = 15
STARTING_POOL = 50.0      # per-coin starting pool, split 50/50 long+short
TP_ROI = 0.05              # +5% ROI target on margin
LIQ_ROI = 1.00              # -100% ROI = liquidation
SURVIVOR_LOCK_ROI = 0.90    # surviving side closed at +90% ROI after other side liquidates

FEE = 0.0         # zeroed out for pure strategy-logic iteration (no cost drag yet)
SLIP = 0.0         # zeroed out for pure strategy-logic iteration (no cost drag yet)

MIN_BARS = 5        # need at least a couple bars to do anything meaningful

# Price-move % equivalent to a given ROI at this leverage (ignoring fees, for reference/logging)
# roi = leverage * price_move  ->  price_move = roi / leverage
TP_PRICE_MOVE = TP_ROI / LEVERAGE            # 0.003333...
LIQ_PRICE_MOVE = LIQ_ROI / LEVERAGE           # 0.066667...

BASE_URL = "https://data.binance.vision/data/futures/um/monthly/klines/{sym}/{tf}/{sym}-{tf}-{y:04d}-{m:02d}.zip"


# ───────────────────────── Data fetch ─────────────────────────

def month_range(start_ym, end_ym):
    y, m = start_ym
    out = []
    while (y, m) <= end_ym:
        out.append((y, m))
        m += 1
        if m == 13:
            m = 1
            y += 1
    return out


def fetch_month(symbol, year, month):
    """Returns list of (ts, o, h, l, c) for one month, or [] if missing (404)."""
    url = BASE_URL.format(sym=symbol, tf=TIMEFRAME, y=year, m=month)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return []
        return []
    except Exception:
        return []

    out = []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            name = zf.namelist()[0]
            with zf.open(name) as f:
                text = io.TextIOWrapper(f, encoding="utf-8")
                reader = csv.reader(text)
                for row in reader:
                    if not row:
                        continue
                    try:
                        ts = int(row[0])
                    except ValueError:
                        continue  # header row
                    # Binance kline timestamps are ms (~1.7e12 today) or occasionally
                    # us (~1.7e15). Anything above ~1e11 is not plain unix-seconds
                    # (unix seconds won't exceed 1e11 until the year 5138), so divide
                    # down to seconds. us (>1e14) needs an extra /1000 vs ms.
                    if ts > 10**14:
                        ts = ts // 1000  # us -> ms
                    if ts > 10**11:
                        ts = ts // 1000  # ms -> s
                    o, h, l, c = float(row[1]), float(row[2]), float(row[3]), float(row[4])
                    out.append((ts, o, h, l, c))
    except Exception:
        return []
    return out


def fetch_symbol(symbol):
    months = month_range(START_YM, END_YM)
    candles = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fetch_month, symbol, y, m): (y, m) for (y, m) in months}
        for fut in as_completed(futs):
            res = fut.result()
            if res:
                candles.extend(res)
    candles = list({c[0]: c for c in candles}.values())
    candles.sort(key=lambda x: x[0])
    return candles


# ───────────────────────── Backtest core ─────────────────────────

def roi_long(entry, price):
    return LEVERAGE * (price - entry) / entry

def roi_short(entry, price):
    return LEVERAGE * (entry - price) / entry


def backtest(symbol, candles):
    """
    Runs the compounding straddle strategy across all candles for one symbol.
    Returns (cycles, pool_history) where:
      cycles = list of cycle dicts (one per TP/liq/eod event)
      pool_history = list of (ts, pool_value) snapshots, one per candle close, for drawdown/sharpe
    """
    cycles = []
    pool_history = []

    if len(candles) < MIN_BARS:
        return cycles, pool_history

    pool = STARTING_POOL
    i = 0
    n = len(candles)

    # open initial position at first candle's close (enter on next bar open in spirit of
    # the handoff doc's convention; here, since this is a continuous always-on straddle,
    # we treat candle i's close as the signal and open at candle i+1's open)
    entry_idx = 0
    entry_price = candles[0][4] * (1 + FEE + SLIP)   # approx entry cost baked in once; per-side below
    long_entry = candles[0][4]
    short_entry = candles[0][4]
    cycle_start_ts = candles[0][0]
    cycle_open_price = candles[0][4]

    long_margin = pool / 2.0
    short_margin = pool / 2.0

    for idx in range(1, n):
        ts, o, h, l, c = candles[idx]
        pool_history.append((ts, pool))

        # Conservative intrabar check order: liquidation first, then TP (mirrors SL-before-TP
        # convention). We check against high/low to catch intrabar touches.
        long_roi_hi = roi_long(long_entry, h)
        long_roi_lo = roi_long(long_entry, l)
        short_roi_hi = roi_short(short_entry, l)   # short gains when price falls -> use low
        short_roi_lo = roi_short(short_entry, h)   # short loses when price rises -> use high

        long_liq = long_roi_lo <= -LIQ_ROI
        short_liq = short_roi_lo <= -LIQ_ROI
        long_tp = long_roi_hi >= TP_ROI
        short_tp = short_roi_hi >= TP_ROI

        event = None
        exit_price = c

        if long_liq or short_liq:
            # one side liquidated; the other side is closed at the +90% ROI lock.
            # Both legs are pinned to the SAME trigger price (the liquidation price),
            # mirroring a live bot reacting instantly to the liquidation event.
            if long_liq and short_liq:
                # both liquidated same bar (extreme/rare) -> both wiped, no survivor bonus
                pnl = -long_margin - short_margin
                event = "liq_both"
                # use whichever liq price is more extreme for logging purposes
                exit_price = l if long_roi_lo <= short_roi_lo else h
            elif long_liq:
                # long wiped at its exact liquidation price; short locked at +90% ROI
                # AT THAT SAME PRICE instant (not candle close).
                liq_price = long_entry * (1 - LIQ_PRICE_MOVE)
                survivor_pnl = SURVIVOR_LOCK_ROI * short_margin
                pnl = -long_margin + survivor_pnl
                event = "liq"
                exit_price = liq_price
            else:
                # short wiped at its exact liquidation price; long locked at +90% ROI
                # AT THAT SAME PRICE instant (not candle close).
                liq_price = short_entry * (1 + LIQ_PRICE_MOVE)
                survivor_pnl = SURVIVOR_LOCK_ROI * long_margin
                pnl = -short_margin + survivor_pnl
                event = "liq"
                exit_price = liq_price
        elif long_tp or short_tp:
            # either side hit TP -> close BOTH at that exact trigger price instant
            # (realistic for a live bot: TP fill price = trigger; opposite side's
            # market-close order fires at that same moment, not at candle close).
            if long_tp:
                tp_price = long_entry * (1 + TP_PRICE_MOVE)
                win_pnl = TP_ROI * long_margin
                other_pnl = roi_short(short_entry, tp_price) * short_margin
                exit_price = tp_price
            else:
                tp_price = short_entry * (1 - TP_PRICE_MOVE)
                win_pnl = TP_ROI * short_margin
                other_pnl = roi_long(long_entry, tp_price) * long_margin
                exit_price = tp_price
            pnl = win_pnl + other_pnl
            event = "tp"

        if event is not None:
            net_pnl = pnl - (long_margin + short_margin) * (FEE + SLIP) * 2  # round-trip costs both sides
            pool += net_pnl
            cycles.append({
                "symbol": symbol,
                "entry_ts": cycle_start_ts,
                "exit_ts": ts,
                "entry_price": cycle_open_price,
                "exit_price": exit_price,
                "pool_before": pool - net_pnl,
                "pool_after": pool,
                "pnl": net_pnl,
                "reason": event,
                "bars": idx - entry_idx,
            })
            if pool <= 0:
                pool = 0.0
                # pool wiped out entirely -> stop trading this symbol
                break

            # reopen fresh at this candle's close
            entry_idx = idx
            long_entry = c
            short_entry = c
            cycle_start_ts = ts
            cycle_open_price = c
            long_margin = pool / 2.0
            short_margin = pool / 2.0

    # end of data: close any still-open cycle at last price, mark as eod (excluded from win rate)
    if entry_idx < n - 1 and pool > 0:
        last_ts, _, _, _, last_c = candles[-1]
        unreal = roi_long(long_entry, last_c) * long_margin + roi_short(short_entry, last_c) * short_margin
        pool_after = pool + unreal
        cycles.append({
            "symbol": symbol,
            "entry_ts": cycle_start_ts,
            "exit_ts": last_ts,
            "entry_price": cycle_open_price,
            "exit_price": last_c,
            "pool_before": pool,
            "pool_after": pool_after,
            "pnl": unreal,
            "reason": "eod",
            "bars": (n - 1) - entry_idx,
        })
        pool = pool_after

    return cycles, pool_history


# ───────────────────────── Stats ─────────────────────────

def max_drawdown(values):
    """values: list of numbers (equity curve). Returns max peak-to-trough % drawdown."""
    if not values:
        return 0.0
    peak = values[0]
    max_dd = 0.0
    for v in values:
        if v > peak:
            peak = v
        if peak > 0:
            dd = (peak - v) / peak
            if dd > max_dd:
                max_dd = dd
    return max_dd * 100.0


def daily_returns_from_pool_history(pool_history):
    """pool_history: list of (ts_seconds, pool_value). Returns list of daily pct returns."""
    if not pool_history:
        return []
    by_day = {}
    for ts, val in pool_history:
        day = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        by_day[day] = val  # last value of the day wins
    days_sorted = sorted(by_day.keys())
    vals = [by_day[d] for d in days_sorted]
    rets = []
    for i in range(1, len(vals)):
        prev = vals[i - 1]
        if prev > 0:
            rets.append((vals[i] - prev) / prev)
    return rets


def sharpe_ratio(daily_rets):
    if len(daily_rets) < 2:
        return 0.0
    mean = sum(daily_rets) / len(daily_rets)
    var = sum((r - mean) ** 2 for r in daily_rets) / (len(daily_rets) - 1)
    std = math.sqrt(var)
    if std == 0:
        return 0.0
    return (mean / std) * math.sqrt(365)


def streaks(cycles):
    """cycles already filtered to tp/liq only, in chronological order."""
    max_win = cur_win = 0
    max_lose = cur_lose = 0
    for c in cycles:
        if c["reason"] == "tp":
            cur_win += 1
            cur_lose = 0
        else:  # liq / liq_both
            cur_lose += 1
            cur_win = 0
        max_win = max(max_win, cur_win)
        max_lose = max(max_lose, cur_lose)
    return max_win, max_lose


def stats_for_cycles(cycles, pool_history, starting_pool):
    countable = [c for c in cycles if c["reason"] in ("tp", "liq", "liq_both")]
    tp_cycles = [c for c in countable if c["reason"] == "tp"]
    liq_cycles = [c for c in countable if c["reason"] in ("liq", "liq_both")]

    total = len(countable)
    n_tp = len(tp_cycles)
    n_liq = len(liq_cycles)
    win_rate = (n_tp / total * 100.0) if total > 0 else 0.0

    gains = sum(c["pnl"] for c in tp_cycles if c["pnl"] > 0)
    losses = sum(c["pnl"] for c in liq_cycles if c["pnl"] < 0)
    profit_factor = (gains / abs(losses)) if losses != 0 else (float("inf") if gains > 0 else 0.0)

    final_pool = cycles[-1]["pool_after"] if cycles else starting_pool
    net_pnl = final_pool - starting_pool
    net_pnl_pct = (net_pnl / starting_pool * 100.0) if starting_pool else 0.0

    equity_curve = [starting_pool] + [c["pool_after"] for c in cycles]
    mdd = max_drawdown(equity_curve)

    daily_rets = daily_returns_from_pool_history(pool_history)
    sharpe = sharpe_ratio(daily_rets)

    win_streak, lose_streak = streaks(countable)

    avg_win = (gains / n_tp) if n_tp else 0.0
    avg_loss = (losses / n_liq) if n_liq else 0.0
    expectancy = (gains + losses) / total if total else 0.0

    monthly = {}
    for c in cycles:
        if c["reason"] not in ("tp", "liq", "liq_both"):
            continue
        ym = datetime.fromtimestamp(c["exit_ts"], tz=timezone.utc).strftime("%Y-%m")
        d = monthly.setdefault(ym, {"pnl": 0.0, "n": 0, "w": 0})
        d["pnl"] += c["pnl"]
        d["n"] += 1
        if c["reason"] == "tp":
            d["w"] += 1

    return {
        "total_cycles": total,
        "tp_cycles": n_tp,
        "liq_cycles": n_liq,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 4) if profit_factor != float("inf") else None,
        "starting_pool": starting_pool,
        "final_pool": round(final_pool, 4),
        "net_pnl": round(net_pnl, 4),
        "net_pnl_pct": round(net_pnl_pct, 2),
        "max_drawdown_pct": round(mdd, 2),
        "sharpe_ratio": round(sharpe, 4),
        "win_streak": win_streak,
        "lose_streak": lose_streak,
        "avg_win": round(avg_win, 4),
        "avg_loss": round(avg_loss, 4),
        "expectancy": round(expectancy, 4),
        "monthly": {k: {"pnl": round(v["pnl"], 4), "n": v["n"], "w": v["w"]} for k, v in sorted(monthly.items())},
    }


# ───────────────────────── Shard runner ─────────────────────────

def run_shard(shard_idx):
    symbols = ALL_SYMBOLS[shard_idx::NUM_SHARDS]
    shard_result = {
        "shard": shard_idx,
        "symbols": symbols,
        "with_data": [],
        "per_symbol": {},
        "elapsed": 0.0,
    }
    t0 = time.time()

    if not symbols:
        shard_result["elapsed"] = time.time() - t0
        with open(f"shard_{shard_idx}.json", "w") as f:
            json.dump(shard_result, f)
        return

    for sym in symbols:
        candles = fetch_symbol(sym)
        if len(candles) < MIN_BARS:
            continue
        shard_result["with_data"].append(sym)
        cycles, pool_history = backtest(sym, candles)
        sym_stats = stats_for_cycles(cycles, pool_history, STARTING_POOL)
        shard_result["per_symbol"][sym] = {
            "cycles": cycles,
            "stats": sym_stats,
        }

    shard_result["elapsed"] = time.time() - t0

    # geo-block / total failure guard
    if not shard_result["with_data"] and symbols:
        shard_result["error"] = "No symbols returned data — possible geo-block or Binance archive access issue."
        print(f"ERROR: shard {shard_idx} got 0 symbols with data. Aborting shard with error flag.", file=sys.stderr)

    with open(f"shard_{shard_idx}.json", "w") as f:
        json.dump(shard_result, f)


# ───────────────────────── Merge ─────────────────────────

def merge_shards():
    all_per_symbol = {}
    all_with_data = []
    attempted = []
    errors = []

    for i in range(NUM_SHARDS):
        path = f"shard_{i}.json"
        try:
            with open(path) as f:
                shard = json.load(f)
        except FileNotFoundError:
            continue
        attempted.extend(shard.get("symbols", []))
        all_with_data.extend(shard.get("with_data", []))
        all_per_symbol.update(shard.get("per_symbol", {}))
        if "error" in shard:
            errors.append(f"shard {i}: {shard['error']}")

    if not all_with_data:
        report = {"error": "No symbols had data across any shard. Aborting.", "errors": errors}
        with open("backtest_report.json", "w") as f:
            json.dump(report, f, indent=2)
        with open("backtest_summary.txt", "w") as f:
            f.write("BACKTEST FAILED\n" + "\n".join(errors))
        print("ERROR: no data across all shards.", file=sys.stderr)
        return

    # aggregate: combine all cycles across coins, weight pool growth individually but
    # report combined starting/final across all coins (7 x $50 = $350 style total)
    combined_starting = STARTING_POOL * len(all_with_data)
    combined_final = 0.0
    combined_tp = 0
    combined_liq = 0
    combined_total = 0
    combined_gains = 0.0
    combined_losses = 0.0
    all_cycles_chrono = []  # for aggregate streaks or reference (per-coin streaks are more meaningful)

    per_coin_summary = {}
    for sym, data in all_per_symbol.items():
        st = data["stats"]
        combined_final += st["final_pool"]
        combined_tp += st["tp_cycles"]
        combined_liq += st["liq_cycles"]
        combined_total += st["total_cycles"]
        combined_gains += st["avg_win"] * st["tp_cycles"]
        combined_losses += st["avg_loss"] * st["liq_cycles"]
        per_coin_summary[sym] = st
        for c in data["cycles"]:
            all_cycles_chrono.append(c)

    all_cycles_chrono.sort(key=lambda c: c["exit_ts"])
    agg_win_streak, agg_lose_streak = streaks([c for c in all_cycles_chrono if c["reason"] in ("tp", "liq", "liq_both")])

    combined_pf = (combined_gains / abs(combined_losses)) if combined_losses != 0 else None
    combined_win_rate = (combined_tp / combined_total * 100.0) if combined_total else 0.0
    combined_net_pnl = combined_final - combined_starting
    combined_net_pnl_pct = (combined_net_pnl / combined_starting * 100.0) if combined_starting else 0.0

    report = {
        "period": f"{START_YM[0]}-{START_YM[1]:02d} to {END_YM[0]}-{END_YM[1]:02d}",
        "timeframe": TIMEFRAME,
        "leverage": LEVERAGE,
        "symbols_attempted": sorted(set(attempted)),
        "symbols_with_data": sorted(set(all_with_data)),
        "aggregate": {
            "starting_capital": combined_starting,
            "final_capital": round(combined_final, 4),
            "net_pnl": round(combined_net_pnl, 4),
            "net_pnl_pct": round(combined_net_pnl_pct, 2),
            "total_cycles": combined_total,
            "tp_cycles": combined_tp,
            "liq_cycles": combined_liq,
            "win_rate_pct": round(combined_win_rate, 2),
            "profit_factor": round(combined_pf, 4) if combined_pf is not None else None,
            "win_streak_overall": agg_win_streak,
            "lose_streak_overall": agg_lose_streak,
        },
        "per_coin": per_coin_summary,
    }

    with open("backtest_report.json", "w") as f:
        json.dump(report, f, indent=2)

    # summary.txt
    lines = []
    lines.append("DUAL-SIDE STRADDLE BACKTEST SUMMARY")
    lines.append("=" * 50)
    lines.append(f"Period: {report['period']}  Timeframe: {TIMEFRAME}  Leverage: {LEVERAGE}x")
    lines.append(f"Symbols attempted: {len(report['symbols_attempted'])}  With data: {len(report['symbols_with_data'])}")
    lines.append("")
    agg = report["aggregate"]
    lines.append(f"Starting capital: ${agg['starting_capital']:.2f}")
    lines.append(f"Final capital:    ${agg['final_capital']:.2f}")
    lines.append(f"Net PnL:          ${agg['net_pnl']:.2f} ({agg['net_pnl_pct']:.2f}%)")
    lines.append(f"Total cycles:     {agg['total_cycles']}  (TP: {agg['tp_cycles']}  LIQ: {agg['liq_cycles']})")
    lines.append(f"Win rate:         {agg['win_rate_pct']:.2f}%")
    lines.append(f"Profit factor:    {agg['profit_factor']}")
    lines.append(f"Win streak (max): {agg['win_streak_overall']}   Lose streak (max): {agg['lose_streak_overall']}")
    lines.append("")

    usable = (agg["profit_factor"] or 0) >= 1.5 and agg["win_rate_pct"] >= 42
    lines.append(f"RECOMMENDATION: {'✅ USABLE' if usable else '❌ NOT USABLE'} (PF>=1.5 and WR>=42% threshold)")
    lines.append("")
    lines.append("PER-COIN BREAKDOWN")
    lines.append("-" * 50)
    for sym, st in sorted(per_coin_summary.items(), key=lambda kv: kv[1]["net_pnl"], reverse=True):
        lines.append(
            f"{sym:16s} cycles={st['total_cycles']:5d} WR={st['win_rate_pct']:6.2f}%  "
            f"PF={st['profit_factor']}  netPnL=${st['net_pnl']:8.2f} ({st['net_pnl_pct']:7.2f}%)  "
            f"MDD={st['max_drawdown_pct']:6.2f}%  Sharpe={st['sharpe_ratio']:6.3f}  "
            f"finalPool=${st['final_pool']:.2f}  winStreak={st['win_streak']} loseStreak={st['lose_streak']}"
        )
    lines.append("")
    lines.append("MONTHLY PNL (aggregate across coins)")
    lines.append("-" * 50)
    monthly_agg = {}
    for sym, st in per_coin_summary.items():
        for ym, d in st["monthly"].items():
            agg_m = monthly_agg.setdefault(ym, {"pnl": 0.0, "n": 0, "w": 0})
            agg_m["pnl"] += d["pnl"]
            agg_m["n"] += d["n"]
            agg_m["w"] += d["w"]
    for ym in sorted(monthly_agg.keys()):
        d = monthly_agg[ym]
        wr = (d["w"] / d["n"] * 100.0) if d["n"] else 0.0
        lines.append(f"{ym}: pnl=${d['pnl']:8.2f}  n={d['n']:4d}  wr={wr:5.1f}%")

    with open("backtest_summary.txt", "w") as f:
        f.write("\n".join(lines))


# ───────────────────────── Entry point ─────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python backtest.py <shard_idx|merge>")
        sys.exit(1)
    arg = sys.argv[1]
    if arg == "merge":
        merge_shards()
    else:
        run_shard(int(arg))
