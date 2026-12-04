"""
Dual-Side Straddle Backtest — Long+Short simultaneous, isolated 15x, compounding pool
======================================================================================
Strategy (v3 — liquidation-only trigger, flat survivor credit):
  - Per coin, maintain a pool P (starts at $50).
  - Open Long = P/2 and Short = P/2, isolated margin, 15x leverage, at current price.
  - There is NO independent take-profit trigger. By mirror symmetry, a long/short pair
    opened at the same entry price can never both be in profit from the same price
    move, so any TP that closes both sides together at a shared price always nets to
    ~$0 (gain and loss cancel exactly) — this was tested and confirmed in an earlier
    iteration. The only real edge comes from the asymmetric survivor credit below.
  - Every 1m bar, check both sides' high/low for a touch of -100% ROI (liquidation,
    ~6.6667% adverse move):
      LIQ: whichever side hits -100% ROI first is wiped (loses its full half, P/2).
           The OTHER (surviving) side is immediately credited a FLAT +105% ROI on its
           own margin (P/2) — this is a fixed rule, NOT computed from actual market
           price at that instant. Net per cycle = -0.5P + 1.05*(0.5P) = +0.025P, i.e.
           the pool grows 2.5% every cycle. reason='liq'.
      Edge case: if both sides touch -100% in the same bar (extreme gap), both are
           wiped with no survivor credit. reason='liq_both'. Net = -1.0P (full loss).
  - No other SL/TP. No max-hold. Runs continuously through all available 1m candles.
  - If data runs out mid-cycle -> close both sides at last close price (mark-to-market
    unrealized), reason='eod' (not counted in win rate, flagged separately).

Win rate = cycles with pnl>0 / all liq-type cycles. Since every normal liquidation
cycle nets +2.5% by construction, win rate will be ~100% unless liq_both events occur.

Stats: per-coin + aggregate: total_cycles, tp_cycles (kept as key name for win
count), liq_cycles (kept as key name for loss count), win_rate,
profit_factor, net_pnl ($ and %), max_drawdown, sharpe_ratio (annualized from
daily mark-to-market returns), win_streak, lose_streak, avg_win, avg_loss,
expectancy, monthly breakdown, final pool value.
"""

import csv
import io
import json
import math
import os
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
LIQ_ROI = 1.00              # -100% ROI = liquidation (opens phase 2 for the survivor,
                             # or ends the cycle outright in a liq_both edge case)

# --- Survivor-phase levels (real price-tracked, NOT a flat credit) ---
# Once one side liquidates, the OTHER side's real position stays open and is tracked
# against these levels until it resolves:
#
# SURVIVOR_TP_ROI is overridable via the BT_TP_ROI env var so the same script can be
# run multiple times (e.g. a GitHub Actions matrix) at different TP targets without
# duplicating the file. Defaults to 1.05 (105%) if unset.
SURVIVOR_TP_ROI = float(os.environ.get("BT_TP_ROI", "1.05"))
SURVIVOR_ARM_ROI = 1.00  # once the survivor FIRST touches this ROI, the SL below is armed
SURVIVOR_SL_ROI = 0.90   # SL: only live after SURVIVOR_ARM_ROI has been touched once;
                          # before that touch, the survivor has no protection at all and
                          # can fall all the way back to its own -100% liquidation.
# Net per cycle when TP resolves: -0.5*P + SURVIVOR_TP_ROI*(0.5*P)
# Net per cycle when armed-SL resolves: -0.5*P + 0.90*(0.5*P) = -0.05*P  (pool -5%)
# Net per cycle when survivor itself liquidates (SL never armed): -1.0*P  (full wipe)

FEE = 0.0         # zeroed out for pure strategy-logic iteration (no cost drag yet)
SLIP = 0.0         # zeroed out for pure strategy-logic iteration (no cost drag yet)

MIN_BARS = 5        # need at least a couple bars to do anything meaningful

# Price-move % equivalent to a given ROI at this leverage (ignoring fees, for reference/logging)
# roi = leverage * price_move  ->  price_move = roi / leverage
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

    Each cycle has two phases:
      PHASE 1 (both sides open): Long=P/2, Short=P/2 at the same entry price.
        Checked every bar for -100% ROI (liquidation) on either side.
      PHASE 2 (survivor only, after one side liquidates): the dead side's margin
        is gone; the surviving side's REAL position stays open and is tracked
        against two levels:
          - TP at +105% ROI -> close here if reached, regardless of SL arm state.
          - SL at +90% ROI, but only ARMED once the survivor has first touched
            +100% ROI. Before that touch, the survivor has no protection at all
            and can ride all the way back down with nothing stopping it (short
            of its own eventual liquidation, since it's still a real position).
          - If a single bar's range clears both the arm point and the +105% TP
            without a pullback being caught in between, TP wins (no reason to
            worry about the SL if the position is already closing in profit).
        Once phase 2 resolves (TP or armed-SL hit), OR if the survivor itself
        later liquidates (dropped all the way to -100% with no SL ever armed),
        the cycle ends and both sides reopen fresh 50/50 at the new price.

    Returns (cycles, pool_history) where:
      cycles = list of cycle dicts (one per resolved cycle)
      pool_history = list of (ts, pool_value) snapshots, one per candle close
    """
    cycles = []
    pool_history = []

    if len(candles) < MIN_BARS:
        return cycles, pool_history

    pool = STARTING_POOL
    n = len(candles)

    entry_idx = 0
    cycle_start_ts = candles[0][0]
    cycle_open_price = candles[0][4]

    long_margin = pool / 2.0
    short_margin = pool / 2.0
    long_entry = candles[0][4]
    short_entry = candles[0][4]

    # Phase state: "open" = both sides live, waiting for a liquidation.
    #              "survivor" = one side dead, tracking the other against TP/armed-SL.
    phase = "open"
    survivor_side = None     # "long" or "short" once in survivor phase
    survivor_entry = None
    survivor_margin = None
    sl_armed = False
    dead_margin = None       # the margin already lost from the dead side, carried
                             # through phase 2 so the final pnl accounts for it

    idx = 1
    while idx < n:
        ts, o, h, l, c = candles[idx]
        pool_history.append((ts, pool))

        event = None
        exit_price = c
        pnl = None

        if phase == "open":
            long_roi_lo = roi_long(long_entry, l)
            short_roi_lo = roi_short(short_entry, h)
            long_liq = long_roi_lo <= -LIQ_ROI
            short_liq = short_roi_lo <= -LIQ_ROI

            if long_liq and short_liq:
                # both wiped in the same bar (extreme gap) -> no survivor phase at all
                pnl = -long_margin - short_margin
                event = "liq_both"
                exit_price = l if long_roi_lo <= short_roi_lo else h
            elif long_liq or short_liq:
                # one side dead -> enter phase 2 tracking the survivor's REAL price
                if long_liq:
                    dead_margin = long_margin
                    survivor_side = "short"
                    survivor_entry = short_entry
                    survivor_margin = short_margin
                else:
                    dead_margin = short_margin
                    survivor_side = "long"
                    survivor_entry = long_entry
                    survivor_margin = long_margin
                phase = "survivor"
                sl_armed = False
                # don't advance idx -- re-check this same bar for the survivor's
                # own TP/SL/liq in case the same candle's range also resolves phase 2
                continue

        elif phase == "survivor":
            if survivor_side == "long":
                roi_hi = roi_long(survivor_entry, h)
                roi_lo = roi_long(survivor_entry, l)
            else:
                roi_hi = roi_short(survivor_entry, l)   # short gains as price falls
                roi_lo = roi_short(survivor_entry, h)   # short loses as price rises

            # Arm BEFORE checking the SL on this same bar: the bar that puts the
            # survivor's high past the arm point may be the SAME bar whose low/high
            # also dips back to the SL level (e.g. the very bar where the other side
            # just liquidated -- by mirror symmetry the survivor is already at ~+100%
            # ROI that instant, so arming always happens on cycle's first survivor
            # bar). Checking hit_sl against a stale, not-yet-updated sl_armed would
            # miss a same-bar arm-then-dip-to-SL round trip entirely.
            if roi_hi >= SURVIVOR_ARM_ROI:
                sl_armed = True

            hit_tp = roi_hi >= SURVIVOR_TP_ROI
            hit_sl = sl_armed and roi_lo <= SURVIVOR_SL_ROI
            hit_liq = roi_lo <= -LIQ_ROI   # survivor can still itself be liquidated if it
                                            # never arms the SL and keeps falling

            if hit_tp:
                # TP wins outright even if the same bar also cleared the arm point
                survivor_pnl = SURVIVOR_TP_ROI * survivor_margin
                pnl = -dead_margin + survivor_pnl
                event = "tp"
                exit_price = (survivor_entry * (1 + SURVIVOR_TP_ROI / LEVERAGE)
                              if survivor_side == "long"
                              else survivor_entry * (1 - SURVIVOR_TP_ROI / LEVERAGE))
            elif hit_sl:
                survivor_pnl = SURVIVOR_SL_ROI * survivor_margin
                pnl = -dead_margin + survivor_pnl
                event = "sl"
                exit_price = (survivor_entry * (1 + SURVIVOR_SL_ROI / LEVERAGE)
                              if survivor_side == "long"
                              else survivor_entry * (1 - SURVIVOR_SL_ROI / LEVERAGE))
            elif hit_liq:
                # survivor itself liquidates (SL never got armed) -> total loss of pool
                pnl = -dead_margin - survivor_margin
                event = "liq_both"
                exit_price = (survivor_entry * (1 - LIQ_PRICE_MOVE)
                              if survivor_side == "long"
                              else survivor_entry * (1 + LIQ_PRICE_MOVE))
            # else: no close this bar; sl_armed (possibly just set True above) carries
            # forward to the next bar's check either way.

        if event is not None:
            net_pnl = pnl - (long_margin + short_margin) * (FEE + SLIP) * 2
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
                break

            # reopen fresh at this candle's close
            entry_idx = idx
            long_entry = c
            short_entry = c
            cycle_start_ts = ts
            cycle_open_price = c
            long_margin = pool / 2.0
            short_margin = pool / 2.0
            phase = "open"
            survivor_side = None
            sl_armed = False

        idx += 1

    # end of data: close whatever is open at last price, mark as eod
    if entry_idx < n - 1 and pool > 0:
        last_ts, _, _, _, last_c = candles[-1]
        if phase == "open":
            unreal = (roi_long(long_entry, last_c) * long_margin
                      + roi_short(short_entry, last_c) * short_margin)
        else:
            surv_roi = (roi_long(survivor_entry, last_c) if survivor_side == "long"
                        else roi_short(survivor_entry, last_c))
            unreal = -dead_margin + surv_roi * survivor_margin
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
        if c["pnl"] > 0:
            cur_win += 1
            cur_lose = 0
        else:
            cur_lose += 1
            cur_win = 0
        max_win = max(max_win, cur_win)
        max_lose = max(max_lose, cur_lose)
    return max_win, max_lose


def stats_for_cycles(cycles, pool_history, starting_pool):
    # Three real outcomes now: "tp" (survivor hit +105% -> net +2.5% of pool),
    # "sl" (survivor's armed stop hit +90% -> net -5% of pool), and "liq_both"
    # (both sides died -- either in the same open-phase bar, or the survivor itself
    # later liquidated after never arming its SL -> net -100% of pool). A cycle is a
    # "win" if net pnl > 0 and a "loss" if net pnl <= 0, classified by actual pnl
    # sign rather than trusting the reason string alone.
    countable = [c for c in cycles if c["reason"] in ("tp", "sl", "liq_both")]
    win_cycles = [c for c in countable if c["pnl"] > 0]
    loss_cycles = [c for c in countable if c["pnl"] <= 0]

    total = len(countable)
    n_tp = len(win_cycles)     # kept as 'tp_cycles' key name for report-shape continuity
    n_liq = len(loss_cycles)   # kept as 'liq_cycles' key name for report-shape continuity
    win_rate = (n_tp / total * 100.0) if total > 0 else 0.0

    gains = sum(c["pnl"] for c in win_cycles)
    losses = sum(c["pnl"] for c in loss_cycles)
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
        if c["reason"] not in ("tp", "sl", "liq_both"):
            continue
        ym = datetime.fromtimestamp(c["exit_ts"], tz=timezone.utc).strftime("%Y-%m")
        d = monthly.setdefault(ym, {"pnl": 0.0, "n": 0, "w": 0})
        d["pnl"] += c["pnl"]
        d["n"] += 1
        if c["pnl"] > 0:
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

# Tag appended to every output filename so multiple TP variations (or any other
# parameter sweep) run in parallel/sequence without overwriting each other's files.
# Defaults to a value derived from the active TP so you always get a sane tag even
# if BT_TAG isn't explicitly set.
BT_TAG = os.environ.get("BT_TAG", f"tp{SURVIVOR_TP_ROI*100:.0f}")


def run_shard(shard_idx):
    symbols = ALL_SYMBOLS[shard_idx::NUM_SHARDS]
    shard_result = {
        "shard": shard_idx,
        "tag": BT_TAG,
        "tp_roi": SURVIVOR_TP_ROI,
        "symbols": symbols,
        "with_data": [],
        "per_symbol": {},
        "elapsed": 0.0,
    }
    t0 = time.time()

    if not symbols:
        shard_result["elapsed"] = time.time() - t0
        with open(f"shard_{shard_idx}_{BT_TAG}.json", "w") as f:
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

    with open(f"shard_{shard_idx}_{BT_TAG}.json", "w") as f:
        json.dump(shard_result, f)


# ───────────────────────── Merge ─────────────────────────

def merge_shards():
    all_per_symbol = {}
    all_with_data = []
    attempted = []
    errors = []

    for i in range(NUM_SHARDS):
        path = f"shard_{i}_{BT_TAG}.json"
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
        with open(f"backtest_report_{BT_TAG}.json", "w") as f:
            json.dump(report, f, indent=2)
        with open(f"backtest_summary_{BT_TAG}.txt", "w") as f:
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
    agg_win_streak, agg_lose_streak = streaks([c for c in all_cycles_chrono if c["reason"] in ("tp", "sl", "liq_both")])

    combined_pf = (combined_gains / abs(combined_losses)) if combined_losses != 0 else None
    combined_win_rate = (combined_tp / combined_total * 100.0) if combined_total else 0.0
    combined_net_pnl = combined_final - combined_starting
    combined_net_pnl_pct = (combined_net_pnl / combined_starting * 100.0) if combined_starting else 0.0

    report = {
        "tag": BT_TAG,
        "tp_roi": SURVIVOR_TP_ROI,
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

    with open(f"backtest_report_{BT_TAG}.json", "w") as f:
        json.dump(report, f, indent=2)

    # summary.txt
    lines = []
    lines.append(f"DUAL-SIDE STRADDLE BACKTEST SUMMARY  (TP={SURVIVOR_TP_ROI*100:.0f}%, tag={BT_TAG})")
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

    with open(f"backtest_summary_{BT_TAG}.txt", "w") as f:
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
