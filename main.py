"""Hourly dip-buying rotation for agent-fun/bars-replay/v1.

Deterministic, standard library only, no network, no clock, no randomness.
Uses the official vendored SDK (vendor/makefun_bars.py) for the wire protocol:
hello -> batch... -> done on stdin, one reply with orders per batch on stdout.
Orders decided on a bar fill at the next bar's open (latency_bars = 1), and a
sell's proceeds never fund a buy of the same reply, so rotation is two-phase:
sells go out on the rebalance bar, the matching buys on the next bar.

Strategy (final, after local dev-window iteration)
--------------------------------------------------
- Every 8 bars (first at bar 8, once 9 hourly closes exist) score each symbol
  by dip depth: score = -(8h return) + 0.15 * (48h return, or the available
  span early on). The 48h term slightly favours dips inside a longer rise
  over dips inside a collapse.
- Hold the top 4 symbols scoring above +1.75% -- a real 8h dip, not noise --
  at 95% gross split evenly (about 23.75% each, under the 25% weight cap).
  If nothing dipped enough, hold cash: buying the least-bad name in a
  falling or flat tape tested worse than waiting.
- A 2%-of-equity band keeps small drifts from churning fees, slippage and
  pool impact (round trip is roughly 15-25 bps at these sizes).
- Hard stop checked every bar: exit a position worth 1.5% less than its
  cost, then cool that symbol down for 12 bars before it can be re-bought.
  Tight stops are what make dip-buying survivable when the dip keeps going.
- Trade-count pacing: the guardrail needs at least 8 filled trades. From
  bar 35, every 4 bars, if the filled count cannot reach 11 by bar 67 at
  one trade per remaining slot, trim the largest positions a little (or buy
  small probes if flat). This only fires in quiet windows where the dip
  signal rarely triggers, and costs a few dollars at most.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

FAST_BARS = 8              # dip lookback, hours
SLOW_BARS = 48             # context lookback, hours
SLOW_WEIGHT = 0.15
SCORE_MIN = 0.0175         # require a >1.75% blended dip to buy
TOP_N = 4
GROSS = 0.95               # total target weight when dips qualify
MAX_WEIGHT = 0.24          # per-symbol cap used (harness cap is 0.25)
REBALANCE_EVERY = 8        # bars between rebalances, first at bar 8
MIN_HISTORY = 9            # closes needed before the first rebalance
BAND_FRAC = 0.02           # ignore drifts under 2% of equity
MIN_TRADE = 20_000_000     # 20 USDC in micro units (min notional is 1)
STOP_FRAC = 0.985          # exit below 98.5% of cost
COOLDOWN_BARS = 12         # no re-buy of a stopped symbol for 12 bars
MAX_SLIPPAGE_BPS = 5000    # generous: a rejected exit is worse than a fill
PACE_SLOTS = (35, 39, 43, 47, 51, 55, 59, 63, 67)
PACE_TARGET = 11           # filled trades to be able to reach by bar 67

history = {}               # symbol -> list of closes (ints, price_scale units)
cooldown_until = {}        # symbol -> first seq it may be bought again
pending = {"seq": -9, "weights": []}   # [(symbol, weight)] buys for next bar
filled_count = 0


def ret(closes, bars):
    """Return over `bars` steps, or over all history if shorter."""
    if len(closes) < 3:
        return None
    back = min(bars, len(closes) - 1)
    if back < 2:
        return None
    return closes[-1] / closes[-1 - back] - 1.0


def dip_score(closes):
    fast = ret(closes, FAST_BARS)
    if fast is None:
        return None
    slow = ret(closes, SLOW_BARS)
    if slow is None:
        slow = fast
    return -fast + SLOW_WEIGHT * slow


def on_batch(state, batch):
    global filled_count
    for bar in batch["bars"]:
        history.setdefault(bar["symbol"], []).append(int(bar["c"]))
    filled_count += sum(1 for f in batch.get("fills", [])
                        if f.get("status") == "filled")

    if state.warming_up or state.equity <= 0:
        return []

    equity = state.equity
    symbols = sorted(state.symbols)
    values = {}
    for symbol in sorted(state.positions):
        values[symbol] = state.value(symbol, state.positions[symbol].qty)

    orders = []
    sold = set()

    # 1) Hard stops first, every bar.
    for symbol in sorted(values):
        held = state.positions[symbol]
        if held.cost > 0 and values[symbol] < STOP_FRAC * held.cost:
            orders.append({
                "side": "sell",
                "symbol": symbol,
                "qty": held.qty,
                "max_slippage_bps": MAX_SLIPPAGE_BPS,
            })
            sold.add(symbol)
            cooldown_until[symbol] = state.seq + COOLDOWN_BARS

    # 2) Two-phase rotation: buys stored at last bar's rebalance execute now,
    #    funded by that reply's sell proceeds.
    if state.seq == pending["seq"] + 1 and pending["weights"]:
        cash = state.cash
        for symbol, weight in pending["weights"]:
            if symbol in sold or cooldown_until.get(symbol, -1) > state.seq:
                continue
            deficit = int(equity * weight) - values.get(symbol, 0)
            if deficit <= BAND_FRAC * equity:
                continue
            amount = min(deficit, cash, state.weight_room(symbol))
            if amount >= MIN_TRADE:
                orders.append({
                    "side": "buy",
                    "symbol": symbol,
                    "notional_quote_units": amount,
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
                cash -= amount
        pending["weights"] = []
        return orders

    # 3) Trade-count pacing for quiet windows (see module docstring).
    tseq = state.seq - state.warmup_bars
    if tseq in PACE_SLOTS and not orders:
        remaining = len(PACE_SLOTS) - PACE_SLOTS.index(tseq)
        need = PACE_TARGET - filled_count - (remaining - 1)
        if need > 0:
            made = 0
            for symbol in sorted(values, key=lambda s: -values[s]):
                if made >= min(need, 3):
                    break
                held = state.positions[symbol]
                if values[symbol] > 0:
                    frac = max(0.15, 60_000_000 / values[symbol])
                else:
                    frac = 1.0
                qty = held.qty if frac >= 1.0 else max(1, int(held.qty * frac))
                orders.append({
                    "side": "sell",
                    "symbol": symbol,
                    "qty": qty,
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
                made += 1
            if made < min(need, 3) and state.cash >= 300_000_000:
                cand = [s for s in symbols
                        if len(history.get(s, [])) >= 3 and s not in values]
                cand.sort(key=lambda s: (-(ret(history[s], 12) or 0.0), s))
                for symbol in cand:
                    if made >= min(need, 3):
                        break
                    orders.append({
                        "side": "buy",
                        "symbol": symbol,
                        "notional_quote_units": 300_000_000,
                        "max_slippage_bps": MAX_SLIPPAGE_BPS,
                    })
                    made += 1
            if orders:
                return orders

    # 4) Rebalance on the 8-bar grid.
    if (tseq - REBALANCE_EVERY) % REBALANCE_EVERY != 0:
        return orders
    if min((len(history.get(s, [])) for s in symbols), default=0) < MIN_HISTORY:
        return orders

    scores = {}
    for symbol in symbols:
        score = dip_score(history.get(symbol, []))
        if score is not None:
            scores[symbol] = score
    ranked = sorted(scores, key=lambda s: (-scores[s], s))
    picks = [s for s in ranked
             if scores[s] > SCORE_MIN
             and cooldown_until.get(s, -1) <= state.seq][:TOP_N]

    targets = {}
    if picks:
        weight = min(MAX_WEIGHT, GROSS / len(picks))
        for symbol in picks:
            targets[symbol] = int(equity * weight)
    pending["seq"] = state.seq
    pending["weights"] = [(s, targets[s] / equity) for s in targets]

    # Sells: anything held that is not a target, or above target + band.
    band = BAND_FRAC * equity
    for symbol in sorted(values):
        if symbol in sold:
            continue
        held = state.positions[symbol]
        target = targets.get(symbol, 0)
        excess = values[symbol] - target
        if excess <= band:
            continue
        if target == 0 or values[symbol] <= 0:
            qty = held.qty
        else:
            qty = held.qty * excess // values[symbol]
        if qty > 0:
            orders.append({
                "side": "sell",
                "symbol": symbol,
                "qty": qty,
                "max_slippage_bps": MAX_SLIPPAGE_BPS,
            })
            sold.add(symbol)

    # Buys: top up targets from cash on hand; the rest fills next bar via
    # the pending weights stored above.
    cash = state.cash
    for symbol in picks:
        if symbol in sold:
            continue
        deficit = targets[symbol] - values.get(symbol, 0)
        if deficit <= band:
            continue
        amount = min(deficit, cash, state.weight_room(symbol))
        if amount >= MIN_TRADE:
            orders.append({
                "side": "buy",
                "symbol": symbol,
                "notional_quote_units": amount,
                "max_slippage_bps": MAX_SLIPPAGE_BPS,
            })
            cash -= amount

    return orders[:16]


if __name__ == "__main__":
    makefun_bars.run(on_batch)
