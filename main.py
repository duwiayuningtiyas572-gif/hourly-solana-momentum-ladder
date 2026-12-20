"""Hourly Solana paper-trading bot for the bars-replay/v1 harness.

Strategy (deterministic, stdlib only): every 12 hourly bars, rank the seven
assets by 24h momentum scaled by realised volatility, add a small bonus for a
washed-out asset that is bouncing off its 24h low, and rebalance toward the
top four with weights capped at 25% each. Total exposure ladders with market
breadth (share of assets with positive 12h return) and the median 12h return,
so the bot presses in a broad uptrend and mostly holds cash in a broad
downtrend. Between rebalances it only acts on risk: a position down 5% from
cost, or giving back 6 points from a peak gain above 8%, is sold in full.
A wide 8-point rebalance band keeps turnover (and fees) low; winners are
held, not banked at the first rise.
"""

import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

CAP = 0.25
TOPK = 4
BAND = 0.08
EVERY = 12
STOP = -0.05
TRAIL = 0.06

history = {}      # symbol -> [close, ...] in arrival order (warm-up included)
peak_pnl = {}     # symbol -> best unrealised pnl fraction seen


def features(closes):
    def r(h):
        return closes[-1] / closes[-1 - h] - 1 if len(closes) > h else None
    rets = [closes[i] / closes[i - 1] - 1 for i in range(max(1, len(closes) - 24), len(closes))]
    vol = statistics.pstdev(rets) if len(rets) > 3 else 0.01
    return {
        "r3": r(3), "r12": r(12), "r24": r(24),
        "vol": max(vol, 0.002),
        "dd": closes[-1] / max(closes[-24:]) - 1,
        "bounce": closes[-1] / min(closes[-24:]) - 1,
    }


def target_weights(symbols):
    feats = {s: features(history[s]) for s in symbols if len(history.get(s, [])) > 24}
    r12s = [f["r12"] for f in feats.values() if f["r12"] is not None]
    if len(r12s) < 4:
        return {}
    breadth = sum(1 for x in r12s if x > 0) / len(r12s)
    med12 = statistics.median(r12s)
    expo = 0.25 + 0.55 * breadth + 0.20 * max(-0.05, min(0.05, med12)) / 0.05
    expo = max(0.15, min(0.98, expo))
    scores = {}
    for s, f in feats.items():
        if f["r24"] is None:
            continue
        score = f["r24"] / (f["vol"] * math.sqrt(24))
        if f["dd"] < -0.04 and (f["r3"] or 0) > 0:
            score += 0.8 * min(1.0, -f["dd"] / 0.10) * min(1.0, f["bounce"] / 0.03)
        scores[s] = score
    ranked = sorted(scores, key=lambda s: -scores[s])
    picks = [s for s in ranked[:TOPK] if scores[s] > 0]
    if not picks:
        quiet = min(feats, key=lambda s: feats[s]["vol"])
        return {quiet: 0.10}
    raw = {s: max(0.05, scores[s]) ** 0.5 for s in picks}
    total = sum(raw.values())
    weights = {s: min(CAP, expo * raw[s] / total) for s in picks}
    excess = expo - sum(weights.values())
    if excess > 0.01:
        room = [s for s in picks if weights[s] < CAP - 1e-9]
        if room:
            add = excess / len(room)
            for s in room:
                weights[s] = min(CAP, weights[s] + add)
    return weights


def on_batch(state, batch):
    for bar in batch["bars"]:
        history.setdefault(bar["symbol"], []).append(int(bar["c"]))
    if state.warming_up:
        return []
    symbols = sorted(state.symbols)
    equity = state.equity
    if equity <= 0:
        return []

    # Hourly risk exits, checked every bar.
    stopped = set()
    orders = []
    for s, holding in sorted(state.positions.items()):
        if holding.cost <= 0:
            continue
        pnl = state.value(s, holding.qty) / holding.cost - 1
        peak_pnl[s] = max(peak_pnl.get(s, 0.0), pnl)
        if pnl < STOP or (peak_pnl[s] > 0.08 and pnl < peak_pnl[s] - TRAIL):
            stopped.add(s)
            orders.append({"side": "sell", "symbol": s, "qty": holding.qty,
                           "max_slippage_bps": 800})

    traded_index = state.seq - state.warmup_bars
    if traded_index % EVERY != 0:
        return orders

    weights = target_weights(symbols)
    if not weights:
        # No 24h history yet (no warm-up): equal small probes across the board.
        weights = {s: 0.12 for s in symbols}
    for s in stopped:
        weights[s] = 0.0

    buys = []
    for s in symbols:
        holding = state.positions.get(s)
        current = state.value(s, holding.qty) / equity if holding else 0.0
        target = weights.get(s, 0.0)
        if s in stopped:
            continue
        if current - target > BAND and holding:
            frac = min(1.0, (current - target) / current)
            qty = int(holding.qty * frac)
            if qty > 0 and frac > 0.02:
                orders.append({"side": "sell", "symbol": s, "qty": qty,
                               "max_slippage_bps": 800})
        elif target - current > BAND:
            room = state.weight_room(s)
            notional = int(min((target - current) * equity, room))
            if notional >= 5_000_000:  # at least $5
                buys.append({"side": "buy", "symbol": s,
                             "notional_quote_units": notional,
                             "max_slippage_bps": 500})
    # A sell's proceeds cannot fund a buy in the same reply: cap buys to cash.
    total_buy = sum(o["notional_quote_units"] for o in buys)
    cash_cap = int(state.cash * 0.995)
    if total_buy > cash_cap > 0:
        for o in buys:
            o["notional_quote_units"] = int(o["notional_quote_units"] * cash_cap / total_buy)
        buys = [o for o in buys if o["notional_quote_units"] >= 5_000_000]
    elif cash_cap <= 0:
        buys = []
    return orders + buys


if __name__ == "__main__":
    makefun_bars.run(on_batch)
