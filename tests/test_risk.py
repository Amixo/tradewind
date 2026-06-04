from datetime import datetime, timezone, timedelta
from tradewind.risk import RiskManager

NOW = datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)


def test_sizing_risks_target_amount(cfg):
    # use a small risk % + no dd-scaling so the leverage/notional cap does NOT bind,
    # isolating the core "risk-to-stop == target" sizing math.
    cfg.risk.risk_per_trade_pct = 0.5
    cfg.risk.dd_risk_sensitivity = 0.0
    cfg.risk.atr_stop_mult = 1.5
    rm = RiskManager(cfg, 1000.0, NOW)
    plan = rm.size_position(1, 67000.0, 130.0, 1000.0)
    risk_to_stop = plan.qty * (plan.entry_ref - plan.stop)
    target = 1000.0 * 0.5 / 100.0
    assert abs(risk_to_stop - target) / target < 0.02


def test_sizing_respects_leverage_cap(cfg):
    rm = RiskManager(cfg, 1000.0, NOW)
    # tiny ATR -> huge raw size -> must be capped by max leverage
    plan = rm.size_position(1, 67000.0, 1.0, 1000.0)
    assert plan.notional <= 1000.0 * rm.max_leverage + 1


def test_rr_matches_config(cfg):
    rm = RiskManager(cfg, 1000.0, NOW)
    plan = rm.size_position(-1, 67000.0, 130.0, 1000.0)
    rr = (plan.entry_ref - plan.take_profit) / (plan.stop - plan.entry_ref)
    assert abs(rr - cfg.risk.reward_risk) < 0.05


def test_min_notional_rejects_tiny(cfg):
    # equity so small the risk-sized notional falls below the $10 exchange minimum
    rm = RiskManager(cfg, 2.0, NOW)
    plan = rm.size_position(1, 67000.0, 130.0, 2.0)
    assert plan is None


def test_nan_or_bad_atr_rejected(cfg):
    rm = RiskManager(cfg, 1000.0, NOW)
    assert rm.size_position(1, 67000.0, float("nan"), 1000.0) is None
    assert rm.size_position(1, 67000.0, float("inf"), 1000.0) is None
    assert rm.size_position(1, 67000.0, 0.0, 1000.0) is None
    assert rm.size_position(1, float("nan"), 130.0, 1000.0) is None


def test_notional_cap_is_pct_of_equity(cfg):
    cfg.risk.max_position_notional_pct = 200.0   # cap at 2x equity
    rm = RiskManager(cfg, 1000.0, NOW)
    plan = rm.size_position(1, 67000.0, 1.0, 1000.0)  # tiny ATR -> would be huge
    assert plan.notional <= 1000.0 * 2.0 + 1


def test_daily_drawdown_halt(cfg):
    rm = RiskManager(cfg, 1000.0, NOW)
    ok, _ = rm.can_open(NOW, 1000.0)
    assert ok
    dd = cfg.risk.daily_max_drawdown_pct
    equity = 1000.0 * (1 - dd / 100 - 0.001)
    ok, why = rm.can_open(NOW, equity)
    assert not ok and "drawdown" in why


def test_kill_switch(cfg):
    rm = RiskManager(cfg, 1000.0, NOW)
    rm.update_equity(1000.0)
    equity = 1000.0 * (1 - cfg.risk.kill_switch_drawdown_pct / 100 - 0.001)
    ok, why = rm.can_open(NOW, equity)
    assert not ok and rm.killed


def test_cooldown_after_losses(cfg):
    rm = RiskManager(cfg, 1000.0, NOW)
    for i in range(cfg.risk.cooldown_losses):
        rm.register_close(-5.0, NOW, 1000.0 - (i + 1) * 5)
    ok, why = rm.can_open(NOW, 980.0)
    assert not ok and "cooldown" in why
    # after cooldown elapses, allowed again
    later = NOW + timedelta(minutes=cfg.risk.cooldown_minutes + 1)
    ok2, _ = rm.can_open(later, 980.0)
    assert ok2


def test_max_trades_per_day(cfg):
    rm = RiskManager(cfg, 1000.0, NOW)
    for _ in range(cfg.risk.max_trades_per_day):
        rm.register_close(1.0, NOW, 1001.0)
    ok, why = rm.can_open(NOW, 1001.0)
    assert not ok and "max trades" in why
