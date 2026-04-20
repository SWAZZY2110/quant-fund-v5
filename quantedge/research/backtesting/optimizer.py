"""
Walk-forward optimizer — prevents overfitting.

Standard backtesting danger: you optimise parameters on ALL your data,
then discover those perfect parameters don't work on live data.

Walk-forward testing solves this by:
  1. Splitting data into consecutive windows
  2. Optimising on the IN-SAMPLE window
  3. Testing on the OUT-OF-SAMPLE window immediately after
  4. Repeating across the full dataset
  5. Combining only the out-of-sample results

This gives you honest performance — no look-ahead.
"""

import pandas as pd
import numpy as np
from itertools import product
from typing import Callable, Any
from research.backtesting.engine import Backtest


def grid_search(
    df: pd.DataFrame,
    strategy_class,
    param_grid: dict,
    metric: str = "sharpe",
    initial_capital: float = 10_000,
    ticker: str = "UNKNOWN",
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Brute-force grid search over parameter combinations.

    Args:
        df:              OHLCV DataFrame
        strategy_class:  Strategy class (not instance), e.g. MACrossover
        param_grid:      Dict of param -> list of values to test
                         e.g. {"fast": [20, 50], "slow": [100, 200]}
        metric:          Metric to optimise ("sharpe", "total_return_pct", "sortino")
        initial_capital: Starting capital
        ticker:          Ticker name for display
        verbose:         Print progress

    Returns:
        DataFrame of all results sorted by metric (best first)
    """
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combos = list(product(*values))

    results = []
    total = len(combos)

    for i, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        try:
            strategy = strategy_class(**params)
            bt = Backtest(df, strategy, initial_capital=initial_capital, ticker=ticker)
            r = bt.run()
            row = {**params, **r.metrics}
            results.append(row)
            if verbose:
                print(f"  [{i+1}/{total}] {params} → {metric}: {row[metric]:.3f}")
        except Exception as e:
            if verbose:
                print(f"  [{i+1}/{total}] {params} → ERROR: {e}")

    results_df = pd.DataFrame(results).sort_values(metric, ascending=False)
    return results_df


def walk_forward_test(
    df: pd.DataFrame,
    strategy_class,
    param_grid: dict,
    n_splits: int = 5,
    train_pct: float = 0.7,
    metric: str = "sharpe",
    initial_capital: float = 10_000,
    ticker: str = "UNKNOWN",
    verbose: bool = True,
) -> dict:
    """
    Walk-forward analysis — the honest way to backtest.

    Splits data into n_splits consecutive windows. Each window:
      - First train_pct% → grid search for best params
      - Last (1-train_pct)% → test those params out-of-sample

    Args:
        df:           OHLCV DataFrame
        strategy_class: Strategy class
        param_grid:   Parameter grid for optimisation
        n_splits:     Number of walk-forward windows
        train_pct:    Fraction of each window used for training
        metric:       Metric to optimise in training phase
        initial_capital: Starting capital per window

    Returns dict with:
        oos_results    - combined out-of-sample metrics
        window_results - per-window breakdown
        best_params    - best params found in each window
    """
    n = len(df)
    window_size = n // n_splits

    window_results = []
    all_oos_equity = []

    for i in range(n_splits):
        start_idx = i * window_size
        end_idx = start_idx + window_size if i < n_splits - 1 else n

        window_df = df.iloc[start_idx:end_idx]
        split_idx = int(len(window_df) * train_pct)
        train_df = window_df.iloc[:split_idx]
        oos_df   = window_df.iloc[split_idx:]

        if verbose:
            print(f"\n[Window {i+1}/{n_splits}] Train: {train_df.index[0].date()} → {train_df.index[-1].date()}")
            print(f"                   OOS:   {oos_df.index[0].date()} → {oos_df.index[-1].date()}")

        # Optimise on training data
        train_results = grid_search(
            train_df, strategy_class, param_grid,
            metric=metric, initial_capital=initial_capital,
            ticker=ticker, verbose=verbose,
        )

        if train_results.empty:
            continue

        best_row = train_results.iloc[0]
        best_params = {k: best_row[k] for k in param_grid.keys()}

        if verbose:
            print(f"  → Best params: {best_params} (train {metric}: {best_row[metric]:.3f})")

        # Test best params on OOS data
        if len(oos_df) < 30:
            print(f"  → Skipping window (OOS too small: {len(oos_df)} rows)")
            continue

        def _convert(k, v):
            if k == 'ma_type':
                return str(v)
            if k == 'rsi_max':
                return float(v)
            return int(v)

        strategy = strategy_class(**{k: _convert(k, v) for k, v in best_params.items()})
        bt = Backtest(oos_df, strategy, initial_capital=initial_capital, ticker=ticker)
        oos_result = bt.run()

        if verbose:
            print(f"  → OOS trades: {oos_result.metrics['total_trades']} | return: {oos_result.metrics['total_return_pct']}%")

        if oos_result.metrics["total_trades"] < 5:
            print("  → No trades in OOS window, skipping")
            if verbose:
                print(f"  → No trades in OOS window, skipping")
            continue
        window_results.append({
            "window": i + 1,
            "best_params": best_params,
            "train_metric": round(float(best_row[metric]), 3),
            "oos_sharpe": oos_result.metrics["sharpe"],
            "oos_return": oos_result.metrics["total_return_pct"],
            "oos_max_dd": oos_result.metrics["max_drawdown_pct"],
            "oos_trades": oos_result.metrics["total_trades"],
        })
        all_oos_equity.append(oos_result.equity_curve)

    summary = pd.DataFrame(window_results)

    if verbose and not summary.empty:
        print("\n[Walk-Forward Summary]")
        print(summary.to_string(index=False))
        avg_return = summary["oos_return"].mean()
        avg_sharpe = summary["oos_sharpe"].mean()
        print(f"\nAvg OOS Return: {avg_return:.2f}%  |  Avg OOS Sharpe: {avg_sharpe:.3f}")

    return {
        "window_results": summary,
        "oos_equity_curves": all_oos_equity,
        "avg_oos_return": float(summary["oos_return"].mean()) if not summary.empty else 0,
        "avg_oos_sharpe": float(summary["oos_sharpe"].mean()) if not summary.empty else 0,
    }
