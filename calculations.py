import numpy as np
import pandas as pd


# ============================================================
# PERIODS
# ============================================================

PERIODS = {
    "2w": 14,
    "1m": 30,
    "3m": 90,
    "6m": 180,
    "ytd": "YTD",
    "1y": 365,
}


# ============================================================
# PREPARE MULTI-ASSET RETURNS
# ============================================================

def prepare_multi_asset_returns(df, tickers):
    """
    Transforms multi-ticker OHLC/close data into a wide DataFrame of daily returns.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    data = df.copy()

    data["ticker"] = (
        data["ticker"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    clean_tickers = [
        str(t).strip().upper()
        for t in tickers
        if str(t).strip()
    ]

    data = data[data["ticker"].isin(clean_tickers)].copy()

    if data.empty:
        return pd.DataFrame()

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["close"] = pd.to_numeric(data["close"], errors="coerce")

    data = data.dropna(subset=["date", "close"])
    data = data.sort_values(["ticker", "date"])

    # Calculate close-to-close returns per ticker
    data["return"] = data.groupby("ticker")["close"].pct_change()

    returns = (
        data.pivot(index="date", columns="ticker", values="return")
        .sort_index()
    )

    return returns


# ============================================================
# STATISTICAL HELPERS (SINGLE PAIR)
# ============================================================

def pearson_correlation(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if len(x) < 2:
        return np.nan

    x_mean = np.mean(x)
    y_mean = np.mean(y)

    num = np.sum((x - x_mean) * (y - y_mean))
    den = np.sqrt(np.sum((x - x_mean) ** 2) * np.sum((y - y_mean) ** 2))

    if den == 0:
        return np.nan

    return float(num / den)


def sample_covariance(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if len(x) < 2:
        return np.nan

    return float(np.sum((x - np.mean(x)) * (y - np.mean(y))) / (len(x) - 1))


def sample_variance(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) < 2:
        return np.nan

    return float(np.sum((x - np.mean(x)) ** 2) / (len(x) - 1))


def calculate_beta(asset_returns, market_returns):
    covariance = sample_covariance(asset_returns, market_returns)
    market_variance = sample_variance(market_returns)

    if (
        not np.isfinite(covariance)
        or not np.isfinite(market_variance)
        or market_variance == 0
    ):
        return np.nan

    return float(covariance / market_variance)


def calculate_volatility(returns):
    returns = np.asarray(returns, dtype=float)
    returns = returns[np.isfinite(returns)]

    if len(returns) < 2:
        return np.nan

    return float(np.std(returns, ddof=1))


# ============================================================
# PERIOD SELECTION
# ============================================================

def select_period(returns, period):
    if returns.empty:
        raise ValueError("Нет данных для расчёта.")

    period = str(period or "1y").lower()

    if period not in PERIODS:
        raise ValueError(f"Неизвестный период: {period}")

    last_date = returns.index.max()

    if period == "ytd":
        start_date = pd.Timestamp(year=last_date.year, month=1, day=1)
    else:
        days = PERIODS[period]
        start_date = last_date - pd.Timedelta(days=days)

    period_returns = returns[returns.index >= start_date].copy()

    return period_returns, start_date, last_date


# ============================================================
# NORMALIZED METRICS
# ============================================================

def calculate_normalized_move(actual_move, beta):
    if not np.isfinite(actual_move) or not np.isfinite(beta) or beta == 0:
        return np.nan
    return float(actual_move / beta)


def calculate_normalized_difference(normalized_move, benchmark_move):
    if not np.isfinite(normalized_move) or not np.isfinite(benchmark_move):
        return np.nan
    return float(normalized_move - benchmark_move)


# ============================================================
# VECTORIZED GROUP & PORTFOLIO ANALYSIS (300+ TICKER OPTIMIZED)
# ============================================================

def calculate_groups_analysis(
    df,
    groups,
    benchmark=None,
    period="1y",
    reference=None,
    benchmark_move=0.01,
    asset_moves=None,
):
    if benchmark is None:
        benchmark = reference

    if benchmark is None:
        raise ValueError("Не указан Market Asset.")

    benchmark = str(benchmark).strip().upper()

    try:
        benchmark_move = float(benchmark_move)
    except (TypeError, ValueError):
        raise ValueError("Некорректное движение benchmark.")

    if not np.isfinite(benchmark_move):
        raise ValueError("Benchmark Move должен быть числом.")

    if asset_moves is None:
        asset_moves = {}

    cleaned_asset_moves = {}
    for ticker, move in asset_moves.items():
        ticker = str(ticker).strip().upper()
        try:
            move = float(move)
        except (TypeError, ValueError):
            continue
        if np.isfinite(move):
            cleaned_asset_moves[ticker] = move

    # Extract all unique tickers
    all_tickers = []
    for group_tickers in groups.values():
        for ticker in group_tickers:
            ticker = str(ticker).strip().upper()
            if ticker and ticker not in all_tickers:
                all_tickers.append(ticker)

    if benchmark not in all_tickers:
        all_tickers.append(benchmark)

    # 1. Prepare Returns Matrix
    returns = prepare_multi_asset_returns(df, all_tickers)
    if returns.empty:
        raise ValueError("Не удалось получить доходности активов.")

    available_symbols = list(returns.columns)
    if benchmark not in available_symbols:
        raise ValueError(f"Нет данных для Market Asset: {benchmark}")

    # 2. Slice for selected Period
    period_returns, start_date, last_date = select_period(returns, period)
    if period_returns.empty:
        raise ValueError("Нет данных за выбранный период.")

    symbols = [s for s in all_tickers if s in period_returns.columns]

    # 3. Vectorized Pearson Correlation Matrix
    corr_df = period_returns[symbols].corr(method="pearson")
    # Convert to standard dict with NaN -> None
    correlation = {}
    for col_a in symbols:
        correlation[col_a] = {}
        for col_b in symbols:
            val = corr_df.loc[col_a, col_b] if (col_a in corr_df.index and col_b in corr_df.columns) else np.nan
            correlation[col_a][col_b] = float(val) if np.isfinite(val) else None

    # 4. Vectorized Covariance & Beta Matrix
    cov_df = period_returns[symbols].cov(ddof=1)
    variances = np.diag(cov_df.values)
    
    # beta(i, j) = cov(i, j) / var(j)
    with np.errstate(divide="ignore", invalid="ignore"):
        var_col = variances[np.newaxis, :]
        beta_matrix_vals = np.where(var_col > 0, cov_df.values / var_col, np.nan)

    beta_df = pd.DataFrame(beta_matrix_vals, index=symbols, columns=symbols)
    # Ensure diagonal is 1.0 where valid
    for s in symbols:
        if s in beta_df.index:
            beta_df.loc[s, s] = 1.0

    beta = {}
    for col_a in symbols:
        beta[col_a] = {}
        for col_b in symbols:
            val = beta_df.loc[col_a, col_b] if (col_a in beta_df.index and col_b in beta_df.columns) else np.nan
            beta[col_a][col_b] = float(val) if np.isfinite(val) else None

    # 5. Benchmark Beta for each asset
    benchmark_beta = {}
    bm_series = beta_df[benchmark] if benchmark in beta_df.columns else pd.Series(index=symbols, dtype=float)

    for s in symbols:
        val = bm_series.get(s, np.nan)
        benchmark_beta[s] = float(val) if np.isfinite(val) else None

    # 6. Volatilities & Residual Volatilities (Vectorized)
    std_series = period_returns[symbols].std(ddof=1)

    # Benchmark returns series
    bm_returns = period_returns[benchmark].to_numpy(dtype=float)
    bm_valid_mask = np.isfinite(bm_returns)

    # 7. Expected Range & Metrics for each asset
    expected_range = {}

    for ticker in symbols:
        asset_returns = period_returns[ticker].to_numpy(dtype=float)
        joint_mask = np.isfinite(asset_returns) & bm_valid_mask
        observations = int(np.sum(joint_mask))

        if observations < 2:
            expected_range[ticker] = {
                "beta": None,
                "actual_move": None,
                "expected_stock_move": None,
                "expected_return": None,
                "difference": None,
                "normalized_move": None,
                "normalized_difference": None,
                "volatility": None,
                "residual_volatility": None,
                "benchmark_move": float(benchmark_move),
                "observations": observations,
            }
            continue

        b_val = 1.0 if ticker == benchmark else benchmark_beta.get(ticker)
        b_val_float = float(b_val) if (b_val is not None and np.isfinite(b_val)) else np.nan

        vol = float(std_series.get(ticker, np.nan))
        vol_float = vol if np.isfinite(vol) else None

        # Expected Move
        if np.isfinite(b_val_float):
            exp_move = benchmark_move * b_val_float
        else:
            exp_move = np.nan

        # Actual Move
        if ticker == benchmark:
            act_move = benchmark_move
        else:
            act_move = cleaned_asset_moves.get(ticker, np.nan)

        # Difference: Actual Move - Expected Move
        if np.isfinite(act_move) and np.isfinite(exp_move):
            diff = act_move - exp_move
        else:
            diff = np.nan

        # Normalized Move: act_move / beta
        if np.isfinite(act_move) and np.isfinite(b_val_float) and b_val_float != 0:
            norm_move = act_move / b_val_float
        else:
            norm_move = np.nan

        # Normalized Difference: Difference / Volatility (sigma units)
        if np.isfinite(diff) and vol_float is not None and np.isfinite(vol_float) and vol_float > 0:
            norm_diff = diff / vol_float
        else:
            norm_diff = np.nan

        # Residual Volatility: std(asset - beta * market)
        if np.isfinite(b_val_float) and observations >= 2:
            res = asset_returns[joint_mask] - (b_val_float * bm_returns[joint_mask])
            res_vol = float(np.std(res, ddof=1)) if len(res) >= 2 else None
        else:
            res_vol = None

        expected_range[ticker] = {
            "beta": b_val_float if np.isfinite(b_val_float) else None,
            "actual_move": float(act_move) if np.isfinite(act_move) else None,
            "expected_stock_move": float(exp_move) if np.isfinite(exp_move) else None,
            "expected_return": float(exp_move) if np.isfinite(exp_move) else None,
            "difference": float(diff) if np.isfinite(diff) else None,
            "normalized_move": float(norm_move) if np.isfinite(norm_move) else None,
            "normalized_difference": float(norm_diff) if np.isfinite(norm_diff) else None,
            "volatility": vol_float,
            "residual_volatility": res_vol if (res_vol is not None and np.isfinite(res_vol)) else None,
            "benchmark_move": float(benchmark_move),
            "observations": observations,
        }

    # 8. Group Summaries
    group_summary = {}
    for group_name, tickers in groups.items():
        betas = []
        correlations = []
        valid_assets = 0

        for t in tickers:
            t = str(t).strip().upper()
            if t not in symbols:
                continue
            valid_assets += 1
            b = benchmark_beta.get(t)
            c = correlation.get(t, {}).get(benchmark)

            if b is not None and np.isfinite(b):
                betas.append(b)
            if c is not None and np.isfinite(c):
                correlations.append(c)

        group_summary[group_name] = {
            "average_beta": float(np.mean(betas)) if betas else None,
            "average_correlation": float(np.mean(correlations)) if correlations else None,
            "assets": valid_assets,
            "total_configured": len(tickers),
        }

    return {
        "period": period,
        "period_start": period_returns.index.min().strftime("%Y-%m-%d"),
        "period_end": period_returns.index.max().strftime("%Y-%m-%d"),
        "correlation": correlation,
        "beta": beta,
        "benchmark_beta": benchmark_beta,
        "expected_range": expected_range,
        "group_summary": group_summary,
        "benchmark": benchmark,
        "benchmark_move": float(benchmark_move),
        "tickers": [t for t in symbols if t != benchmark],
        "all_symbols": symbols,
    }


# ============================================================
# COMPATIBILITY WRAPPER
# ============================================================

def calculate_all_periods(
    df,
    stock,
    benchmark,
    benchmark_move=0.01,
    asset_move=None,
):
    results = {}
    stock = str(stock).strip().upper()

    for period in PERIODS:
        try:
            analysis = calculate_groups_analysis(
                df,
                {"Analysis": [stock]},
                benchmark=benchmark,
                period=period,
                benchmark_move=benchmark_move,
                asset_moves={stock: asset_move} if asset_move is not None else {},
            )

            item = analysis["expected_range"].get(stock, {})
            results[period] = {
                "correlation": analysis["correlation"].get(stock, {}).get(str(benchmark).upper()),
                "beta": item.get("beta"),
                "actual_move": item.get("actual_move"),
                "expected_return": item.get("expected_return"),
                "expected_stock_move": item.get("expected_stock_move"),
                "difference": item.get("difference"),
                "normalized_move": item.get("normalized_move"),
                "normalized_difference": item.get("normalized_difference"),
                "volatility": item.get("volatility"),
                "benchmark_move": item.get("benchmark_move", benchmark_move),
                "observations": item.get("observations", 0),
                "start_date": analysis["period_start"],
                "end_date": analysis["period_end"],
            }
        except Exception as e:
            results[period] = None

    return results, pd.DataFrame()