"""SCI Balance tab — wide editable grid + actual/forecast charts."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go

from src.filters import filter_by_date_range
from src.units import convert_volume_series, volume_label

BALANCE_PRODUCTS = ("Crude", "Gasoline", "Diesel", "Kerosene", "Naphtha")

# Desk line-item order per product (SCI column suffixes after the product prefix).
_PRODUCT_METRICS: dict[str, list[str]] = {
    "Crude": [
        "beginning stocks",
        "output",
        "import volume",
        "total supply",
        "export volume",
        "processing volume",
        "other consumption",
        "total demand",
        "ending stocks",
        "CDU capacity",
        "CDU operating rate",
    ],
    "Gasoline": [
        "beginning stocks",
        "output",
        "blending volume",
        "import volume",
        "total supply",
        "export volume",
        "downstream consumption",
        "total demand",
        "ending stocks",
        "yield",
    ],
    "Diesel": [
        "beginning stocks",
        "output",
        "import volume",
        "total supply",
        "export volume",
        "downstream consumption",
        "total demand",
        "ending stocks",
        "yield",
    ],
    "Kerosene": [
        "beginning stocks",
        "output",
        "import volume",
        "total supply",
        "export volume",
        "downstream consumption",
        "total demand",
        "ending stocks",
        "yield",
    ],
    "Naphtha": [
        "output",
        "import volume",
        "total supply",
        "export volume",
        "consumption from ethylene crackers",
        "consumption from reformers",
        "consumption from PX units",
        "total demand",
        "supply-demand balance",
        "yield",
    ],
}

# Drivers users may edit on forecast months; everything else is derived / locked.
_DRIVERS: dict[str, frozenset[str]] = {
    "Crude": frozenset(
        {
            "output",
            "import volume",
            "export volume",
            "processing volume",
            "other consumption",
            "CDU capacity",
            "CDU operating rate",
        }
    ),
    "Gasoline": frozenset(
        {
            "output",
            "blending volume",
            "import volume",
            "export volume",
            "downstream consumption",
        }
    ),
    "Diesel": frozenset(
        {"output", "import volume", "export volume", "downstream consumption"}
    ),
    "Kerosene": frozenset(
        {"output", "import volume", "export volume", "downstream consumption"}
    ),
    "Naphtha": frozenset(
        {
            "output",
            "import volume",
            "export volume",
            "consumption from ethylene crackers",
            "consumption from reformers",
            "consumption from PX units",
        }
    ),
}

_RATE_METRICS = frozenset({"CDU operating rate", "yield"})

_DEFAULT_CHART_METRICS: dict[str, list[str]] = {
    "Crude": ["processing volume", "import volume", "ending stocks"],
    "Gasoline": ["output", "downstream consumption", "ending stocks"],
    "Diesel": ["output", "downstream consumption", "ending stocks"],
    "Kerosene": ["output", "downstream consumption", "ending stocks"],
    "Naphtha": ["output", "total demand", "supply-demand balance"],
}

_PALETTE = [
    "#58a6ff",
    "#3fb950",
    "#f85149",
    "#e3b341",
    "#bc8cff",
    "#ffa657",
    "#79c0ff",
]


def product_metrics(product: str) -> list[str]:
    return list(_PRODUCT_METRICS.get(product, []))


def default_chart_metrics(product: str) -> list[str]:
    return list(_DEFAULT_CHART_METRICS.get(product, product_metrics(product)[:3]))


def is_driver(product: str, metric: str) -> bool:
    return metric in _DRIVERS.get(product, frozenset())


def is_rate_metric(metric: str) -> bool:
    return metric in _RATE_METRICS


def _monthly(balance_full: pd.DataFrame) -> pd.DataFrame:
    if balance_full.empty:
        return balance_full
    return balance_full[~balance_full["is_annual"]].copy()


def _product_frame(balance_full: pd.DataFrame, product: str) -> pd.DataFrame:
    sub = _monthly(balance_full)
    if sub.empty:
        return sub
    return sub[sub["product"] == product].copy()


def apply_overrides(
    balance_full: pd.DataFrame,
    overrides: dict[str, Any] | None,
) -> pd.DataFrame:
    """
    Apply session overrides keyed as '{product}|{metric}|{YYYY-MM}'.

    Only forecast driver cells should be written by the UI; derived metrics are
    recomputed afterward.
    """
    out = balance_full.copy()
    if out.empty or not overrides:
        return out

    for key, raw in overrides.items():
        try:
            product, metric, period = str(key).split("|", 2)
        except ValueError:
            continue
        val = pd.to_numeric(raw, errors="coerce")
        if pd.isna(val):
            continue
        # Match forecast rows by period_label (…E) or month_start for safety.
        mask = (
            (out["product"] == product)
            & (out["metric"] == metric)
            & (out["is_forecast"])
            & (~out["is_annual"])
            & (
                (out["period_label"] == period)
                | (out["month_start"].dt.strftime("%Y-%m") + "E" == period)
                | (out["month_start"].dt.strftime("%Y-%m") == period.replace("E", ""))
            )
        )
        if mask.any():
            out.loc[mask, "value"] = float(val)
    return out


def recompute_derived(balance_full: pd.DataFrame, product: str) -> pd.DataFrame:
    """
    Recompute totals / ending stocks / yields for one product after overrides.

    Beginning stocks for month t = prior ending (forecast chain from last actual).
    """
    out = balance_full.copy()
    if out.empty:
        return out

    sub = _product_frame(out, product)
    if sub.empty:
        return out

    months = sorted(sub["month_start"].dropna().unique())
    metrics = product_metrics(product)

    def get(month: pd.Timestamp, metric: str) -> float | None:
        rows = sub[
            (sub["month_start"] == month) & (sub["metric"] == metric)
        ]
        if rows.empty:
            return None
        # Prefer forecast label if both somehow exist — merge should prevent that.
        return float(rows["value"].iloc[-1])

    def set_val(month: pd.Timestamp, metric: str, value: float) -> None:
        mask = (
            (out["product"] == product)
            & (out["metric"] == metric)
            & (out["month_start"] == month)
            & (~out["is_annual"])
        )
        if mask.any():
            out.loc[mask, "value"] = float(value)

    prev_ending: float | None = None
    for month in months:
        is_fc = bool(
            sub.loc[sub["month_start"] == month, "is_forecast"].any()
        )
        # Carry beginning stocks forward on forecast months when we have a prior end.
        if (
            is_fc
            and prev_ending is not None
            and "beginning stocks" in metrics
        ):
            set_val(month, "beginning stocks", prev_ending)
            beg = prev_ending
        else:
            beg = get(month, "beginning stocks")

        if product == "Crude":
            output = get(month, "output") or 0.0
            imports = get(month, "import volume") or 0.0
            exports = get(month, "export volume") or 0.0
            processing = get(month, "processing volume") or 0.0
            other = get(month, "other consumption") or 0.0
            total_supply = output + imports
            total_demand = exports + processing + other
            set_val(month, "total supply", total_supply)
            set_val(month, "total demand", total_demand)
            if beg is not None:
                ending = beg + total_supply - total_demand
                set_val(month, "ending stocks", ending)
                prev_ending = ending
            capacity = get(month, "CDU capacity")
            if capacity and capacity != 0 and "CDU operating rate" in metrics:
                # Keep rate as driver if user edited it; else sync from processing/capacity.
                # Only auto-fill when rate missing.
                if get(month, "CDU operating rate") is None:
                    set_val(month, "CDU operating rate", processing / capacity)

        elif product in ("Gasoline", "Diesel", "Kerosene"):
            output = get(month, "output") or 0.0
            blending = get(month, "blending volume") or 0.0 if product == "Gasoline" else 0.0
            imports = get(month, "import volume") or 0.0
            exports = get(month, "export volume") or 0.0
            downstream = get(month, "downstream consumption") or 0.0
            total_supply = output + blending + imports
            total_demand = exports + downstream
            set_val(month, "total supply", total_supply)
            set_val(month, "total demand", total_demand)
            if beg is not None:
                ending = beg + total_supply - total_demand
                set_val(month, "ending stocks", ending)
                prev_ending = ending
            # Yield vs crude processing when available.
            crude_proc = out[
                (out["product"] == "Crude")
                & (out["metric"] == "processing volume")
                & (out["month_start"] == month)
                & (~out["is_annual"])
            ]
            if not crude_proc.empty and float(crude_proc["value"].iloc[-1]) != 0:
                set_val(
                    month,
                    "yield",
                    output / float(crude_proc["value"].iloc[-1]),
                )

        elif product == "Naphtha":
            output = get(month, "output") or 0.0
            imports = get(month, "import volume") or 0.0
            exports = get(month, "export volume") or 0.0
            eth = get(month, "consumption from ethylene crackers") or 0.0
            ref = get(month, "consumption from reformers") or 0.0
            px = get(month, "consumption from PX units") or 0.0
            total_supply = output + imports
            total_demand = exports + eth + ref + px
            set_val(month, "total supply", total_supply)
            set_val(month, "total demand", total_demand)
            set_val(month, "supply-demand balance", total_supply - total_demand)
            crude_proc = out[
                (out["product"] == "Crude")
                & (out["metric"] == "processing volume")
                & (out["month_start"] == month)
                & (~out["is_annual"])
            ]
            if not crude_proc.empty and float(crude_proc["value"].iloc[-1]) != 0:
                set_val(
                    month,
                    "yield",
                    output / float(crude_proc["value"].iloc[-1]),
                )

        # Refresh local sub view after writes for next beginning carry.
        sub = _product_frame(out, product)
        if "ending stocks" in metrics:
            prev_ending = get(month, "ending stocks")

    return out


def table_months(
    balance_full: pd.DataFrame,
    *,
    n_actual: int = 18,
) -> list[dict[str, Any]]:
    """Months shown in the editable wide grid: last N actuals + all forecasts."""
    monthly = _monthly(balance_full)
    if monthly.empty:
        return []
    actual = (
        monthly[~monthly["is_forecast"]][["month_start", "period_label", "is_forecast"]]
        .drop_duplicates("month_start")
        .sort_values("month_start")
    )
    forecast = (
        monthly[monthly["is_forecast"]][["month_start", "period_label", "is_forecast"]]
        .drop_duplicates("month_start")
        .sort_values("month_start")
    )
    if len(actual) > n_actual:
        actual = actual.iloc[-n_actual:]
    cols = pd.concat([actual, forecast], ignore_index=True)
    return [
        {
            "month_start": pd.Timestamp(r.month_start),
            "period_label": str(r.period_label),
            "is_forecast": bool(r.is_forecast),
            "col_id": str(r.period_label),
        }
        for r in cols.itertuples(index=False)
    ]


def build_wide_table(
    balance_full: pd.DataFrame,
    *,
    product: str,
    unit: str = "kt",
    overrides: dict[str, Any] | None = None,
    n_actual: int = 18,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Returns (columns, data, style_data_conditional) for Dash DataTable.

    Values are display units (kt or kb/d for volumes; rates as %).
    """
    worked = recompute_derived(apply_overrides(balance_full, overrides), product)
    months = table_months(worked, n_actual=n_actual)
    metrics = product_metrics(product)
    if not months or not metrics:
        return (
            [{"name": "Line item", "id": "metric"}],
            [],
            [],
        )

    columns = [{"name": "Line item", "id": "metric", "editable": False}]
    for m in months:
        columns.append(
            {
                "name": m["col_id"],
                "id": m["col_id"],
                "editable": bool(m["is_forecast"]),
                "type": "numeric",
            }
        )

    sub = _product_frame(worked, product)
    data: list[dict] = []
    for metric in metrics:
        row: dict[str, Any] = {
            "metric": metric,
            "_is_driver": is_driver(product, metric),
            "_is_rate": is_rate_metric(metric),
        }
        for m in months:
            cell = sub[
                (sub["month_start"] == m["month_start"]) & (sub["metric"] == metric)
            ]
            if cell.empty:
                row[m["col_id"]] = None
                continue
            val = float(cell["value"].iloc[-1])
            if is_rate_metric(metric):
                row[m["col_id"]] = round(val * 100.0, 2)
            elif unit == "kbd":
                # Convert a single-point series via monthly helper.
                series = convert_volume_series(
                    pd.Series([val]),
                    unit,
                    freq="monthly",
                    dates=pd.Series([m["month_start"]]),
                    product=product.lower().replace(" ", "_"),
                )
                row[m["col_id"]] = round(float(series.iloc[0]), 1)
            else:
                row[m["col_id"]] = round(val, 1)
        data.append(row)

    styles: list[dict] = []
    # Forecast columns — amber header/cell tint.
    for m in months:
        if m["is_forecast"]:
            styles.append(
                {
                    "if": {"column_id": m["col_id"]},
                    "backgroundColor": "#2a2418",
                    "color": "#e3b341",
                }
            )
    # Derived (non-driver) rows muted.
    styles.append(
        {
            "if": {"filter_query": "{_is_driver} = false"},
            "color": "#8b949e",
            "fontStyle": "italic",
        }
    )
    return columns, data, styles


def overrides_from_table_edit(
    *,
    product: str,
    metric: str,
    col_id: str,
    value: Any,
    unit: str,
    month_start: pd.Timestamp,
) -> dict[str, float]:
    """Convert a DataTable edit (display units) back to SCI storage units (kt / fraction)."""
    val = pd.to_numeric(value, errors="coerce")
    if pd.isna(val):
        return {}
    if is_rate_metric(metric):
        stored = float(val) / 100.0
    elif unit == "kbd":
        # Invert kb/d → kt for that calendar month (product bbl/mt).
        from src.units import BARRELS_PER_MT_BY_PRODUCT, DEFAULT_BARRELS_PER_MT

        days = int(pd.Timestamp(month_start).days_in_month)
        bbl = BARRELS_PER_MT_BY_PRODUCT.get(
            product.lower().replace(" ", "_"), DEFAULT_BARRELS_PER_MT
        )
        stored = float(val) * days / bbl
    else:
        stored = float(val)
    return {f"{product}|{metric}|{col_id}": stored}


def fig_balance_lines(
    balance_full: pd.DataFrame,
    *,
    product: str,
    metrics: list[str] | None,
    unit: str = "kt",
    date_range: str = "full",
    overrides: dict[str, Any] | None = None,
) -> go.Figure:
    """Multi-series chart; solid=actual, dashed=forecast."""
    worked = recompute_derived(apply_overrides(balance_full, overrides), product)
    sub = _product_frame(worked, product)
    picks = metrics or default_chart_metrics(product)
    if sub.empty or not picks:
        return go.Figure().update_layout(title="No balance data")

    fig = go.Figure()
    first_fc: pd.Timestamp | None = None
    fc_months = sub.loc[sub["is_forecast"], "month_start"]
    if not fc_months.empty:
        first_fc = pd.Timestamp(fc_months.min())

    for i, metric in enumerate(picks):
        series = sub[sub["metric"] == metric].sort_values("month_start")
        if series.empty:
            continue
        series = filter_by_date_range(series, "month_start", date_range)
        if series.empty:
            continue
        color = _PALETTE[i % len(_PALETTE)]
        y = series["value"].astype(float)
        if is_rate_metric(metric):
            y = y * 100.0
            ylab = "%"
        else:
            y = convert_volume_series(
                y,
                unit,
                freq="monthly",
                dates=series["month_start"],
                product=product.lower().replace(" ", "_"),
            )
            ylab = volume_label(unit)

        # Split actual / forecast for distinct dash styles.
        act = series[~series["is_forecast"]]
        fc = series[series["is_forecast"]]
        if not act.empty:
            y_act = y.loc[act.index] if hasattr(y, "loc") else y[~series["is_forecast"].values]
            # Align by recompute from act values for cleanliness.
            y_act = act["value"].astype(float)
            if is_rate_metric(metric):
                y_act = y_act * 100.0
            else:
                y_act = convert_volume_series(
                    y_act,
                    unit,
                    freq="monthly",
                    dates=act["month_start"],
                    product=product.lower().replace(" ", "_"),
                )
            fig.add_trace(
                go.Scatter(
                    x=act["month_start"],
                    y=y_act,
                    name=f"{metric} (actual)",
                    mode="lines",
                    line=dict(color=color, width=2),
                    legendgroup=metric,
                    hovertemplate=f"{metric}<br>%{{x|%Y-%m}}<br>%{{y:.1f}} {ylab}<extra></extra>",
                )
            )
        if not fc.empty:
            y_fc = fc["value"].astype(float)
            if is_rate_metric(metric):
                y_fc = y_fc * 100.0
            else:
                y_fc = convert_volume_series(
                    y_fc,
                    unit,
                    freq="monthly",
                    dates=fc["month_start"],
                    product=product.lower().replace(" ", "_"),
                )
            # Connect from last actual point so the dash segment starts cleanly.
            x_fc = list(fc["month_start"])
            y_fc_list = list(y_fc)
            if not act.empty:
                x_fc = [act["month_start"].iloc[-1], *x_fc]
                last_y = float(
                    convert_volume_series(
                        act["value"].astype(float).iloc[-1:],
                        unit,
                        freq="monthly",
                        dates=act["month_start"].iloc[-1:],
                        product=product.lower().replace(" ", "_"),
                    ).iloc[0]
                    if not is_rate_metric(metric)
                    else act["value"].astype(float).iloc[-1] * 100.0
                )
                y_fc_list = [last_y, *y_fc_list]
            fig.add_trace(
                go.Scatter(
                    x=x_fc,
                    y=y_fc_list,
                    name=f"{metric} (forecast)",
                    mode="lines",
                    line=dict(color=color, width=2, dash="dash"),
                    legendgroup=metric,
                    hovertemplate=f"{metric}<br>%{{x|%Y-%m}}<br>%{{y:.1f}} {ylab}<extra></extra>",
                )
            )

    if first_fc is not None:
        # add_vline + annotation mishandles datetime x; use a plain shape.
        x0 = pd.Timestamp(first_fc)
        fig.add_shape(
            type="line",
            x0=x0,
            x1=x0,
            y0=0,
            y1=1,
            yref="paper",
            line=dict(width=1, dash="dot", color="#8b949e"),
        )
        fig.add_annotation(
            x=x0,
            y=1.02,
            yref="paper",
            text="Forecast →",
            showarrow=False,
            font=dict(size=11, color="#8b949e"),
            xanchor="left",
        )

    ylab = "%" if picks and all(is_rate_metric(m) for m in picks) else volume_label(unit)
    fig.update_layout(
        title=f"{product} balance — actual vs forecast ({ylab})",
        yaxis_title=ylab,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        height=480,
    )
    return fig
