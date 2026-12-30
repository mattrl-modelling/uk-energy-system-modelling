"""Module 1: Explore NESO data and compare two benchmarks.

Source: https://www.neso.energy/data-portal/day-ahead-half-hourly-demand-forecast-performance/day_ahead_half_hourly_demand_forecast_performance
Download its CSV as neso.csv next to this script. Run from that folder:
    python -m pip install pandas matplotlib
    python neso_pandas_starter.py
In Spyder you can work through the # %% cells one at a time.
This is an existing-forecast benchmark, not a new trained model.
"""

# %% 1. Load and explore the source
import pandas as pd

d, sp, actual, forecast, issued = (
    "Date", "Settlement_Period", "Demand_Outturn", "Demand_Forecast", "Publish_Datetime"
)
raw = pd.read_csv("neso.csv", usecols=[d, sp, actual, forecast, issued])
print(raw.head().to_string(index=False))
print(raw.dtypes)
print("Source rows:", len(raw))
raw[d] = pd.to_datetime(raw[d], utc=True, errors="raise").dt.normalize()
raw[issued] = pd.to_datetime(raw[issued], utc=True, errors="coerce")
for col in (sp, actual, forecast):
    raw[col] = pd.to_numeric(raw[col], errors="coerce").replace(
        [float("inf"), float("-inf")], float("nan")
    )

# %% 2. Select February plus the previous week
# In winter GMT, SP34–48 end from 17:00 to midnight inclusive.
calendar = pd.date_range("2026-01-25", "2026-02-28", tz="UTC", name=d)
rows = raw.loc[raw[d].isin(calendar) & raw[sp].isin(range(34, 49))].copy()
print(rows.head(), "\nEvening half-hours:", len(rows), "\nMissing:\n", rows.isna().sum())

# %% 3. Audit the data and calculate each day’s peak
# A missing or duplicated half-hour invalidates that date.
groups = rows.groupby(d)
audit = groups.agg(n=(sp, "size"), periods=(sp, "nunique"),
                   actuals=(actual, "count"), forecasts=(forecast, "count"),
                   stamps=(issued, "count"), stamp_kinds=(issued, "nunique"),
                   stamp=(issued, "min"))
complete = audit.n.eq(15) & audit.periods.eq(15)
start = audit.index - pd.Timedelta(hours=15)  # previous day 09:00 UTC
end = audit.index - pd.Timedelta(hours=14)    # previous day 10:00 UTC
issue_ok = (audit.stamps.eq(15) & audit.stamp_kinds.eq(1)
            & audit.stamp.ge(start) & audit.stamp.lt(end))
daily = pd.DataFrame({
    "Observed": groups[actual].max().where(complete & audit.actuals.eq(15)),
    "NESO day-ahead": groups[forecast].max().where(complete & audit.forecasts.eq(15) & issue_ok),
}).reindex(calendar)
# %% 4. Compare the forecasts fairly
# Yesterday evening would not be known at the prior-day morning cutoff.
# The full daily calendar above ensures exactly seven calendar days back.
daily["Prior week"] = daily["Observed"].shift(7)  # seven calendar days
targets = daily.loc[(daily.index.month == 2) & (daily.index.dayofweek < 5)]
matched = targets.dropna()
print(f"Scoreable days: {len(matched)}/{len(targets)}")
print("Excluded:", targets.index[targets.isna().any(axis=1)].strftime("%Y-%m-%d").tolist())
errors = matched[["NESO day-ahead", "Prior week"]].sub(matched["Observed"], axis=0)
if matched.empty:
    raise ValueError("No comparable weekdays found; check the source/audit.")
print(pd.DataFrame({"MAE_MW": errors.abs().mean(), "Bias_MW": errors.mean()}).round(1))
matched.to_csv("evening_peaks.csv", index_label="settlement_date", date_format="%Y-%m-%d")

# %% 5. Plot the first chart (requires matplotlib)
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

fig, ax = plt.subplots(figsize=(10.8, 5.8))
# Keep the full weekday index so missing scored days appear as gaps.
plot_data = targets.where(targets.notna().all(axis=1), axis=0)
for name, color, style in [
    ("Observed", "#172B42", "-"),
    ("NESO day-ahead", "#007D89", "--"),
    ("Prior week", "#BD5C24", ":"),
]:
    ax.plot(plot_data.index, plot_data[name] / 1000,
            marker="o", markersize=4, linewidth=2.0,
            linestyle=style, color=color, label=name)
ax.set_ylabel("Evening peak demand (GW)")
ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.grid(axis="y", alpha=0.23)
ax.spines[["top", "right"]].set_visible(False)
mae = errors.abs().mean()
fig.suptitle("GB winter weekday evening demand peaks", fontsize=16,
             x=0.09, ha="left", fontweight="bold")
ax.set_title(f"February 2026 | {len(matched)}/{len(targets)} comparable weekdays | Peak: 17:00–24:00 GMT",
             fontsize=10, loc="left", pad=12)
ax.legend(loc="upper right", frameon=False, ncol=3, fontsize=9)
fig.text(0.09, 0.06, f"MAE: NESO {mae['NESO day-ahead']:,.1f} MW | prior week {mae['Prior week']:,.1f} MW",
         fontsize=11, fontweight="bold")
fig.text(0.09, 0.025, "Source: NESO half-hourly demand forecast performance. Archived 09:00–10:00 previous-day issues; raw outturn.",
         fontsize=8, color="#455568")
fig.tight_layout(rect=(0.03, 0.10, 0.99, 0.9))
fig.savefig("evening_peaks.png", dpi=160, bbox_inches="tight")
plt.show()
