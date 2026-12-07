from calendar import month_abbr, month_name
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")  # Save PNGs even when no display is available.
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import seaborn as sns


ROOT = Path(__file__).resolve().parent
CHARTS = ROOT / "charts"
CHARTS.mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "data" / "clean_sales.csv", parse_dates=["order_date"])
year = df["order_date"].dt.year.min()

sns.set_theme(
    style="whitegrid",
    rc={
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a7b2be",
        "axes.labelcolor": "#243347",
        "axes.titlecolor": "#17283f",
        "axes.titleweight": "bold",
        "grid.color": "#dde5ed",
        "xtick.color": "#243347",
        "ytick.color": "#243347",
    },
)
TEAL = "#087f83"
BLUE = "#3667a3"
LIGHT_BLUE = "#93aecb"
DARK_BLUE = "#17283f"


# Q1 | Revenue by region (Exercises 1 and 5)
# Which of the named sales regions generated the most net revenue?
# The required groupby omits orders with no recorded region. Those orders
# remain in the monthly, order-size, and product-category analyses.
by_region = df.groupby("region")["revenue"].sum().reset_index()
by_region = by_region.sort_values("revenue", ascending=False)
top_region = by_region.iloc[0]
average_region_revenue = by_region["revenue"].mean()
region_above_average = (top_region["revenue"] / average_region_revenue - 1) * 100

fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
# Seaborn inferred the category axis from the DataFrame. The Matplotlib
# version needed separate arrays for the region names and revenue amounts.
sns.barplot(
    data=by_region, x="region", y="revenue", order=by_region["region"],
    color=LIGHT_BLUE, saturation=1, errorbar=None, ax=ax,
)
bars = ax.containers[0]
bars[0].set_facecolor(TEAL)
ax.bar_label(bars, labels=[f"${value:,.0f}" for value in by_region["revenue"]],
             padding=5, color=DARK_BLUE, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
ax.set(title=f"Net revenue by region in {year}", xlabel="Sales region", ylabel="Net revenue ($)",
       ylim=(0, top_region["revenue"] * 1.14))
ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
ax.grid(False, axis="x")
fig.savefig(CHARTS / "q1_revenue_by_region.png", dpi=180)
plt.close(fig)
# South led the named regions with $575,322.98 in net revenue.
print(f"{top_region['region']} led the named regions with ${top_region['revenue']:,.2f} "
      f"in net revenue, {region_above_average:.1f}% above the regional average.")


# Q2 | Monthly revenue trend (Exercise 2)
# When did net revenue peak, and how high was it compared with an average month?
df["month"] = df["order_date"].dt.month
months = range(1, 13)
by_month = df.groupby("month")["revenue"].sum().reindex(months, fill_value=0)
peak_month = by_month.idxmax()
peak_revenue = by_month.loc[peak_month]
average_monthly_revenue = by_month.mean()
month_above_average = (peak_revenue / average_monthly_revenue - 1) * 100

fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
ax.plot(by_month.index, by_month, color=BLUE, marker="o", linewidth=2.2)
ax.axhline(average_monthly_revenue, color="#687687", linestyle="--", linewidth=1.2,
           label=f"Monthly average (${average_monthly_revenue:,.0f})")
ax.scatter(peak_month, peak_revenue, color=TEAL, edgecolor="white", s=90, zorder=4)
ax.annotate(f"{month_abbr[peak_month]}  ${peak_revenue:,.0f}", (peak_month, peak_revenue),
            xytext=(-1, 10), textcoords="offset points", ha="right",
            color=DARK_BLUE, fontweight="bold")
ax.set(title=f"Monthly net revenue in {year}", xlabel="Month", ylabel="Net revenue ($)",
       xlim=(0.6, 12.4), ylim=(by_month.min() * 0.86, peak_revenue * 1.12))
ax.set_xticks(months, [month_abbr[month] for month in months])
ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
ax.grid(False, axis="x")
ax.legend(loc="upper left", frameon=False)
fig.savefig(CHARTS / "q2_monthly_trend.png", dpi=180)
plt.close(fig)
# December peaked at $198,798.23, 31.2% above the 12-month average of $151,510.77.
print(f"{month_name[peak_month]} peaked at ${peak_revenue:,.2f}, "
      f"{month_above_average:.1f}% above the 12-month average of ${average_monthly_revenue:,.2f}.")


# Q3 | Order size distribution (Exercise 3)
# What does the distribution tell us about the size of a typical order?
order_revenue = df["revenue"]
median_order = order_revenue.median()
mean_order = order_revenue.mean()
mean_above_median = (mean_order / median_order - 1) * 100

fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
ax.hist(df["revenue"], bins=20, color=BLUE, edgecolor="white", linewidth=0.8)
ax.axvline(median_order, color=DARK_BLUE, linestyle="--", linewidth=2.1,
           label=f"Median ${median_order:,.2f}")
ax.axvline(mean_order, color="#b14f21", linestyle="-.", linewidth=2.1,
           label=f"Mean ${mean_order:,.2f}")
ax.set(title="Order values have a long right tail", xlabel="Net revenue per order ($)",
       ylabel="Number of orders")
ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
ax.grid(False, axis="x")
ax.set_axisbelow(True)
ax.legend(loc="upper right", frameon=False)
fig.savefig(CHARTS / "q3_order_distribution.png", dpi=180)
plt.close(fig)
print(f"Median order size: ${median_order:,.2f}")
print(f"Mean order size: ${mean_order:,.2f} ({mean_above_median:.1f}% above the median)")
# The distribution is right-skewed, so the median better represents a typical
# order because a relatively small number of large orders pull the mean upward.


# Q4 | Refund share by product category (Exercise 4)
# Which product categories should a manager review first for frequent refunds?
# Following Lab 14, negative net revenue is used as a refund indicator.
refunds = df.assign(is_refund=df["revenue"].lt(0))
by_category = refunds.groupby("product_category")["is_refund"].agg(
    refund_count="sum", order_count="size"
)
by_category["refund_pct"] = 100 * by_category["refund_count"] / by_category["order_count"]
by_category = by_category.sort_values("refund_pct", ascending=False)
overall_refund_pct = 100 * refunds["is_refund"].mean()
top_category = by_category.iloc[0]

# Sorted horizontal bars make rates easy to compare on one scale and leave
# room for full category names. The labels show how many orders each rate uses.
fig, ax = plt.subplots(figsize=(8.5, 5.1), layout="constrained")
bars = ax.barh(by_category.index, by_category["refund_pct"], color=LIGHT_BLUE)
bars[0].set_facecolor(TEAL)
labels = [f"{row.refund_pct:.2f}% ({row.refund_count:,}/{row.order_count:,})"
          for row in by_category.itertuples()]
ax.bar_label(bars, labels=labels, padding=6, color=DARK_BLUE,
             bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
ax.axvline(overall_refund_pct, color="#687687", linestyle="--", linewidth=1.2,
           label=f"All orders ({overall_refund_pct:.2f}%)")
ax.invert_yaxis()
ax.set(title="Share of orders with refunds by product category",
       xlabel="Orders with negative revenue (%)", ylabel="Product category",
       xlim=(0, top_category["refund_pct"] * 1.6))
ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}%"))
ax.grid(False, axis="y")
ax.set_axisbelow(True)
ax.legend(loc="lower right", frameon=False)
fig.savefig(CHARTS / "q4_custom.png", dpi=180)
plt.close(fig)
# Electronics had the highest observed refund share at 2.26% (13 of 575
# orders), compared with 1.82% overall. Review the reasons for those refunds.


# Exercise 6 | Total revenue and order count in a single aggregation
region_summary = df.groupby("region").agg(
    total_revenue=("revenue", "sum"),
    order_count=("order_id", "size"),
)
region_summary["average_order_value"] = region_summary["total_revenue"] / region_summary["order_count"]
print("\nRegional totals for orders with a recorded region")
print(region_summary.round(2).to_string())
# South had the most orders (1,457). North had the highest average order
# value ($423.03), even though South led in total revenue.


# Self-Assessment
# 1. In ten seconds, the charts should show South leading regional revenue,
#    December as the peak month, most order values concentrated near the low
#    end, and Electronics leading refund share. I added a label to December's
#    point and refund counts to Q4 so readers can see the key values directly.
# 2. South generated $575,322.98, 29.0% above the $445,923.71 average across
#    the four named regions. December brought in $198,798.23, 31.2% above the
#    $151,510.77 monthly average. Mean revenue per order was $388.99, 172.0%
#    above the $143.00 median, which shows how large orders affect the mean.
# 3. The most difficult part was explaining a typical order while keeping
#    refunds and large orders visible in the full distribution. For the
#    capstone, I would inspect the largest transactions before deciding what
#    they mean and report the median alongside the mean when the data is skewed.
