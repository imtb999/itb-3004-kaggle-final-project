"""Step 5: draw the report figures from the saved results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from data import ROOT, load_raw

RES, FIG = ROOT / "results", ROOT / "results" / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLOR = {"Boosting": "#257de0", "MLP": "#f47230"}
MARKER = {"Boosting": "o", "MLP": "s"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def demand():
    df = load_raw()
    table = df.groupby(["yr", "mnth"])["cnt"].mean().unstack("yr")
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for year, label, color, marker in ((0, "2011", "#8a9a99", "o"),
                                       (1, "2012", "#1f6f6b", "s")):
        ax.plot(table.index, table[year], color=color, lw=2.5, marker=marker,
                ms=8, mec="white", mew=1.5)
        ax.annotate(label, (12, table[year].iloc[-1]), xytext=(10, 0),
                    textcoords="offset points", va="center", fontweight="bold")
    ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul",
                                 "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set(ylim=(0, 330), xlim=(0.7, 13), ylabel="Mean rentals per hour")
    ax.grid(axis="y", color=GRID, lw=0.8)
    save(fig, "demand.png")


def validation():
    table = pd.read_csv(RES / "validation.csv")
    runs = pd.read_csv(RES / "validation_runs.csv")
    names = {"MLP": "Neural network (MLP)", "Boosting": "Boosting",
             "Ridge": "Ridge regression"}
    best = table[table["family"] != "Baseline"].drop_duplicates("family")
    rows = [(names[f], f, s) for f, s in zip(best["family"], best["setting"])]
    rows += [("Last week's count", "Baseline", "last week"),
             ("Hourly mean", "Baseline", "hourly mean")]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for i, (_, family, setting) in enumerate(rows):
        picked = runs[(runs["family"] == family) & (runs["setting"] == setting)]
        per_window = picked.groupby("window")["MAE"].mean()
        color = "#b7c9c7" if family == "Baseline" else "#1f6f6b"
        ax.barh(i, per_window.mean(), height=0.55, color=color)
        ax.scatter(per_window, [i] * len(per_window), s=26, color=INK,
                   edgecolor="white", linewidth=0.8, zorder=3)
        ax.text(per_window.max() + 3, i, f"{per_window.mean():.1f}", va="center",
                fontweight="bold")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK)
    ax.invert_yaxis()
    ax.set(xlim=(0, 140), xlabel="Validation MAE, bikes")
    ax.grid(axis="x", color=GRID, lw=0.8)
    save(fig, "validation.png")


def noise():
    change = pd.read_csv(RES / "paper_change_percent.csv")
    order = {"+13 noise": 13, "+26 noise": 26, "+52 noise": 52}
    change = change[change["arm"].isin(order)].assign(k=lambda d: d["arm"].map(order))
    windows = [c for c in change.columns if "20" in c and c[:3].isalpha()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, share, title in zip(axes, (1.0, 0.25),
                                ("All training days", "25% of training days")):
        for family in COLOR:
            d = change[(change["family"] == family)
                       & (change["train_share"] == share)].sort_values("k")
            for w in windows:
                ax.scatter(d["k"], d[w], s=16, color=COLOR[family], alpha=0.35,
                           marker=MARKER[family], linewidths=0)
            ax.plot([0, *d["k"]], [0, *d["mean"]], color=COLOR[family], lw=2,
                    marker=MARKER[family], ms=8, mec="white", mew=1.5, label=family)
            # Adding 0.0 turns a rounded -0.0 into 0.0.
            last = round(d["mean"].iloc[-1], 1) + 0.0
            ax.annotate(f"{family}\n{last:+.1f}%",
                        (52, d["mean"].iloc[-1]), xytext=(12, 0),
                        textcoords="offset points", va="center", color=INK)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set(title=title, xlabel="Noise columns added to the 13 features",
               xticks=[0, 13, 26, 52], xlim=(-2, 66))
        ax.grid(axis="y", color=GRID, lw=0.8)
    axes[0].set_ylabel("Change in validation MAE, %")
    axes[0].legend(frameon=False, loc="upper left")
    fig.text(0.01, -0.04, "Large markers: mean of five windows. Small markers: single "
             "windows, each averaged over five seeds.", color=MUTED, fontsize=9.5)
    fig.tight_layout()
    save(fig, "noise.png")


def test_days():
    d = pd.read_csv(RES / "test_daily.csv", parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(10, 3.9))
    ax.plot(d["date"], d["actual"], color=COLOR["Boosting"], lw=2, label="Actual")
    ax.plot(d["date"], d["predicted"], color=COLOR["MLP"], lw=2, ls=(0, (4, 1.5)),
            label="Predicted (MLP)")
    ax.set_ylim(0, 420)
    for when, text, at in (("2012-10-30", "After Hurricane Sandy:\n11 hours recorded", 385),
                           ("2012-11-22", "Thanksgiving week", 385),
                           ("2012-12-25", "Christmas", 385)):
        x = pd.Timestamp(when)
        ax.axvline(x, color=MUTED, lw=0.8, ls=":")
        ax.annotate(text, (x, at), xytext=(-5, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=9.5, color=INK)
    ax.set_ylabel("Mean rentals per hour")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncols=2)
    save(fig, "test_days.png")


def groups():
    d = pd.read_csv(RES / "test_groups.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), width_ratios=[5, 3])
    for ax, name, title in ((axes[0], "Hour", "By hour of day"),
                            (axes[1], "Weather", "By weather")):
        g = d[d["grouping"] == name]
        if name == "Weather":
            g = g.set_index("group").loc[["clear", "mist/cloud", "light rain/snow"]].reset_index()
        share = g["MAE / mean rentals"] * 100
        ax.bar(range(len(g)), share, width=0.6, color=COLOR["MLP"])
        for i, (s, mae) in enumerate(zip(share, g["MAE"])):
            ax.text(i, s + 1, f"{s:.0f}%\nMAE {mae:.0f}", ha="center", fontsize=9.5)
        ax.set_xticks(range(len(g)), [f"{a}\nn={n}" for a, n in zip(g["group"], g["n"])])
        ax.set(title=title, ylim=(0, 58))
        ax.grid(axis="y", color=GRID, lw=0.8)
    axes[0].set_ylabel("MAE as % of mean rentals")
    fig.tight_layout()
    save(fig, "test_groups.png")


def ensemble():
    runs = pd.read_csv(RES / "ensemble_runs.csv")
    runs = runs[runs["train_share"] == 1]
    parts = pd.read_csv(RES / "ensemble_decomposition.csv")
    parts = parts[parts["train_share"] == 1]
    arms = ["one MLP", "5 MLPs", "5 MLPs + boosting"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), width_ratios=[5, 4])
    ax = axes[0]
    for i, arm in enumerate(arms):
        per_window = runs[runs["arm"] == arm].groupby("window")["MAE"].mean()
        ax.bar(i, per_window.mean(), width=0.55, color="#1f6f6b" if i == 2 else "#b7c9c7")
        ax.scatter([i] * len(per_window), per_window, s=26, color=INK,
                   edgecolor="white", linewidth=0.8, zorder=3)
        ax.text(i, per_window.max() + 1.5, f"{per_window.mean():.1f}", ha="center",
                fontweight="bold")
    ax.set_xticks(range(3), arms, color=INK)
    ax.set(title="Validation MAE (dots: single windows)", ylim=(0, 56), ylabel="Bikes")
    ax = axes[1]
    for i, row in enumerate(parts.itertuples()):
        error, ambiguity = row.MSE, row.ambiguity
        ax.bar(i, error, width=0.42, color="#1f6f6b")
        ax.bar(i, ambiguity, bottom=error + 25, width=0.42, color="#f47230")
        ax.text(i, error / 2, f"error left\n{error:,.0f}", ha="center", va="center",
                color="white", fontweight="bold")
        ax.text(i + 0.25, error + ambiguity / 2, f"removed by\ndisagreement\n{ambiguity:,.0f}",
                va="center", fontsize=9.5)
    ax.set_xticks(range(2), arms[1:], color=INK)
    ax.set(title="Mean squared error of the members, split", xlim=(-0.4, 1.85),
           ylim=(0, 4800))
    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=0.8)
    fig.tight_layout()
    save(fig, "ensemble.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    demand(), validation(), noise(), test_days(), groups(), ensemble()
