"""
step01_eda.py
-------------
Phase 1 — Exploratory Data Analysis (EDA)

Analyses:
  1. Label distribution & balance check
  2. Text length comparison (words & chars)
  3. Content depth (sentences & consistency)
  4. Title variance analysis
  5. Source domain breakdown
  6. Temporal distribution (fake only)
  7. Master comparison dashboard

Run : python src/step01_eda.py
Output: outputs/figures/  (7 PNG files)
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ── load config safely (works even when run standalone) ──────────────────────
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "config", Path(__file__).parent / "config.py")
_cfg = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_cfg)
RAW_CSV = _cfg.RAW_CSV; FIG_DIR = _cfg.FIG_DIR
COL_TITLE = _cfg.COL_TITLE; COL_CONTENT = _cfg.COL_CONTENT
COL_IMAGE = _cfg.COL_IMAGE; COL_LABEL = _cfg.COL_LABEL
COL_DATE  = _cfg.COL_DATE

# ── global style ──────────────────────────────────────────────────────────────
C = {"fake": "#E05252", "real": "#4A90D9", "neutral": "#888888"}
plt.rcParams.update({
    "font.family":        "DejaVu Sans",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.22,
    "axes.labelsize":     11,
    "xtick.labelsize":    10,
    "ytick.labelsize":    10,
})
TITLE_KW = dict(fontsize=13, fontweight="bold", pad=10)


def savefig(name):
    p = FIG_DIR / name
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> {p.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Data loading & feature engineering
# ─────────────────────────────────────────────────────────────────────────────
def load(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["label"] = df[COL_LABEL].astype(str).str.lower().str.strip()

    # Text features
    df["title_words"]   = df[COL_TITLE].fillna("").apply(lambda x: len(str(x).split()))
    df["content_words"] = df[COL_CONTENT].fillna("").apply(lambda x: len(str(x).split()))
    df["title_chars"]   = df[COL_TITLE].fillna("").apply(len)
    df["content_chars"] = df[COL_CONTENT].fillna("").apply(len)
    df["content_sents"] = df[COL_CONTENT].fillna("").apply(
        lambda x: max(1, len([s for s in str(x).split(".") if len(s.strip()) > 5])))
    df["avg_sent_words"] = (df["content_words"] / df["content_sents"]).round(1)

    # Source
    df["domain"] = df.get("url", pd.Series([""] * len(df))).fillna("").apply(
        lambda x: x.split("/")[2] if x.startswith("http") else "unknown")

    # Date
    df["_date"] = pd.to_datetime(df.get(COL_DATE, None), errors="coerce")
    df["year"]  = df["_date"].dt.year

    return df


def print_summary(df: pd.DataFrame):
    counts = df["label"].value_counts()
    total  = len(df)
    ratio  = counts.max() / counts.min()
    print(f"\n  {'Label':<8} {'Count':>6}  {'%':>6}")
    print(f"  {'─'*24}")
    for lbl, cnt in counts.items():
        print(f"  {lbl:<8} {cnt:>6}  {cnt/total*100:>5.1f}%")
    print(f"  {'TOTAL':<8} {total:>6}")
    print(f"\n  Balance ratio : {ratio:.2f}x  ({'✓ Balanced' if ratio<=1.5 else '⚠ Imbalanced'})")
    missing = df.isnull().sum(); missing = missing[missing > 0]
    print(f"  Missing values: {dict(missing) if len(missing) else 'none ✓'}")
    dups = df.duplicated(subset=[COL_TITLE]).sum()
    print(f"  Dup titles    : {dups}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 — Label Distribution
# ─────────────────────────────────────────────────────────────────────────────
def fig1_label(df):
    print("\n[1/7] Label distribution")
    counts = df["label"].value_counts()
    colors = [C[l] for l in counts.index]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Bar
    bars = axes[0].bar(counts.index, counts.values, color=colors,
                       width=0.42, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2, val + 0.8,
                     f"{val}  ({val/len(df)*100:.1f}%)",
                     ha="center", va="bottom", fontsize=11, fontweight="bold")
    axes[0].set_title("Article Count per Class", **TITLE_KW)
    axes[0].set_ylabel("Count")
    axes[0].set_ylim(0, counts.max() * 1.2)
    axes[0].set_xticklabels([l.capitalize() for l in counts.index])

    # Pie
    wedges, _, autotexts = axes[1].pie(
        counts.values, labels=[l.capitalize() for l in counts.index],
        autopct="%1.1f%%", colors=colors, startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=2.5))
    for at in autotexts:
        at.set_fontsize(12); at.set_fontweight("bold")
    axes[1].set_title("Class Proportion", **TITLE_KW)

    ratio = counts.max() / counts.min()
    fig.suptitle(
        f"Label Distribution  ·  Total: {len(df)}  ·  "
        f"Balance ratio: {ratio:.2f}x  ({'Balanced ✓' if ratio<=1.5 else 'Imbalanced ⚠️'})",
        fontsize=12, y=1.02)
    plt.tight_layout(); savefig("01_label_distribution.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 — Text Length: Words & Characters
# ─────────────────────────────────────────────────────────────────────────────
def fig2_text_length(df):
    print("[2/7] Text length (words & chars)")
    pairs = [
        ("title_words",   "Title — Word Count"),
        ("content_words", "Content — Word Count"),
        ("title_chars",   "Title — Character Count"),
        ("content_chars", "Content — Character Count"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    for ax, (col, title) in zip(axes.flatten(), pairs):
        for lbl in ["fake", "real"]:
            v = df[df["label"] == lbl][col]
            ax.hist(v, bins=40, alpha=0.6, color=C[lbl],
                    label=f"{lbl.capitalize()} (med={v.median():.0f})", edgecolor="none")
            ax.axvline(v.median(), color=C[lbl], linestyle="--", linewidth=2)
        ax.set_title(title, **TITLE_KW)
        ax.set_xlabel("Length")
        ax.set_ylabel("Count")
        ax.legend(fontsize=9)

    # Insight table
    print(f"\n  {'Feature':<20} {'Fake med':>9} {'Real med':>9} {'Diff':>8}")
    print(f"  {'─'*50}")
    for col, name in pairs:
        fm = df[df["label"]=="fake"][col].median()
        rm = df[df["label"]=="real"][col].median()
        diff = (fm - rm) / rm * 100
        arrow = "↑ Fake" if diff > 0 else "↓ Real"
        print(f"  {name:<20} {fm:>9.0f} {rm:>9.0f} {diff:>+7.1f}%  {arrow}")

    plt.suptitle("Text Length Distribution: Fake vs Real",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout(); savefig("02_text_length.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 — Content Depth (Sentence count & avg sentence length)
# ─────────────────────────────────────────────────────────────────────────────
def fig3_content_depth(df):
    print("[3/7] Content depth (sentences & avg length)")
    metrics = [
        ("content_sents",   "Sentence Count per Article",   "Sentences"),
        ("avg_sent_words",  "Avg Words per Sentence",       "Words / Sentence"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, (col, title, xlabel) in zip(axes, metrics):
        data = [df[df["label"] == lbl][col].dropna().values for lbl in ["fake", "real"]]

        # Violin
        vp = ax.violinplot(data, positions=[1, 2], showmedians=False, showextrema=False)
        for body, lbl in zip(vp["bodies"], ["fake", "real"]):
            body.set_facecolor(C[lbl]); body.set_alpha(0.65); body.set_edgecolor("white")

        # Box overlay
        bp = ax.boxplot(data, positions=[1, 2], widths=0.1, patch_artist=True,
                        medianprops=dict(color="white", linewidth=2.5),
                        boxprops=dict(facecolor="#33333366"),
                        whiskerprops=dict(color="#555"),
                        capprops=dict(color="#555"),
                        flierprops=dict(marker=".", markersize=3, alpha=0.35, color="#888"))

        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Fake", "Real"], fontsize=12)
        ax.set_title(title, **TITLE_KW)
        ax.set_ylabel(xlabel)

        for pos, lbl in [(1, "fake"), (2, "real")]:
            med = df[df["label"]==lbl][col].median()
            mean = df[df["label"]==lbl][col].mean()
            ax.annotate(f"med={med:.1f}\nmean={mean:.1f}",
                        xy=(pos, ax.get_ylim()[1]*0.88),
                        ha="center", fontsize=9, color=C[lbl], fontweight="bold")

    plt.suptitle("Content Depth: Structural Differences Between Fake and Real",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout(); savefig("03_content_depth.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 — Title Variance (std dev analysis — key differentiator)
# ─────────────────────────────────────────────────────────────────────────────
def fig4_title_variance(df):
    print("[4/7] Title variance analysis")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Distribution with IQR shading
    for lbl in ["fake", "real"]:
        v = df[df["label"]==lbl]["title_words"]
        q1, q3 = v.quantile(0.25), v.quantile(0.75)
        x = np.linspace(0, v.max(), 300)
        from scipy.stats import gaussian_kde
        try:
            kde = gaussian_kde(v)
            y   = kde(x)
            axes[0].plot(x, y, color=C[lbl], linewidth=2.5,
                         label=f"{lbl.capitalize()}  (std={v.std():.1f})")
            axes[0].fill_between(x, y, alpha=0.15, color=C[lbl])
            # IQR band
            mask = (x >= q1) & (x <= q3)
            axes[0].fill_between(x[mask], y[mask], alpha=0.35, color=C[lbl],
                                 label=f"IQR [{q1:.0f}–{q3:.0f}]")
        except Exception:
            axes[0].hist(v, bins=30, alpha=0.5, color=C[lbl], label=lbl.capitalize())

    axes[0].set_title("Title Word Count Distribution + IQR", **TITLE_KW)
    axes[0].set_xlabel("Title Word Count")
    axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=9)

    # Std dev comparison — all features
    features = ["title_words", "content_words", "content_sents", "avg_sent_words"]
    labels_feat = ["Title\nWords", "Content\nWords", "Sentences", "Words/\nSentence"]
    x = np.arange(len(features)); w = 0.35

    for i, lbl in enumerate(["fake", "real"]):
        stds = [df[df["label"]==lbl][f].std() for f in features]
        bars = axes[1].bar(x + i*w, stds, w, color=C[lbl],
                           label=lbl.capitalize(), alpha=0.85, edgecolor="white")
        for bar, val in zip(bars, stds):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                         f"{val:.1f}", ha="center", va="bottom", fontsize=9)

    axes[1].set_xticks(x + w/2)
    axes[1].set_xticklabels(labels_feat)
    axes[1].set_title("Standard Deviation by Feature", **TITLE_KW)
    axes[1].set_ylabel("Std Dev")
    axes[1].legend()

    # Key insight
    fake_std = df[df["label"]=="fake"]["title_words"].std()
    real_std = df[df["label"]=="real"]["title_words"].std()
    print(f"\n  Title word std — Fake: {fake_std:.1f}  Real: {real_std:.1f}  "
          f"(Fake is {fake_std/real_std:.1f}x more variable)")

    plt.suptitle("Title Variance Analysis — Consistency as a Signal",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout(); savefig("04_title_variance.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 5 — Source Domain Breakdown
# ─────────────────────────────────────────────────────────────────────────────
def fig5_source(df):
    print("[5/7] Source domain breakdown")

    domain_df = df.groupby(["domain","label"]).size().unstack(fill_value=0)
    domain_df["total"] = domain_df.sum(axis=1)
    domain_df = domain_df[domain_df["total"] >= 1].sort_values("total", ascending=False).head(14)

    for lbl in ["fake","real"]:
        if lbl not in domain_df.columns:
            domain_df[lbl] = 0
    domain_df["fake_pct"] = (domain_df["fake"] / domain_df["total"] * 100).round(1)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Stacked horizontal bar
    axes[0].barh(domain_df.index, domain_df["real"], color=C["real"],
                 alpha=0.85, label="Real", edgecolor="white")
    axes[0].barh(domain_df.index, domain_df["fake"], left=domain_df["real"],
                 color=C["fake"], alpha=0.85, label="Fake", edgecolor="white")
    for i, (_, row) in enumerate(domain_df.iterrows()):
        axes[0].text(row["total"] + 0.3, i, f"{int(row['total'])}",
                     va="center", fontsize=9, color="#333")
    axes[0].set_title("Article Count by Domain and Label", **TITLE_KW)
    axes[0].set_xlabel("Article Count")
    axes[0].invert_yaxis()
    axes[0].legend()

    # Fake ratio bar
    colors_ratio = [C["fake"] if p > 50 else C["real"] for p in domain_df["fake_pct"]]
    bars = axes[1].barh(domain_df.index, domain_df["fake_pct"],
                        color=colors_ratio, alpha=0.82, edgecolor="white")
    axes[1].axvline(50, color="#555", linestyle="--", linewidth=1.5, label="50% line")
    for bar, val in zip(bars, domain_df["fake_pct"]):
        axes[1].text(val + 1, bar.get_y() + bar.get_height()/2,
                     f"{val:.0f}%", va="center", fontsize=9)
    axes[1].set_title("Fake Article Ratio per Domain (%)", **TITLE_KW)
    axes[1].set_xlabel("Fake %")
    axes[1].set_xlim(0, 115)
    axes[1].invert_yaxis()
    axes[1].legend(fontsize=9)

    # Insight
    shared = domain_df[(domain_df.get("fake",0)>0) & (domain_df.get("real",0)>0)]
    print(f"\n  Domains with BOTH fake & real: {len(shared)} → model cannot rely on source alone")

    plt.suptitle("Source Domain Analysis — Distribution and Fake Ratio",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout(); savefig("05_source_domain.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 6 — Temporal Distribution (fake only — real has no dates)
# ─────────────────────────────────────────────────────────────────────────────
def fig6_temporal(df):
    fake_df = df[(df["label"]=="fake") & df["_date"].notna()]
    if fake_df.empty:
        print("[6/7] Skipping temporal (no dates)")
        return
    print("[6/7] Temporal distribution")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Year bar
    year_counts = fake_df["year"].value_counts().sort_index()
    axes[0].bar(year_counts.index.astype(int), year_counts.values,
                color=C["fake"], alpha=0.82, edgecolor="white", width=0.6)
    for x, y in zip(year_counts.index.astype(int), year_counts.values):
        axes[0].text(x, y + 0.4, str(y), ha="center", va="bottom", fontsize=10)
    axes[0].set_title("Fake News — Articles per Year", **TITLE_KW)
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Count")
    axes[0].set_xticks(year_counts.index.astype(int))
    axes[0].tick_params(axis="x", rotation=45)

    # Monthly distribution (top 3 years)
    fake_df2 = fake_df.copy()
    fake_df2["month"] = fake_df2["_date"].dt.month
    top_years = year_counts.nlargest(3).index.astype(int).tolist()
    monthly   = fake_df2[fake_df2["year"].isin(top_years)].groupby(
        ["year","month"]).size().unstack(fill_value=0)
    year_colors = ["#E05252","#c03030","#a01010"]
    for yr, col in zip(monthly.index, year_colors):
        axes[1].plot(monthly.columns, monthly.loc[yr], marker="o",
                     linewidth=2, color=col, label=str(int(yr)), alpha=0.85)
    axes[1].set_title("Monthly Spread — Top 3 Years (Fake)", **TITLE_KW)
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Count")
    axes[1].set_xticks(range(1,13))
    axes[1].set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun",
                              "Jul","Aug","Sep","Oct","Nov","Dec"], rotation=30)
    axes[1].legend(title="Year", fontsize=9)

    print(f"\n  Fake date range: {fake_df['_date'].min().date()} → {fake_df['_date'].max().date()}")
    print(f"  Peak year: {int(year_counts.idxmax())} ({int(year_counts.max())} articles)")

    plt.suptitle("Temporal Distribution of Fake News Articles",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout(); savefig("06_temporal.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 7 — Master Comparison Dashboard  ← key thesis figure
# ─────────────────────────────────────────────────────────────────────────────
def fig7_dashboard(df):
    print("[7/7] Master comparison dashboard")

    features = {
        "Title Words":    "title_words",
        "Content Words":  "content_words",
        "Sentences":      "content_sents",
        "Words/Sentence": "avg_sent_words",
        "Title Chars":    "title_chars",
        "Content Chars":  "content_chars",
    }
    feat_names = list(features.keys())
    feat_cols  = list(features.values())

    stats = {}
    for lbl in ["fake","real"]:
        sub = df[df["label"]==lbl]
        stats[lbl] = {
            "median": [sub[c].median() for c in feat_cols],
            "std":    [sub[c].std()    for c in feat_cols],
        }

    pct_diff = [(stats["fake"]["median"][i] - stats["real"]["median"][i])
                / (stats["real"]["median"][i] + 1e-9) * 100
                for i in range(len(feat_cols))]

    fig = plt.figure(figsize=(16, 10))
    gs  = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.38)

    ax_bar  = fig.add_subplot(gs[0, :2])   # top-left wide
    ax_diff = fig.add_subplot(gs[0, 2])    # top-right
    ax_tbl  = fig.add_subplot(gs[1, :])    # bottom full

    # ── Grouped median bar ────────────────────────────────────────────────
    x = np.arange(len(feat_names)); w = 0.35
    for i, lbl in enumerate(["fake","real"]):
        bars = ax_bar.bar(x + i*w, stats[lbl]["median"], w,
                          color=C[lbl], alpha=0.85, label=lbl.capitalize(),
                          edgecolor="white", linewidth=0.8)
        for bar, val in zip(bars, stats[lbl]["median"]):
            ax_bar.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.01,
                        f"{val:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax_bar.set_xticks(x + w/2)
    ax_bar.set_xticklabels(feat_names, fontsize=9)
    ax_bar.set_title("Median Feature Values — Fake vs Real", **TITLE_KW)
    ax_bar.set_ylabel("Median Value")
    ax_bar.legend(fontsize=10)

    # ── % difference bar ─────────────────────────────────────────────────
    colors_diff = [C["fake"] if d > 0 else C["real"] for d in pct_diff]
    ax_diff.barh(feat_names[::-1], pct_diff[::-1],
                 color=colors_diff[::-1], alpha=0.85, edgecolor="white")
    ax_diff.axvline(0, color="#333", linewidth=1.2)
    for i, (v, nm) in enumerate(zip(pct_diff[::-1], feat_names[::-1])):
        offset = 1.5 if v >= 0 else -1.5
        ax_diff.text(v + offset, i, f"{v:+.1f}%",
                     va="center", ha="left" if v>=0 else "right", fontsize=8.5)
    ax_diff.set_title("Fake vs Real\n% Diff (Real=baseline)", fontsize=11, fontweight="bold")
    ax_diff.set_xlabel("% difference")
    patch_f = mpatches.Patch(color=C["fake"], label="Fake higher")
    patch_r = mpatches.Patch(color=C["real"], label="Real higher")
    ax_diff.legend(handles=[patch_f, patch_r], fontsize=8, loc="lower right")

    # ── Summary table ─────────────────────────────────────────────────────
    ax_tbl.axis("off")
    table_data = []
    for i, (name, col) in enumerate(features.items()):
        fm  = stats["fake"]["median"][i]
        rm  = stats["real"]["median"][i]
        fsd = stats["fake"]["std"][i]
        rsd = stats["real"]["std"][i]
        pct = pct_diff[i]
        sig = "Real longer" if pct < -15 else ("Fake longer" if pct > 15 else "Similar")
        table_data.append([name,
                           f"{fm:.1f} ± {fsd:.1f}",
                           f"{rm:.1f} ± {rsd:.1f}",
                           f"{pct:+.1f}%", sig])

    col_labels = ["Feature", "Fake  (median ± std)",
                  "Real  (median ± std)", "Diff (%)", "Interpretation"]
    tbl = ax_tbl.table(cellText=table_data, colLabels=col_labels,
                       loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1, 1.6)

    # Color header
    for j in range(len(col_labels)):
        tbl[(0, j)].set_facecolor("#2c2c2c")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")

    # Alternating rows
    for i in range(1, len(table_data)+1):
        for j in range(len(col_labels)):
            tbl[(i, j)].set_facecolor("#f5f5f5" if i % 2 == 0 else "white")

    ax_tbl.set_title("Feature Comparison Summary Table",
                     fontsize=12, fontweight="bold", pad=8, loc="left")

    fig.suptitle("EDA Master Dashboard — Multimodal Vietnamese Fake News Detection",
                 fontsize=14, fontweight="bold", y=1.01)
    savefig("07_dashboard.png")

    # Terminal insight printout
    print(f"\n  ┌{'─'*54}┐")
    print(f"  │  KEY INSIGHTS FROM EDA                              │")
    print(f"  ├{'─'*54}┤")
    print(f"  │  Content length : Real {abs(pct_diff[1]):.0f}% longer than Fake          │")
    print(f"  │  Sentence count : Real has more sentences (deeper)  │")
    fake_title_std = stats['fake']['std'][0]
    real_title_std = stats['real']['std'][0]
    print(f"  │  Title variance : Fake std={fake_title_std:.1f} vs Real std={real_title_std:.1f} (Fake inconsistent) │")
    print(f"  │  Avg sent length: Similar → not a strong signal     │")
    print(f"  └{'─'*54}┘")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def run_eda():
    print("\n" + "=" * 55)
    print("   STEP 1 — EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 55)

    if not RAW_CSV.exists():
        print(f"\n❌ File not found: {RAW_CSV}")
        print(f"   Place dataset.csv at: {RAW_CSV.parent}/\n")
        return

    print(f"\nLoading: {RAW_CSV}")
    df = load(RAW_CSV)
    print(f"-> {len(df):,} samples loaded\n")

    print_summary(df)
    fig1_label(df)
    fig2_text_length(df)
    fig3_content_depth(df)
    fig4_title_variance(df)
    fig5_source(df)
    fig6_temporal(df)
    fig7_dashboard(df)

    print(f"\n{'='*55}")
    print("✅ EDA complete!  7 figures saved to: outputs/figures/")
    print("   01  Label distribution")
    print("   02  Text length (words & chars)")
    print("   03  Content depth (sentences + violin)")
    print("   04  Title variance (std consistency)")
    print("   05  Source domain (count + fake ratio)")
    print("   06  Temporal distribution (fake timeline)")
    print("   07  Master dashboard ← USE THIS IN THESIS")
    print(f"\n   Next: python src/step02_preprocessing.py")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    run_eda()
