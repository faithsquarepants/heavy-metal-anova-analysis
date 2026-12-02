"""
Heavy Metal Contamination - Two-Way ANOVA Analysis
===================================================
Tests whether the concentration of each heavy metal differs between
Locations and Group Areas (and whether the two factors interact), then
writes a Word report, a CSV summary and (optionally) box plots.

Beyond the basic ANOVA table, for every metal it also:
  * reports effect sizes (partial eta squared),
  * checks the ANOVA assumptions (Shapiro-Wilk on residuals, Levene across cells),
  * runs Tukey HSD follow-up tests when a factor is significant,
  * corrects p-values for testing many metals at once (Holm),
  * only names a "highest group" in context of whether the difference is real.

Usage
-----
    python anova_analysis.py --input data/data.xlsx --output output/two_way_anova_results.docx
    python anova_analysis.py --input data/data.xlsx --log --plots
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")  # draw plots without needing a screen
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from docx import Document  # noqa: E402
from docx.shared import Inches  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.formula.api import ols  # noqa: E402
from statsmodels.stats.multicomp import pairwise_tukeyhsd  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

# ── Configuration ────────────────────────────────────────────────────────────

ELEMENT_PREFIX = "Average "
DEFAULT_ELEMENTS = [f"{ELEMENT_PREFIX}{s}" for s in
                    ("As", "Cd", "Co", "Cr", "Cu", "Fe", "Mn", "Ni", "Pb", "Zn")]

EFFECT_LABELS = {
    "C(Location)": "Location",
    "C(GroupArea)": "Group Area",
    "C(Location):C(GroupArea)": "Location × Group Area",
    "Residual": "Residual",
}
EFFECTS = ["Location", "Group Area", "Location × Group Area"]


# ── Data Loading ──────────────────────────────────────────────────────────────

def load_data(filepath: str, sheet_name: str = "Sheet1", header_row: int = 2):
    """
    Load the Excel dataset and find the metal columns.

    Returns (DataFrame, list_of_metal_columns).
    Text entries such as '<0.01' or 'ND' in a metal column are treated as
    missing and counted, so you can see how many there were.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Input file not found: {filepath}")

    df = pd.read_excel(filepath, sheet_name=sheet_name, header=header_row)
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in ("Location", "Group Area") if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s): {missing}. Found: {list(df.columns)}. "
            "Check --sheet and --header (zero-based row of the column names)."
        )

    metals = [c for c in df.columns if c.startswith(ELEMENT_PREFIX)]
    if not metals:
        metals = [c for c in DEFAULT_ELEMENTS if c in df.columns]
    if not metals:
        raise ValueError(f"No metal columns found (expected names like '{ELEMENT_PREFIX}Pb').")

    before = len(df)
    df = df.dropna(subset=["Location", "Group Area"]).copy()
    if len(df) < before:
        print(f"⚠  Dropped {before - len(df)} row(s) with no Location or Group Area")

    for col in metals:
        raw = df[col]
        df[col] = pd.to_numeric(raw, errors="coerce")
        text_entries = int((raw.notna() & df[col].isna()).sum())
        if text_entries:
            print(f"⚠  {col}: {text_entries} non-numeric entr(ies) (e.g. '<0.01', 'ND') treated as missing")

    df["Location"] = df["Location"].astype(str).str.strip()
    df["Group Area"] = df["Group Area"].astype(str).str.strip()
    print(f"✔  Loaded {len(df)} rows and {len(metals)} metals from '{filepath}'")
    return df, metals


# ── Statistics ────────────────────────────────────────────────────────────────

def effect_size_label(eta_sq: float) -> str:
    """Rule-of-thumb wording for partial eta squared."""
    if np.isnan(eta_sq):
        return ""
    if eta_sq < 0.01:
        return "negligible"
    if eta_sq < 0.06:
        return "small"
    if eta_sq < 0.14:
        return "medium"
    return "large"


def run_anova(df: pd.DataFrame, metal: str, log: bool = False) -> dict:
    """
    Fit the two-way ANOVA (Type II SS) for one metal and run the assumption checks.

    Returns a dict with the ANOVA table, the cleaned data, assumption p-values
    and any notes about things the reader should know.
    """
    notes: list[str] = []
    data = df[["Location", "Group Area", metal]].rename(
        columns={"Group Area": "GroupArea", metal: "y"}).dropna()

    if log:
        positive = data["y"] > 0
        if (~positive).any():
            notes.append(f"{int((~positive).sum())} zero/negative value(s) removed before log10")
        data = data[positive].copy()
        data["y"] = np.log10(data["y"])

    if data["Location"].nunique() < 2 or data["GroupArea"].nunique() < 2:
        raise ValueError(f"{metal}: need at least 2 Locations and 2 Group Areas with data")

    counts = data.groupby(["Location", "GroupArea"]).size()
    full_grid = len(counts) == data["Location"].nunique() * data["GroupArea"].nunique()
    if full_grid and counts.min() >= 2:
        formula = "y ~ C(Location) + C(GroupArea) + C(Location):C(GroupArea)"
    else:
        formula = "y ~ C(Location) + C(GroupArea)"
        notes.append("Some Location × Group Area combinations have fewer than 2 "
                     "measurements, so the interaction could not be tested "
                     "(additive model used)")

    model = ols(formula, data=data).fit()
    table = sm.stats.anova_lm(model, typ=2)
    table.index = [EFFECT_LABELS.get(i, i) for i in table.index]
    ss_resid = table.loc["Residual", "sum_sq"]
    table["partial_eta_sq"] = table["sum_sq"] / (table["sum_sq"] + ss_resid)
    table.loc["Residual", "partial_eta_sq"] = np.nan

    resid = model.resid
    shapiro_p = stats.shapiro(resid)[1] if 3 <= len(resid) <= 5000 else np.nan
    groups = [g["y"].values for _, g in data.groupby(["Location", "GroupArea"]) if len(g) >= 2]
    levene_p = stats.levene(*groups, center="median")[1] if len(groups) >= 2 else np.nan

    return {"metal": metal, "table": table, "data": data, "n": len(data), "notes": notes,
            "shapiro_p": shapiro_p, "levene_p": levene_p, "log": log}


def tukey_follow_up(data: pd.DataFrame, factor: str, alpha: float) -> pd.DataFrame:
    """Pairs of levels that differ significantly for one factor (Tukey HSD)."""
    column = "GroupArea" if factor == "Group Area" else "Location"
    res = pairwise_tukeyhsd(data["y"], data[column], alpha=alpha)
    rows = res._results_table.data
    out = pd.DataFrame(rows[1:], columns=rows[0])
    out["reject"] = out["reject"].astype(bool)
    return out[out["reject"]].reset_index(drop=True)


def add_holm_correction(results: list[dict]) -> None:
    """Holm-adjusted p-values across all metals, separately for each effect."""
    for effect in EFFECTS:
        idx = [i for i, r in enumerate(results)
               if effect in r["table"].index and not np.isnan(r["table"].loc[effect, "PR(>F)"])]
        if not idx:
            continue
        pvals = [results[i]["table"].loc[effect, "PR(>F)"] for i in idx]
        adjusted = multipletests(pvals, method="holm")[1]
        for i, adj in zip(idx, adjusted):
            results[i]["table"].loc[effect, "p_holm"] = adj


def summarise(results: list[dict], alpha: float) -> pd.DataFrame:
    """One tidy row per metal × effect."""
    rows = []
    for r in results:
        for effect in EFFECTS:
            if effect not in r["table"].index:
                continue
            t = r["table"].loc[effect]
            rows.append({
                "Metal": r["metal"].replace(ELEMENT_PREFIX, ""), "Effect": effect,
                "df": t["df"], "Sum Sq": t["sum_sq"], "F": t["F"], "p": t["PR(>F)"],
                "p (Holm, across metals)": t.get("p_holm", np.nan),
                "Partial eta sq": t["partial_eta_sq"],
                "Effect size": effect_size_label(t["partial_eta_sq"]),
                "Significant": bool(t["PR(>F)"] < alpha),
                "n": r["n"], "Shapiro p (residuals)": r["shapiro_p"],
                "Levene p (equal variances)": r["levene_p"],
                "Log10 transform": r["log"],
            })
    return pd.DataFrame(rows)


# ── Plots ─────────────────────────────────────────────────────────────────────

def make_boxplot(result: dict, plots_dir: str) -> str:
    """Box plot of one metal by Group Area (and Location). Returns the PNG path."""
    os.makedirs(plots_dir, exist_ok=True)
    data = result["data"]
    name = result["metal"].replace(ELEMENT_PREFIX, "")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data.boxplot(column="y", by=["GroupArea", "Location"], ax=ax, rot=45, grid=False)
    fig.suptitle("")
    ax.set_title(f"{name} by Group Area and Location")
    ax.set_xlabel("Group Area, Location")
    ax.set_ylabel(f"{'log10 ' if result['log'] else ''}concentration")
    fig.tight_layout()
    path = os.path.join(plots_dir, f"boxplot_{name}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ── Word Report ───────────────────────────────────────────────────────────────

def fmt_p(p) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "–"
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def p_text(p) -> str:
    """'p < 0.0001' or 'p = 0.2687' for use inside sentences."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "p = n/a"
    return "p < 0.0001" if p < 0.0001 else f"p = {p:.4f}"


def fmt_num(value, digits=4) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return f"{value:.{digits}f}"


def _bold_header(table):
    for cell in table.rows[0].cells:
        for run in cell.paragraphs[0].runs:
            run.bold = True


def build_word_table(doc: Document, anova_table: pd.DataFrame):
    """ANOVA table with effect sizes."""
    columns = ["Source", "Sum Sq", "df", "F", "p-value", "Partial η²"]
    table = doc.add_table(rows=1, cols=len(columns))
    table.style = "Table Grid"
    for i, name in enumerate(columns):
        table.rows[0].cells[i].text = name
    _bold_header(table)
    for effect, row in anova_table.iterrows():
        cells = table.add_row().cells
        cells[0].text = str(effect)
        cells[1].text = fmt_num(row["sum_sq"])
        cells[2].text = f"{row['df']:.0f}"
        cells[3].text = fmt_num(row["F"], 3)
        cells[4].text = fmt_p(row["PR(>F)"])
        cells[5].text = fmt_num(row["partial_eta_sq"], 3)


def build_summary_table(doc: Document, results: list[dict], alpha: float):
    """One row per metal: p-values for the three effects and an assumptions flag."""
    columns = ["Metal", "Location", "Group Area", "Interaction", "Assumptions"]
    table = doc.add_table(rows=1, cols=len(columns))
    table.style = "Table Grid"
    for i, name in enumerate(columns):
        table.rows[0].cells[i].text = name
    _bold_header(table)
    for r in results:
        cells = table.add_row().cells
        cells[0].text = r["metal"].replace(ELEMENT_PREFIX, "")
        for j, effect in enumerate(EFFECTS, start=1):
            if effect not in r["table"].index:
                cells[j].text = "n/a"
                continue
            p = r["table"].loc[effect, "PR(>F)"]
            adj = r["table"].loc[effect].get("p_holm", np.nan)
            mark = ("*" if p < alpha else "") + ("†" if adj < alpha else "")
            cells[j].text = f"{fmt_p(p)}{mark}"
        failed = [n for n, p in (("normality", r["shapiro_p"]), ("equal variances", r["levene_p"]))
                  if not np.isnan(p) and p < alpha]
        cells[4].text = "OK" if not failed else "Check: " + ", ".join(failed)


def interpretation(result: dict, alpha: float) -> list[str]:
    """Plain-language sentences for one metal."""
    lines = []
    for effect in EFFECTS:
        if effect not in result["table"].index:
            continue
        t = result["table"].loc[effect]
        size = effect_size_label(t["partial_eta_sq"])
        if t["PR(>F)"] < alpha:
            lines.append(f"{effect}: significant difference ({p_text(t['PR(>F)'])}, "
                         f"{size} effect, partial η² = {t['partial_eta_sq']:.3f}).")
        else:
            lines.append(f"{effect}: no significant difference ({p_text(t['PR(>F)'])}).")
    return lines


def generate_report(results: list[dict], df: pd.DataFrame, output_path: str, alpha: float,
                    log: bool, plots: dict[str, str] | None = None):
    """Write the Word report."""
    doc = Document()
    doc.add_heading("Two-Way ANOVA Results – Heavy Metal Concentrations", level=1)
    doc.add_paragraph(
        f"Two-way ANOVA (Type II sums of squares) for {len(results)} metals across Location "
        f"and Group Area, with up to {max(r['n'] for r in results)} measurements per metal. "
        f"Significance level α = {alpha}. "
        + ("Concentrations were log10-transformed before analysis. " if log else "")
        + "Effect size is partial η² (about 0.01 small, 0.06 medium, 0.14 large)."
    )

    doc.add_heading("Summary of p-values", level=2)
    build_summary_table(doc, results, alpha)
    doc.add_paragraph(
        f"* p < {alpha}.  † still significant after Holm correction for testing "
        f"{len(results)} metals.  “Check” means an ANOVA assumption looks violated for that "
        "metal, so treat its p-values with caution (a log10 transform with --log often helps)."
    )

    for r in results:
        name = r["metal"].replace(ELEMENT_PREFIX, "")
        print(f"   Writing report section for {name} …")
        doc.add_heading(name, level=2)
        build_word_table(doc, r["table"])

        for line in interpretation(r, alpha):
            doc.add_paragraph(line, style="List Bullet")

        interaction_sig = ("Location × Group Area" in r["table"].index and
                           r["table"].loc["Location × Group Area", "PR(>F)"] < alpha)
        for factor in ("Group Area", "Location"):
            if r["table"].loc[factor, "PR(>F)"] < alpha:
                pairs = tukey_follow_up(r["data"], factor, alpha)
                column = "GroupArea" if factor == "Group Area" else "Location"
                means = r["data"].groupby(column)["y"].mean()
                top = means.idxmax()
                text = f"Highest mean {factor}: {top} ({means.max():.4f}). "
                if len(pairs):
                    listed = "; ".join(f"{a} vs {b} (adjusted {p_text(p)})"
                                       for a, b, p in zip(pairs["group1"], pairs["group2"], pairs["p-adj"]))
                    text += f"Pairs that differ (Tukey HSD): {listed}."
                else:
                    text += "No individual pair differed significantly after Tukey HSD."
                if interaction_sig:
                    text += " The interaction is significant, so main effects depend on the other factor."
                doc.add_paragraph(text)
            else:
                means = r["data"].groupby("GroupArea" if factor == "Group Area" else "Location")["y"].mean()
                doc.add_paragraph(
                    f"{factor} means ranged from {means.min():.4f} to {means.max():.4f}, but the "
                    "differences are not statistically significant, so no group is called highest.")

        checks = (f"Assumption checks: Shapiro-Wilk on residuals {p_text(r['shapiro_p'])}; "
                  f"Levene (equal variances) {p_text(r['levene_p'])}.")
        doc.add_paragraph(checks)
        for note in r["notes"]:
            doc.add_paragraph(f"Note: {note}.")
        if plots and r["metal"] in plots:
            doc.add_picture(plots[r["metal"]], width=Inches(6))
        doc.add_paragraph("")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    doc.save(output_path)
    print(f"✔  Report saved → {output_path}")


# ── CLI Entry Point ───────────────────────────────────────────────────────────

def analyse(df: pd.DataFrame, metals: list[str], alpha: float = 0.05, log: bool = False):
    """Run the ANOVA for every metal. Returns (results, summary DataFrame)."""
    results = []
    for metal in metals:
        print(f"   Analysing {metal} …")
        try:
            results.append(run_anova(df, metal, log=log))
        except ValueError as err:
            print(f"⚠  Skipped: {err}")
    if not results:
        raise ValueError("No metal could be analysed.")
    add_holm_correction(results)
    return results, summarise(results, alpha)


def parse_args():
    p = argparse.ArgumentParser(description="Two-way ANOVA of heavy metal concentrations.")
    p.add_argument("--input", default="data/data.xlsx", help="Excel file (default: data/data.xlsx)")
    p.add_argument("--output", default="output/two_way_anova_results.docx",
                   help="Word report path (default: output/two_way_anova_results.docx)")
    p.add_argument("--sheet", default="Sheet1", help="Sheet name (default: Sheet1)")
    p.add_argument("--header", type=int, default=2,
                   help="Zero-based row holding the column names (default: 2 = Excel row 3)")
    p.add_argument("--alpha", type=float, default=0.05, help="Significance level (default: 0.05)")
    p.add_argument("--log", action="store_true",
                   help="log10-transform concentrations (helps skewed data)")
    p.add_argument("--plots", action="store_true", help="Add a box plot for each metal")
    p.add_argument("--metals", nargs="+", default=None,
                   help="Only analyse these metals, e.g. --metals Pb Cd")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    data, all_metals = load_data(args.input, sheet_name=args.sheet, header_row=args.header)

    chosen = all_metals
    if args.metals:
        wanted = {m if m.startswith(ELEMENT_PREFIX) else f"{ELEMENT_PREFIX}{m}" for m in args.metals}
        chosen = [m for m in all_metals if m in wanted]
        if not chosen:
            raise SystemExit(f"None of {sorted(wanted)} found. Available: {all_metals}")

    all_results, summary = analyse(data, chosen, alpha=args.alpha, log=args.log)

    plot_paths = None
    if args.plots:
        plots_dir = os.path.join(os.path.dirname(args.output) or ".", "plots")
        plot_paths = {r["metal"]: make_boxplot(r, plots_dir) for r in all_results}
        print(f"✔  Box plots saved → {plots_dir}")

    generate_report(all_results, data, args.output, args.alpha, args.log, plot_paths)

    csv_path = os.path.splitext(args.output)[0] + "_summary.csv"
    summary.to_csv(csv_path, index=False)
    print(f"✔  Summary table saved → {csv_path}")

    flagged = sum(1 for r in all_results
                  if (not np.isnan(r["shapiro_p"]) and r["shapiro_p"] < args.alpha))
    if flagged and not args.log:
        print(f"ℹ  {flagged} metal(s) fail the normality check; try again with --log.")
