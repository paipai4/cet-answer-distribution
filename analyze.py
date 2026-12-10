#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""四六级题库答案选项分布：多口径统计分析。

数据源：CET-Practice/_internal/seed/cet6.db（只读）。
输出：output/ 下的 CSV 表、PNG 图和 stats.json。
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.stats import chi2_contingency, chisquare, entropy

ROOT = Path(__file__).resolve().parent
DB = Path(os.environ.get(
    "CET_DB",
    ROOT.parent / "CET-Practice" / "_internal" / "seed" / "cet6.db",
))
OUT = ROOT / "output"
OUT.mkdir(parents=True, exist_ok=True)

LETTERS = list("ABCD")
LETTERS15 = list("ABCDEFGHIJKLMNO")
LETTERS18 = list("ABCDEFGHIJKLMNOPQR")
EXAMS = ["四级", "六级"]
EXAM_KEYS = {"四级": "cet4", "六级": "cet6"}
SECTIONS = ["listening", "reading1", "reading2"]
SECTION_LABELS = {
    "listening": "听力",
    "cloze": "选词填空",
    "matching": "段落匹配",
    "reading1": "阅读篇章1",
    "reading2": "阅读篇章2",
    "writing": "写作",
    "translation": "翻译",
}
SECTION_ORDER = {"listening": 0, "cloze": 1, "matching": 2, "reading1": 3, "reading2": 4}
EXAM_COLORS = {"四级": "#3B6FB6", "六级": "#D9773F"}
LETTER_COLORS = {"A": "#4E79A7", "B": "#59A14F", "C": "#F28E2B", "D": "#E15759"}
CMAP = LinearSegmentedColormap.from_list("answer_div", ["#3B6FB6", "#F7F7F5", "#C0392B"])

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "#FCFCFA",
    "axes.edgecolor": "#D9D9D4",
    "axes.grid": True,
    "grid.color": "#E8E8E2",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "font.size": 10,
})

RNG = np.random.default_rng(20261210)


# ----------------------------------------------------------------------------
# 基础工具
# ----------------------------------------------------------------------------
def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n, dtype=float)
    q[order] = np.clip(ranked, 0, 1)
    return q


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    phat = k / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def fmt_p(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def summary_row(g, caliber, group):
    n = len(g)
    cnt = g["answer"].value_counts().reindex(LETTERS, fill_value=0).astype(int)
    obs = cnt.values.astype(float)
    if n == 0:
        return None
    chi, p = chisquare(obs)
    shares = obs / n
    h = entropy(obs) / math.log(4)
    row = {
        "口径": caliber,
        "分组": group,
        "样本量N": n,
    }
    for i, letter in enumerate(LETTERS):
        row[f"{letter}数"] = int(obs[i])
    for i, letter in enumerate(LETTERS):
        row[f"{letter}占比%"] = round(shares[i] * 100, 2)
    row.update({
        "卡方": round(float(chi), 2),
        "p值": float(p),
        "Cramér_V": round(float(math.sqrt(chi / (n * 3))), 4),
        "归一化熵": round(float(h), 4),
        "最大偏离pp": round(float(np.max(np.abs(shares - 0.25)) * 100), 2),
        "B+C占比%": round(float((shares[1] + shares[2]) * 100), 2),
    })
    return row


def finalize_table(rows, path, fdr=True):
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    if fdr:
        mask = t["p值"].notna() & (t["分组"] != "合计")
        if mask.any():
            t.loc[mask, "FDR_q"] = bh_fdr(t.loc[mask, "p值"].values)
    # 列顺序
    front = ["口径", "分组", "样本量N"]
    rest = [c for c in t.columns if c not in front]
    t = t[front + rest]
    t.to_csv(path, index=False, encoding="utf-8-sig")
    return t


def savefig(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def heatmap(ax, mat, rows, cols, values=True, vmin=15, vmax=35, counts=None,
            title=None, cbar_label="占比（%）", fontsize=8.5):
    im = ax.imshow(mat, cmap=CMAP, norm=TwoSlopeNorm(vcenter=25, vmin=vmin, vmax=vmax),
                   aspect="auto")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isnan(val):
                continue
            text = f"{val:.1f}"
            if counts is not None:
                text += f"\n({counts[i, j]})"
            ax.text(j, i, text, ha="center", va="center", fontsize=fontsize,
                    color="white" if abs(val - 25) > 5.5 else "#333333")
    if title:
        ax.set_title(title, pad=8)
    return im


# ----------------------------------------------------------------------------
# 读取数据
# ----------------------------------------------------------------------------
def load_data():
    if not DB.exists():
        raise SystemExit(
            f"未找到题库数据库：{DB}\n"
            "请把 CET-Practice 解压到本目录的上一级，或设置环境变量 CET_DB 指向 seed/cet6.db。"
        )
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    papers = pd.read_sql_query(
        "SELECT id, paper_key, year, month, set_no, exam_type, import_version FROM papers", con)
    questions = pd.read_sql_query(
        "SELECT id, uid, paper_id, paper_key, section, section_order, q_no, q_index, "
        "qtype, group_key, stem, options_json, answer, status, flags_json FROM questions", con)
    materials = pd.read_sql_query(
        "SELECT paper_id, section, group_key, content_json, status FROM section_materials", con)
    con.close()
    return papers, questions, materials


def build_mcq(questions, papers):
    mcq = questions[(questions["qtype"] == "mcq") & questions["answer"].isin(LETTERS)].copy()
    p = papers.rename(columns={"id": "pid"})
    mcq = mcq.merge(p[["pid", "exam_type", "year", "month", "set_no"]],
                    left_on="paper_id", right_on="pid", suffixes=("", "_p"))
    mcq["exam"] = mcq["exam_type"].map({"cet4": "四级", "cet6": "六级"})
    mcq["section_label"] = mcq["section"].map(SECTION_LABELS)
    mcq["pos"] = mcq["q_index"] + 1
    mcq["set_label"] = mcq["set_no"].map(lambda x: f"第{int(x)}套")
    mcq["season"] = mcq["month"].map(lambda m: "6月" if m == 6 else ("12月" if m == 12 else "加考"))
    mcq["period"] = mcq["year"].map(lambda y: "2015–2019" if y <= 2019 else ("2020–2022" if y <= 2022 else "2023–2026"))
    mcq["section_order"] = mcq["section"].map(SECTION_ORDER)
    mcq = mcq.sort_values(["exam_type", "year", "month", "set_no", "section_order", "q_index"]).reset_index(drop=True)
    mcq["paper_section_n"] = mcq.groupby(["paper_key", "section"])["answer"].transform("size")
    return mcq


def listening_subtype(row):
    g = row["group_key"]
    if row["exam"] == "四级":
        return {"g1": "新闻报道", "g2": "新闻报道", "g3": "新闻报道",
                "g4": "长对话", "g5": "长对话",
                "g6": "听力篇章", "g7": "听力篇章", "g8": "听力篇章"}.get(g, "其他")
    return {"g1": "长对话", "g2": "长对话",
            "g3": "听力篇章", "g4": "听力篇章",
            "g5": "讲座/讲话", "g6": "讲座/讲话", "g7": "讲座/讲话"}.get(g, "其他")


# ----------------------------------------------------------------------------
# 图表
# ----------------------------------------------------------------------------
def fig_coverage(papers, counts, stats):
    years = sorted(papers["year"].unique())
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.38
    for i, exam in enumerate(EXAMS):
        vals = [((papers["exam_type"] == EXAM_KEYS[exam]) & (papers["year"] == y)).sum() for y in years]
        ax.bar(np.arange(len(years)) + (i - 0.5) * width, vals, width,
               label=exam, color=EXAM_COLORS[exam], edgecolor="white", linewidth=0.6)
    ax.set_xticks(range(len(years)), [str(y) for y in years])
    ax.set_ylabel("套数")
    ax.set_title("题库覆盖：各年份套数（截至 2026 年 6 月）", pad=12)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.set_ylim(0, max(6, ax.get_ylim()[1]))
    ax.text(0.99, 0.95, f"共 {len(papers)} 套 · {int(counts.sum())} 题",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color="#666666")
    return savefig(fig, "fig00_coverage.png")


def fig_overall(overall):
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    x = np.arange(4)
    width = 0.36
    for i, exam in enumerate(EXAMS):
        row = overall[overall["分组"] == exam].iloc[0]
        vals = [row[f"{l}占比%"] for l in LETTERS]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=f"{exam}（N={int(row['样本量N'])}）",
                      color=EXAM_COLORS[exam], edgecolor="white", linewidth=0.7)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center",
                    va="bottom", fontsize=9, color="#333333")
    ax.axhline(25, color="#777777", linestyle="--", linewidth=1.2, zorder=0, label="理论均匀 25%")
    ax.set_xticks(x, [f"选项 {l}" for l in LETTERS])
    ax.set_ylabel("占该级别客观题比例（%）")
    ax.set_ylim(20, 29)
    ax.set_title("口径一：四级 vs 六级，正确选项字母分布", pad=12)
    ax.legend(frameon=False, loc="upper right", ncol=1)
    q4 = overall[overall["分组"] == "四级"].iloc[0]
    q6 = overall[overall["分组"] == "六级"].iloc[0]
    ax.text(0.01, 0.03,
            f"均匀性检验：四级 χ²={q4['卡方']:.2f}, p={fmt_p(q4['p值'])}；"
            f"六级 χ²={q6['卡方']:.2f}, p={fmt_p(q6['p值'])}",
            transform=ax.transAxes, fontsize=8.5, color="#555555")
    return savefig(fig, "fig01_overall.png")


def fig_section(mcq, section_table):
    rows, mat, cnts, labels = [], [], [], []
    for exam in EXAMS:
        for sec in SECTIONS:
            g = mcq[(mcq["exam"] == exam) & (mcq["section"] == sec)]
            if g.empty:
                continue
            c = g["answer"].value_counts().reindex(LETTERS, fill_value=0).astype(int)
            mat.append((c.values / len(g) * 100))
            cnts.append(c.values)
            rows.append(f"{exam} · {SECTION_LABELS[sec]}")
            labels.append(f"N={len(g)}")
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    im = heatmap(ax, np.array(mat), rows, LETTERS, counts=np.array(cnts),
                 title="口径二：分级别 × 题型，正确选项分布", fontsize=9)
    ax.set_xlabel("正确选项")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cb.set_label("占比（%）")
    ax.text(1.01, -0.16, "颜色越红越高、越蓝越低；括号内为题数。", transform=ax.transAxes,
            fontsize=8.2, color="#666666", ha="right")
    return savefig(fig, "fig02_section.png")


def fig_year(mcq):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), sharey=True)
    for ax, exam in zip(axes, EXAMS):
        sub = mcq[mcq["exam"] == exam]
        years = sorted(sub["year"].unique())
        for letter in LETTERS:
            vals = []
            for y in years:
                n = (sub["year"] == y).sum()
                k = len(sub[(sub["year"] == y) & (sub["answer"] == letter)])
                vals.append(k / n * 100 if n else np.nan)
            ax.plot(years, vals, marker="o", markersize=4.5, linewidth=1.9,
                    color=LETTER_COLORS[letter], label=letter, alpha=0.95)
        ax.axhline(25, color="#888888", ls="--", lw=1)
        ax.set_title(f"{exam}：逐年分布（N={len(sub)}）", pad=10)
        ax.set_xlabel("年份")
        ax.set_ylim(14, 36)
        ax.set_yticks([15, 20, 25, 30, 35])
        ax.set_xticks(years, [str(y) for y in years], rotation=45)
        if exam == "四级":
            ax.set_ylabel("占比（%）")
        ax.legend(frameon=False, ncol=4, loc="upper center", fontsize=8.5)
        # 年份样本量
        for y in years:
            n = (sub["year"] == y).sum()
            ax.text(y, 14.6, str(n), ha="center", va="bottom", fontsize=7, color="#999999")
    fig.suptitle("口径三：逐年答案分布（年份 × 答案独立性检验均不显著）", y=1.02,
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    return savefig(fig, "fig03_year.png")


def fig_season_set(mcq):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7))
    # 考次：主考 6/12 月
    rows, mat, cnts = [], [], []
    for exam in EXAMS:
        for season in ["6月", "12月"]:
            g = mcq[(mcq["exam"] == exam) & (mcq["season"] == season)]
            c = g["answer"].value_counts().reindex(LETTERS, fill_value=0).astype(int)
            mat.append(c.values / len(g) * 100)
            cnts.append(c.values)
            rows.append(f"{exam} · {season}")
    im = heatmap(axes[0], np.array(mat), rows, LETTERS, counts=np.array(cnts),
                 title="考次口径：6 月 vs 12 月", fontsize=8.5)
    axes[0].set_xlabel("正确选项")
    # 套卷：仅阅读，避免六级第 3 套缺听力
    rows, mat, cnts = [], [], []
    rd = mcq[mcq["section"].isin(["reading1", "reading2"])]
    for exam in EXAMS:
        for s in [1, 2, 3]:
            g = rd[(rd["exam"] == exam) & (rd["set_no"] == s)]
            c = g["answer"].value_counts().reindex(LETTERS, fill_value=0).astype(int)
            mat.append(c.values / len(g) * 100)
            cnts.append(c.values)
            rows.append(f"{exam} · 第{s}套")
    im2 = heatmap(axes[1], np.array(mat), rows, LETTERS, counts=np.array(cnts),
                  title="套卷口径：第 1/2/3 套（仅阅读）", fontsize=8.5)
    axes[1].set_xlabel("正确选项")
    fig.colorbar(im2, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02, label="占比（%）")
    fig.suptitle("口径四、五：考次与套卷", y=1.03, fontsize=13, fontweight="bold")
    return savefig(fig, "fig04_season_set.png")


def fig_position(mcq):
    fig = plt.figure(figsize=(13.2, 5.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.9, 1.45], wspace=0.28)
    # 听力 5 题一块
    ax = fig.add_subplot(gs[0, 0])
    rows, mat, cnts = [], [], []
    for exam in EXAMS:
        for b in range(5):
            g = mcq[(mcq["exam"] == exam) & (mcq["section"] == "listening") &
                    (mcq["q_index"].between(b * 5, b * 5 + 4))]
            c = g["answer"].value_counts().reindex(LETTERS, fill_value=0).astype(int)
            mat.append(c.values / len(g) * 100)
            cnts.append(c.values)
            rows.append(f"{exam} 第{b*5+1}–{b*5+5}题")
    heatmap(ax, np.array(mat), rows, LETTERS, counts=np.array(cnts),
            title="听力：每 5 题一块（题位差异不显著）", fontsize=7.8, vmin=10, vmax=42)
    ax.set_xlabel("正确选项")
    ax.set_ylabel("听力题号段")

    # 阅读：四个 5×4 热力图
    subgs = gs[0, 1].subgridspec(2, 2, wspace=0.3, hspace=0.62)
    for idx, (exam, sec) in enumerate([("四级", "reading1"), ("四级", "reading2"),
                                       ("六级", "reading1"), ("六级", "reading2")]):
        ax = fig.add_subplot(subgs[idx // 2, idx % 2])
        sub = mcq[(mcq["exam"] == exam) & (mcq["section"] == sec)]
        mat, cnts = [], []
        for pos in range(1, 6):
            c = sub[sub["pos"] == pos]["answer"].value_counts().reindex(LETTERS, fill_value=0).astype(int)
            mat.append(c.values / len(sub[sub["pos"] == pos]) * 100)
            cnts.append(c.values)
        tab = np.array(cnts)
        chi, p, _, _ = chi2_contingency(tab)
        p_lab = "p<0.001" if p < 0.001 else f"p={p:.3f}"
        heatmap(ax, np.array(mat), [f"第{i}题" for i in range(1, 6)], LETTERS,
                counts=None, title=f"{exam} · {SECTION_LABELS[sec]}（{p_lab}）",
                fontsize=8, vmin=10, vmax=42)
        ax.set_xlabel("正确选项")
        if idx % 2 == 0:
            ax.set_ylabel("篇章内题位")
    fig.suptitle("口径六：题位效应（同一板块内越靠前/靠后，答案是否不同）", y=1.02,
                 fontsize=13, fontweight="bold")
    fig.text(0.99, 0.01,
             "颜色越红=占比越高，越蓝=越低；阅读题位在四级 2020–2023 年较明显，2024–2026 年未复现。",
             ha="right", fontsize=8.2, color="#666666")
    return savefig(fig, "fig05_position.png")


def fig_balance(balance, patterns, mcq):
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.0))
    # (a) 听力套内计数模式
    ax = axes[0, 0]
    cats = ["7/6/6/6", "7/7/6/5", "8/6/6/5", "其他"]
    x = np.arange(len(cats))
    width = 0.36
    for i, exam in enumerate(EXAMS):
        sub = patterns[(patterns["exam"] == exam) & (patterns["section"] == "listening")]
        total = sub["count"].sum()
        vals = []
        for cat in cats[:-1]:
            vals.append(sub[sub["pattern"] == cat]["count"].sum() / total * 100)
        vals.append(100 - sum(vals))
        bars = ax.bar(x + (i - 0.5) * width, vals, width, color=EXAM_COLORS[exam],
                      label=exam, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            if v > 1:
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, cats)
    ax.set_ylabel("占该级别听力套数（%）")
    ax.set_ylim(0, 100)
    ax.set_title("听力（25 题）：套内 A/B/C/D 计数模式", pad=8)
    ax.legend(frameon=False, fontsize=8)

    # (b) 阅读套内计数模式（两篇合并）
    ax = axes[0, 1]
    cats = ["2/1/1/1", "2/2/1", "3/1/1", "其他"]
    x = np.arange(len(cats))
    for i, exam in enumerate(EXAMS):
        sub = patterns[(patterns["exam"] == exam) &
                       (patterns["section"].isin(["reading1", "reading2"]))]
        total = sub["count"].sum()
        vals = []
        for cat in cats[:-1]:
            vals.append(sub[sub["pattern"] == cat]["count"].sum() / total * 100)
        vals.append(100 - sum(vals))
        bars = ax.bar(x + (i - 0.5) * width, vals, width, color=EXAM_COLORS[exam],
                      label=exam, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            if v > 1:
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, cats)
    ax.set_ylabel("占该级别阅读篇数（%）")
    ax.set_ylim(0, 100)
    ax.set_title("阅读（每篇 5 题）：套内计数模式", pad=8)
    ax.legend(frameon=False, fontsize=8)

    # (c) 套内极差 ≤1 的比例
    ax = axes[1, 0]
    secs = ["listening", "reading1", "reading2"]
    labels = ["听力", "阅读篇章1", "阅读篇章2"]
    x = np.arange(len(secs))
    for i, exam in enumerate(EXAMS):
        sub = balance[balance["exam"] == exam].set_index("section")
        vals = [sub.loc[s, "pct_max_min_le1"] for s in secs]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, color=EXAM_COLORS[exam],
                      label=exam, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("套内 max−min ≤ 1 的比例（%）")
    ax.set_ylim(0, 105)
    ax.set_title("套内最高/最低字母数相差不超过 1 的比例", pad=8)
    ax.legend(frameon=False, fontsize=8)

    # (d) 阅读四字母齐全比例
    ax = axes[1, 1]
    groups = [("四级", "reading1"), ("四级", "reading2"), ("六级", "reading1"), ("六级", "reading2")]
    vals, cols, ticks = [], [], []
    for exam, sec in groups:
        v = balance[(balance["exam"] == exam) & (balance["section"] == sec)]["pct_all_four"].iloc[0]
        vals.append(v)
        cols.append(EXAM_COLORS[exam])
        ticks.append(f"{exam}\n{SECTION_LABELS[sec]}")
    bars = ax.bar(range(4), vals, color=cols, width=0.68, edgecolor="white", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)
    ax.axhline(23.4, color="#999999", ls="--", lw=1.1, label="独立随机约 23.4%")
    ax.set_xticks(range(4), ticks, fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("含全 A–D 的篇数（%）")
    ax.set_title("阅读篇章“四个字母齐全”的比例", pad=8)
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    fig.suptitle("口径七：套内答案均衡度（比总体分布更有信息量）", y=0.99,
                 fontsize=13, fontweight="bold")
    fig.text(0.99, 0.005,
             "听力 78/95 套恰好为 7/6/6/6；四级阅读 80.4% 的篇章 A–D 四字母齐全（随机仅约 23.4%）→ 总体 25% 的均衡主要来自每套内部“人工调平”。",
             ha="right", fontsize=8.3, color="#555555")
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    return savefig(fig, "fig06_balance.png")


def fig_sequence(seq, trans):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    labels, obs_rates, exp_rates, ps = [], [], [], []
    for exam in EXAMS:
        for sec in SECTIONS:
            row = seq[(seq["exam"] == exam) & (seq["section"] == sec)]
            if row.empty:
                continue
            r = row.iloc[0]
            labels.append(f"{exam}\n{SECTION_LABELS[sec]}")
            obs_rates.append(r["observed_rate"] * 100)
            exp_rates.append(r["expected_rate"] * 100)
            ps.append(r["p_perm"])
    x = np.arange(len(labels))
    ax.bar(x - 0.19, obs_rates, 0.36, label="实际相邻同答案率", color="#4E79A7")
    ax.bar(x + 0.19, exp_rates, 0.36, label="随机排列期望", color="#C9C9C4")
    for i, (o, p) in enumerate(zip(obs_rates, ps)):
        ax.text(i, max(o, exp_rates[i]) + 0.8, f"p={fmt_p(p)}", ha="center", fontsize=7.5,
                color="#333333")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("相邻两题答案相同的比例（%）")
    ax.set_ylim(0, max(exp_rates) * 1.38)
    ax.set_title("相邻同答案率：实际 vs 随机", pad=10)
    ax.legend(frameon=False, fontsize=8)
    # 转移矩阵
    ax = axes[1]
    mat = trans.pivot(index="prev", columns="next", values="row_share").reindex(index=LETTERS, columns=LETTERS)
    im = ax.imshow(mat.values, cmap=CMAP, norm=TwoSlopeNorm(vcenter=25, vmin=10, vmax=40), aspect="auto")
    ax.set_xticks(range(4), LETTERS)
    ax.set_yticks(range(4), LETTERS)
    ax.grid(False)
    for i in range(4):
        for j in range(4):
            v = mat.values[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=9,
                    color="white" if abs(v - 25) > 6 else "#333333")
    ax.set_xlabel("下一题答案")
    ax.set_ylabel("上一题答案")
    ax.set_title("答案转移矩阵（四级+六级合计）", pad=10)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, label="行内占比（%）")
    ax.text(1.02, -0.18, "对角线明显偏低：命题时有“避免连着两题同字母”的倾向。",
            transform=ax.transAxes, ha="right", fontsize=8, color="#666666")
    fig.suptitle("口径八：答案序列结构", y=1.03, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return savefig(fig, "fig07_sequence.png")


def fig_cloze(cloze_long, cloze_overall):
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    x = np.arange(15)
    width = 0.38
    for i, exam in enumerate(EXAMS):
        sub = cloze_long[cloze_long["exam"] == exam].set_index("letter").reindex(LETTERS15)
        bars = ax.bar(x + (i - 0.5) * width, sub["share"].values, width, label=exam,
                      color=EXAM_COLORS[exam], edgecolor="white", linewidth=0.5)
    ax.axhline(100 / 15, color="#777777", ls="--", lw=1.2)
    ax.text(14.4, 100 / 15 + 0.15, "均匀期望 6.67%", ha="right", fontsize=8, color="#777777")
    ax.set_xticks(x, LETTERS15)
    ax.set_ylabel("占比（%）")
    ax.set_ylim(0, max(cloze_long["share"].max() * 1.25, 9))
    q4 = cloze_overall[cloze_overall["exam"] == "四级"].iloc[0]
    q6 = cloze_overall[cloze_overall["exam"] == "六级"].iloc[0]
    ax.set_title(f"选词填空（15 选 10）：四级 N={int(q4['n'])}，六级 N={int(q6['n'])}", pad=10)
    ax.legend(frameon=False, fontsize=8.5)
    ax.text(0.01, 0.96,
            f"均匀性检验：四级 p={fmt_p(q4['p'])}；六级 p={fmt_p(q6['p'])}",
            transform=ax.transAxes, fontsize=8.5, va="top", color="#555555")
    return savefig(fig, "fig08_cloze.png")


def fig_matching(match_letters, match_rel, match_summary):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    x = np.arange(18)
    width = 0.38
    for i, exam in enumerate(EXAMS):
        sub = match_letters[match_letters["exam"] == exam].set_index("letter").reindex(LETTERS18)
        ax.bar(x + (i - 0.5) * width, sub["share"].values, width, label=exam,
               color=EXAM_COLORS[exam], edgecolor="white", linewidth=0.5)
    ax.set_xticks(x, LETTERS18)
    ax.set_xlabel("被选中的段落字母（原始字母）")
    ax.set_ylabel("占该级别匹配题比例（%）")
    ax.set_title("段落匹配：原始字母分布", pad=10)
    ax.legend(frameon=False, fontsize=8.5)
    ax.text(0.01, 0.96, "原始字母会受“每套段落数不同”影响，需看右图校正结果。",
            transform=ax.transAxes, va="top", fontsize=7.8, color="#666666")
    # 相对位置：实际 − 随机期望（百分点）
    ax = axes[1]
    bins = ["前20%", "20–40%", "40–60%", "60–80%", "后20%"]
    x = np.arange(5)
    width = 0.36
    for i, exam in enumerate(EXAMS):
        sub = match_rel[match_rel["exam"] == exam].set_index("bin_label").reindex(bins)
        dev = sub["share"].values - sub["expected_share"].values
        bars = ax.bar(x + (i - 0.5) * width, dev, width, label=exam,
                      color=EXAM_COLORS[exam], edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, dev):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.18 if v >= 0 else -0.32),
                    f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5)
        p = match_summary[match_summary["exam"] == exam]["rel_p"].iloc[0]
        ax.text(0.02, 0.96 - i * 0.09, f"{exam}：p={fmt_p(p)}", transform=ax.transAxes,
                fontsize=8, va="top", color=EXAM_COLORS[exam])
    ax.axhline(0, color="#777777", lw=1)
    ax.set_xticks(x, bins, fontsize=8)
    ax.set_ylabel("实际占比 − 随机期望（百分点）")
    ax.set_ylim(-6.5, 6.5)
    ax.set_title("段落匹配：答案在文中的相对位置偏差", pad=10)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("口径九：段落匹配（10 题选 15 段左右）", y=1.03, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return savefig(fig, "fig09_matching.png")


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main():
    papers, questions, materials = load_data()

    # 覆盖与完整性
    counts = questions.groupby(["paper_id", "section"]).size()
    total_questions = len(questions)
    coverage_rows = []
    for key, exam in EXAM_KEYS.items():
        psub = papers[papers["exam_type"] == exam]
        ids = set(psub["id"])
        qsub = questions[questions["paper_id"].isin(ids)]
        row = {
            "级别": key,
            "套数": len(psub),
            "题目总数": len(qsub),
            "有听力套数": qsub[qsub["section"] == "listening"]["paper_id"].nunique(),
            "有选词填空套数": qsub[qsub["section"] == "cloze"]["paper_id"].nunique(),
            "有段落匹配套数": qsub[qsub["section"] == "matching"]["paper_id"].nunique(),
            "有阅读套数": qsub[qsub["section"].isin(["reading1", "reading2"])]["paper_id"].nunique(),
            "年份范围": f"{psub['year'].min()}–{psub['year'].max()}",
        }
        coverage_rows.append(row)
    coverage = pd.DataFrame(coverage_rows)
    coverage.loc[len(coverage)] = {
        "级别": "合计", "套数": len(papers), "题目总数": total_questions,
        "有听力套数": questions[questions["section"] == "listening"]["paper_id"].nunique(),
        "有选词填空套数": questions[questions["section"] == "cloze"]["paper_id"].nunique(),
        "有段落匹配套数": questions[questions["section"] == "matching"]["paper_id"].nunique(),
        "有阅读套数": questions[questions["section"].isin(["reading1", "reading2"])]["paper_id"].nunique(),
        "年份范围": "2015–2026",
    }
    coverage.to_csv(OUT / "table00_coverage.csv", index=False, encoding="utf-8-sig")

    # 缺失清单
    miss_rows = []
    expected = {"listening": 25, "cloze": 10, "matching": 10, "reading1": 5, "reading2": 5}
    for _, p in papers.iterrows():
        for sec, exp in expected.items():
            n = int(counts.get((p["id"], sec), 0))
            if n != exp:
                miss_rows.append({
                    "paper_key": p["paper_key"], "级别": "四级" if p["exam_type"] == "cet4" else "六级",
                    "section": sec, "应有题数": exp, "实际题数": n, "缺失": exp - n,
                })
    missing = pd.DataFrame(miss_rows)
    missing.to_csv(OUT / "table00_missing_sections.csv", index=False, encoding="utf-8-sig")

    mcq = build_mcq(questions, papers)
    mcq["listen_subtype"] = mcq.apply(lambda r: listening_subtype(r) if r["section"] == "listening" else "", axis=1)

    # 导出题目级数据
    export_cols = ["exam", "exam_type", "paper_key", "year", "month", "set_no", "section",
                   "section_label", "q_no", "q_index", "pos", "answer", "status", "uid"]
    mcq[export_cols].to_csv(OUT / "mcq_questions.csv", index=False, encoding="utf-8-sig")

    # 口径一：总体
    rows = []
    for exam in EXAMS:
        rows.append(summary_row(mcq[mcq["exam"] == exam], "考试级别", exam))
    rows.append(summary_row(mcq, "考试级别", "合计"))
    overall = finalize_table(rows, OUT / "table01_overall.csv")

    # 口径二：题型 × 级别
    rows = []
    for exam in EXAMS:
        for sec in SECTIONS:
            rows.append(summary_row(mcq[(mcq["exam"] == exam) & (mcq["section"] == sec)],
                                    "级别 × 题型", f"{exam} · {SECTION_LABELS[sec]}"))
    for sec in SECTIONS:
        rows.append(summary_row(mcq[mcq["section"] == sec], "级别 × 题型", f"全部 · {SECTION_LABELS[sec]}"))
    section_table = finalize_table(rows, OUT / "table02_section.csv")

    # 听力子题型
    rows = []
    for exam in EXAMS:
        subtypes = ["新闻报道", "长对话", "听力篇章"] if exam == "四级" else ["长对话", "听力篇章", "讲座/讲话"]
        for st in subtypes:
            rows.append(summary_row(mcq[(mcq["exam"] == exam) & (mcq["listen_subtype"] == st)],
                                    "听力子题型", f"{exam} · {st}"))
    listen_sub = finalize_table(rows, OUT / "table03_listening_subtype.csv")

    # 口径三：年份
    rows = []
    for exam in EXAMS:
        for y in sorted(mcq[mcq["exam"] == exam]["year"].unique()):
            rows.append(summary_row(mcq[(mcq["exam"] == exam) & (mcq["year"] == y)],
                                    "年份", f"{exam} · {y}"))
    year_table = finalize_table(rows, OUT / "table04_year.csv")

    # 口径四：考次
    rows = []
    for exam in EXAMS:
        for season in ["6月", "12月", "加考"]:
            rows.append(summary_row(mcq[(mcq["exam"] == exam) & (mcq["season"] == season)],
                                    "考次", f"{exam} · {season}"))
    season_table = finalize_table(rows, OUT / "table05_season.csv")

    # 口径五：套卷（全部 / 仅阅读，避免缺听力混杂）
    rows = []
    for exam in EXAMS:
        for s in [1, 2, 3]:
            rows.append(summary_row(mcq[(mcq["exam"] == exam) & (mcq["set_no"] == s)],
                                    "套卷（全部客观题）", f"{exam} · 第{s}套"))
    for exam in EXAMS:
        rd = mcq[(mcq["exam"] == exam) & mcq["section"].isin(["reading1", "reading2"])]
        for s in [1, 2, 3]:
            rows.append(summary_row(rd[rd["set_no"] == s], "套卷（仅阅读）", f"{exam} · 第{s}套"))
    set_table = finalize_table(rows, OUT / "table06_set.csv")

    # 口径六：题位
    pos_rows = []
    for exam in EXAMS:
        for sec in ["reading1", "reading2"]:
            g = mcq[(mcq["exam"] == exam) & (mcq["section"] == sec)]
            for pos in range(1, 6):
                r = summary_row(g[g["pos"] == pos], "阅读题位", f"{exam} · {SECTION_LABELS[sec]} · 第{pos}题")
                if r:
                    pos_rows.append(r)
    pos_read = finalize_table(pos_rows, OUT / "table07_position_reading.csv")

    pos_rows = []
    for exam in EXAMS:
        for b in range(5):
            g = mcq[(mcq["exam"] == exam) & (mcq["section"] == "listening") &
                    (mcq["q_index"].between(b * 5, b * 5 + 4))]
            r = summary_row(g, "听力题位", f"{exam} · 第{b*5+1}–{b*5+5}题")
            if r:
                pos_rows.append(r)
    pos_listen = finalize_table(pos_rows, OUT / "table08_position_listening.csv")

    # 题位 × 答案独立性检验
    tests = []

    def add_test(name, tab, note=""):
        tab = np.asarray(tab, dtype=float)
        tab = tab[tab.sum(axis=1) > 0]
        if tab.shape[0] < 2 or tab.shape[1] < 2:
            return
        chi, p, dof, exp = chi2_contingency(tab)
        tests.append({
            "检验项目": name, "卡方": round(float(chi), 3), "自由度": int(dof),
            "p值": float(p), "样本量": int(tab.sum()), "最小期望频数": round(float(exp.min()), 2),
            "备注": note,
        })

    # 级别 × 答案
    for sec in ["全部"] + SECTIONS:
        sub = mcq if sec == "全部" else mcq[mcq["section"] == sec]
        tab = []
        for exam in EXAMS:
            c = sub[sub["exam"] == exam]["answer"].value_counts().reindex(LETTERS, fill_value=0)
            tab.append(c.values)
        add_test(f"级别 × 答案（{('全部' if sec == '全部' else SECTION_LABELS[sec])}）", tab)

    # 年份、时期、考次、套卷
    for exam in EXAMS:
        sub = mcq[mcq["exam"] == exam]
        years = sorted(sub["year"].unique())
        tab = []
        for y in years:
            c = sub[sub["year"] == y]["answer"].value_counts().reindex(LETTERS, fill_value=0)
            tab.append(c.values)
        add_test(f"{exam}：年份 × 答案", tab)

        periods = [p for p in ["2015–2019", "2020–2022", "2023–2026"] if (sub["period"] == p).any()]
        tab = []
        for per in periods:
            c = sub[sub["period"] == per]["answer"].value_counts().reindex(LETTERS, fill_value=0)
            tab.append(c.values)
        add_test(f"{exam}：时期 × 答案", tab)

        tab = []
        for season in ["6月", "12月"]:
            c = sub[sub["season"] == season]["answer"].value_counts().reindex(LETTERS, fill_value=0)
            tab.append(c.values)
        add_test(f"{exam}：主考月份 × 答案（6/12 月）", tab)

        rd = sub[sub["section"].isin(["reading1", "reading2"])]
        tab = []
        for s in [1, 2, 3]:
            c = rd[rd["set_no"] == s]["answer"].value_counts().reindex(LETTERS, fill_value=0)
            tab.append(c.values)
        add_test(f"{exam}：套卷 × 答案（仅阅读）", tab)

    # 题位 × 答案
    for exam in EXAMS:
        for sec in ["reading1", "reading2"]:
            sub = mcq[(mcq["exam"] == exam) & (mcq["section"] == sec)]
            tab = []
            for pos in range(1, 6):
                c = sub[sub["pos"] == pos]["answer"].value_counts().reindex(LETTERS, fill_value=0)
                tab.append(c.values)
            add_test(f"{exam}：{SECTION_LABELS[sec]}题位 × 答案", tab, "5×4 列联表")

        tab = []
        for b in range(5):
            c = mcq[(mcq["exam"] == exam) & (mcq["section"] == "listening") &
                    (mcq["q_index"].between(b * 5, b * 5 + 4))]["answer"].value_counts().reindex(LETTERS, fill_value=0)
            tab.append(c.values)
        add_test(f"{exam}：听力题位（每5题） × 答案", tab)

    # 四级阅读题位的分时期稳定性（2020–2023 vs 2024–2026）
    for sec in ["reading1", "reading2"]:
        for lab, lo, hi in [("2020–2023", 2020, 2023), ("2024–2026", 2024, 2026)]:
            sub = mcq[(mcq["exam"] == "四级") & (mcq["section"] == sec) &
                      (mcq["year"].between(lo, hi))]
            tab = []
            for pos in range(1, 6):
                c = sub[sub["pos"] == pos]["answer"].value_counts().reindex(LETTERS, fill_value=0)
                tab.append(c.values)
            add_test(f"四级：{SECTION_LABELS[sec]}题位 × 答案（{lab}）", tab, "分时期敏感性")

    # 听力子题型：时期/级别内独立性
    for exam in EXAMS:
        subtypes = ["新闻报道", "长对话", "听力篇章"] if exam == "四级" else ["长对话", "听力篇章", "讲座/讲话"]
        tab = []
        for st in subtypes:
            c = mcq[(mcq["exam"] == exam) & (mcq["listen_subtype"] == st)]["answer"].value_counts().reindex(LETTERS, fill_value=0)
            tab.append(c.values)
        add_test(f"{exam}：听力子题型 × 答案", tab)

    tests_df = pd.DataFrame(tests)
    tests_df["FDR_q"] = bh_fdr(tests_df["p值"].values)
    tests_df.to_csv(OUT / "table09_tests.csv", index=False, encoding="utf-8-sig")

    # 题位效应：套内置换检验（保持每套计数、按套聚类，比列联表卡方更稳健）
    def position_perm_test(sub, n_bins, B=2000):
        groups = [g.sort_values("q_index")["answer"].to_numpy()
                  for _, g in sub.groupby("paper_key") if len(g) > 1]
        nq = len(groups[0]) if groups else 0
        if nq == 0:
            return None

        def make_table(arrays):
            tab = np.zeros((n_bins, 4))
            for a in arrays:
                for i, ch in enumerate(a):
                    tab[min(i * n_bins // nq, n_bins - 1), LETTERS.index(ch)] += 1
            return tab

        obs = chi2_contingency(make_table(groups)).statistic
        null = []
        local_rng = np.random.default_rng(20261211)
        for _ in range(B):
            shuffled = [local_rng.permutation(a) for a in groups]
            null.append(chi2_contingency(make_table(shuffled)).statistic)
        null = np.array(null)
        return float(obs), float((1 + int((null >= obs).sum())) / (B + 1)), float(np.percentile(null, 95))

    perm_rows = []
    for exam in EXAMS:
        for sec in SECTIONS:
            sub = mcq[(mcq["exam"] == exam) & (mcq["section"] == sec)]
            for lab, lo, hi in [("全期", 0, 9999), ("2020–2023", 2020, 2023), ("2024–2026", 2024, 2026)]:
                if exam == "六级" and lab != "全期":
                    continue
                part = sub[sub["year"].between(lo, hi)]
                res = position_perm_test(part, 5)
                if res is None:
                    continue
                perm_rows.append({"exam": exam, "section": sec, "period": lab,
                                  "papers": part["paper_key"].nunique(),
                                  "chi2": round(res[0], 2), "p_perm": res[1],
                                  "null_p95": round(res[2], 2)})
    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(OUT / "table09b_position_permutation.csv", index=False, encoding="utf-8-sig")

    # 比例置信区间（总体 + 级别×题型）
    ci_rows = []
    for exam in EXAMS + ["合计"]:
        sub = mcq if exam == "合计" else mcq[mcq["exam"] == exam]
        for letter in LETTERS:
            k = int((sub["answer"] == letter).sum())
            n = len(sub)
            lo, hi = wilson_ci(k, n)
            ci_rows.append({"口径": "总体", "分组": exam, "选项": letter, "题数": k, "样本量": n,
                            "占比%": round(k / n * 100, 2), "CI95_下限%": round(lo * 100, 2),
                            "CI95_上限%": round(hi * 100, 2)})
    for exam in EXAMS:
        for sec in SECTIONS:
            sub = mcq[(mcq["exam"] == exam) & (mcq["section"] == sec)]
            for letter in LETTERS:
                k = int((sub["answer"] == letter).sum())
                n = len(sub)
                lo, hi = wilson_ci(k, n)
                ci_rows.append({"口径": "级别×题型", "分组": f"{exam}·{SECTION_LABELS[sec]}",
                                "选项": letter, "题数": k, "样本量": n,
                                "占比%": round(k / n * 100, 2), "CI95_下限%": round(lo * 100, 2),
                                "CI95_上限%": round(hi * 100, 2)})
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(OUT / "table10_shares_ci.csv", index=False, encoding="utf-8-sig")

    # 口径七：套内均衡
    bal_rows = []
    for exam in EXAMS:
        for sec, expected_n in [("listening", 25), ("reading1", 5), ("reading2", 5)]:
            sub = mcq[(mcq["exam"] == exam) & (mcq["section"] == sec)]
            for pk, g in sub.groupby("paper_key"):
                if len(g) != expected_n:
                    continue
                c = g["answer"].value_counts().reindex(LETTERS, fill_value=0).astype(int)
                vals = sorted(c.values, reverse=True)
                ans = g.sort_values("q_index")["answer"].tolist()
                bal_rows.append({
                    "exam": exam, "section": sec, "paper_key": pk,
                    "n": len(g), "max_min": int(max(vals) - min(vals)),
                    "n_distinct": int((c > 0).sum()),
                    "pattern": "/".join(str(v) for v in vals if v > 0),
                    "repeat": int(sum(a == b for a, b in zip(ans, ans[1:]))),
                })
    bal_detail = pd.DataFrame(bal_rows)
    bal_detail.to_csv(OUT / "table11_paper_balance_detail.csv", index=False, encoding="utf-8-sig")

    bal_summary_rows = []
    pattern_rows = []
    for exam in EXAMS:
        for sec in ["listening", "reading1", "reading2"]:
            sub = bal_detail[(bal_detail["exam"] == exam) & (bal_detail["section"] == sec)]
            if sub.empty:
                continue
            pat = sub.groupby("pattern").size().reset_index(name="count").sort_values("count", ascending=False)
            for _, r in pat.iterrows():
                pattern_rows.append({"exam": exam, "section": sec, "pattern": r["pattern"],
                                     "count": int(r["count"]),
                                     "share": round(r["count"] / len(sub) * 100, 2)})
            top = pat.iloc[0]
            bal_summary_rows.append({
                "exam": exam, "section": sec, "papers": len(sub),
                "mean_max_min": round(sub["max_min"].mean(), 2),
                "pct_max_min_le1": round((sub["max_min"] <= 1).mean() * 100, 1),
                "mean_distinct": round(sub["n_distinct"].mean(), 2),
                "pct_all_four": round((sub["n_distinct"] == 4).mean() * 100, 1),
                "mean_repeat": round(sub["repeat"].mean(), 2),
                "pct_zero_repeat": round((sub["repeat"] == 0).mean() * 100, 1),
                "top_pattern": top["pattern"],
                "top_pattern_share": round(top["count"] / len(sub) * 100, 1),
            })
    bal_summary = pd.DataFrame(bal_summary_rows)
    bal_summary.to_csv(OUT / "table12_paper_balance_summary.csv", index=False, encoding="utf-8-sig")
    patterns = pd.DataFrame(pattern_rows)
    patterns.to_csv(OUT / "table13_balance_patterns.csv", index=False, encoding="utf-8-sig")

    # 随机基线（模拟）
    sim_n = 200_000
    listen_counts = RNG.multinomial(25, [0.25] * 4, size=sim_n)
    listen_mm = listen_counts.max(axis=1) - listen_counts.min(axis=1)
    listen_pattern = np.sort(listen_counts, axis=1)[:, ::-1]
    listen_7666 = ((listen_pattern[:, 0] == 7) & (listen_pattern[:, 1] == 6) &
                   (listen_pattern[:, 2] == 6) & (listen_pattern[:, 3] == 6)).mean()
    read_counts = RNG.multinomial(5, [0.25] * 4, size=sim_n)
    read_all4 = (read_counts > 0).sum(axis=1) == 4
    read_2111 = ((np.sort(read_counts, axis=1)[:, ::-1][:, 0] == 2) &
                 (np.sort(read_counts, axis=1)[:, ::-1][:, 1] == 1)).mean()

    # 试卷索引与答案序列（便于直接查看“分离后的题库”）
    sec_counts = questions.pivot_table(index="paper_id", columns="section",
                                       values="id", aggfunc="count", fill_value=0)
    paper_index = papers.merge(sec_counts, left_on="id", right_index=True, how="left").fillna(0)
    paper_index["级别"] = paper_index["exam_type"].map({"cet4": "四级", "cet6": "六级"})
    paper_index["总题数"] = paper_index[[c for c in
        ["listening", "cloze", "matching", "reading1", "reading2", "writing", "translation"]
        if c in paper_index.columns]].sum(axis=1).astype(int)
    idx_cols = ["级别", "paper_key", "year", "month", "set_no",
                "listening", "cloze", "matching", "reading1", "reading2", "writing", "translation", "总题数"]
    paper_index = paper_index[[c for c in idx_cols if c in paper_index.columns]].rename(columns={
        "paper_key": "试卷", "year": "年份", "month": "月份", "set_no": "套",
        "listening": "听力", "cloze": "选词填空", "matching": "段落匹配",
        "reading1": "阅读篇章1", "reading2": "阅读篇章2", "writing": "写作", "translation": "翻译",
    }).sort_values(["级别", "年份", "月份", "套"])
    paper_index.to_csv(OUT / "table23_paper_index.csv", index=False, encoding="utf-8-sig")

    seq_paper_rows = []
    for _, p in papers.iterrows():
        sub = mcq[mcq["paper_key"] == p["paper_key"]]
        row = {"级别": "四级" if p["exam_type"] == "cet4" else "六级",
               "试卷": p["paper_key"], "年份": int(p["year"]), "月份": int(p["month"]),
               "套": int(p["set_no"])}
        for sec, label in [("listening", "听力"), ("reading1", "阅读篇章1"), ("reading2", "阅读篇章2")]:
            g = sub[sub["section"] == sec].sort_values("q_index")
            row[f"{label}答案序列"] = "".join(g["answer"].tolist())
            if sec == "listening" and len(g) == 25:
                cc = g["answer"].value_counts().reindex(LETTERS, fill_value=0).astype(int)
                row["听力A数"] = int(cc["A"]); row["听力B数"] = int(cc["B"])
                row["听力C数"] = int(cc["C"]); row["听力D数"] = int(cc["D"])
                vals = sorted(cc.values, reverse=True)
                row["听力模式"] = "/".join(str(v) for v in vals)
        seq_paper_rows.append(row)
    seq_paper = pd.DataFrame(seq_paper_rows)
    for col in ["听力A数", "听力B数", "听力C数", "听力D数"]:
        if col in seq_paper.columns:
            seq_paper[col] = pd.array([None if pd.isna(x) else int(x) for x in seq_paper[col]], dtype="Int64")
    seq_paper.to_csv(OUT / "table24_answer_sequences.csv", index=False, encoding="utf-8-sig")

    # 口径八：序列
    seq_rows = []
    for exam in EXAMS:
        for sec in SECTIONS:
            sub = mcq[(mcq["exam"] == exam) & (mcq["section"] == sec)].sort_values(["paper_key", "q_index"])
            groups = [g["answer"].to_numpy() for _, g in sub.groupby("paper_key")]
            groups = [g for g in groups if len(g) > 1]
            obs = int(sum((g[1:] == g[:-1]).sum() for g in groups))
            n_adj = int(sum(len(g) - 1 for g in groups))
            exp = 0.0
            for g in groups:
                cnt = np.bincount([ord(x) - 65 for x in g], minlength=4)
                N = len(g)
                exp += (cnt * (cnt - 1)).sum() / (N * (N - 1)) * (N - 1)
            null = []
            for _ in range(2000):
                s = 0
                for g in groups:
                    b = RNG.permutation(g)
                    s += int((b[1:] == b[:-1]).sum())
                null.append(s)
            null = np.array(null)
            p_lower = (1 + int((null <= obs).sum())) / (1 + len(null))
            seq_rows.append({
                "exam": exam, "section": sec, "papers": len(groups), "adjacencies": n_adj,
                "observed_repeats": obs, "observed_rate": obs / n_adj,
                "expected_repeats": exp, "expected_rate": exp / n_adj,
                "null_mean_rate": null.mean() / n_adj,
                "null_p2.5": np.percentile(null, 2.5) / n_adj,
                "null_p97.5": np.percentile(null, 97.5) / n_adj,
                "p_perm": float(p_lower),
            })
    seq = pd.DataFrame(seq_rows)
    seq.to_csv(OUT / "table14_sequence.csv", index=False, encoding="utf-8-sig")

    # 转移矩阵（合计 + 分级）
    trans_rows = []
    for exam in EXAMS + ["合计"]:
        sub = mcq if exam == "合计" else mcq[mcq["exam"] == exam]
        sub = sub.sort_values(["paper_key", "section", "q_index"])
        counts = np.zeros((4, 4), dtype=int)
        for _, g in sub.groupby(["paper_key", "section"]):
            a = g["answer"].to_numpy()
            for u, v in zip(a[:-1], a[1:]):
                counts[LETTERS.index(u), LETTERS.index(v)] += 1
        for i, prev in enumerate(LETTERS):
            row_sum = counts[i].sum()
            for j, nxt in enumerate(LETTERS):
                trans_rows.append({
                    "exam": exam, "prev": prev, "next": nxt, "count": int(counts[i, j]),
                    "row_share": counts[i, j] / row_sum * 100 if row_sum else np.nan,
                })
    trans = pd.DataFrame(trans_rows)
    trans.to_csv(OUT / "table15_transition.csv", index=False, encoding="utf-8-sig")

    # 口径九：选词填空
    cloze = questions[(questions["section"] == "cloze") & questions["answer"].isin(LETTERS15)].copy()
    cloze = cloze.merge(papers.rename(columns={"id": "pid"})[["pid", "exam_type", "year", "month", "set_no"]],
                        left_on="paper_id", right_on="pid", suffixes=("", "_p"))
    cloze["exam"] = cloze["exam_type"].map({"cet4": "四级", "cet6": "六级"})
    cloze["letter_idx"] = cloze["answer"].map(lambda x: ord(x) - 65)
    cloze["pos"] = cloze["q_index"] + 1
    cloze[["exam", "paper_key", "year", "month", "set_no", "q_no", "answer", "uid"]].to_csv(
        OUT / "cloze_questions.csv", index=False, encoding="utf-8-sig")

    cloze_overall_rows = []
    cloze_long_rows = []
    for exam in EXAMS:
        sub = cloze[cloze["exam"] == exam]
        cnt = sub["answer"].value_counts().reindex(LETTERS15, fill_value=0).astype(int)
        n = len(sub)
        chi, p = chisquare(cnt.values)
        row = {
            "exam": exam, "n": n,
            "chi2": round(float(chi), 2), "p": float(p),
            "df": 14, "mean_letter_idx": round(float(sub["letter_idx"].mean()), 2),
            "normalized_entropy": round(float(entropy(cnt.values) / math.log(15)), 4),
            "max_dev_pp": round(float(np.max(np.abs(cnt.values / n - 1 / 15)) * 100), 2),
        }
        for letter in LETTERS:
            row[f"count_{letter}"] = int(cnt[letter])
            row[f"share_{letter}"] = round(cnt[letter] / n * 100, 2)
        cloze_overall_rows.append(row)
        for letter in LETTERS15:
            cloze_long_rows.append({"exam": exam, "letter": letter, "count": int(cnt[letter]),
                                    "share": round(cnt[letter] / n * 100, 3),
                                    "expected_share": round(100 / 15, 3),
                                    "deviation_pp": round((cnt[letter] / n - 1 / 15) * 100, 2)})
    cloze_overall = pd.DataFrame(cloze_overall_rows)
    cloze_overall[["exam", "n", "chi2", "p", "df", "mean_letter_idx",
                   "normalized_entropy", "max_dev_pp"]].to_csv(
        OUT / "table16_cloze_overall.csv", index=False, encoding="utf-8-sig")
    cloze_long = pd.DataFrame(cloze_long_rows)
    cloze_long.to_csv(OUT / "table17_cloze_letters.csv", index=False, encoding="utf-8-sig")

    # 选词填空：年份、空位
    cloze_year_rows = []
    for exam in EXAMS:
        for y in sorted(cloze[cloze["exam"] == exam]["year"].unique()):
            sub = cloze[(cloze["exam"] == exam) & (cloze["year"] == y)]
            cnt = sub["answer"].value_counts().reindex(LETTERS15, fill_value=0).astype(int)
            chi, p = chisquare(cnt.values) if len(sub) else (np.nan, np.nan)
            cloze_year_rows.append({"exam": exam, "year": y, "n": len(sub),
                                    "chi2": round(float(chi), 2), "p": float(p),
                                    "mean_letter_idx": round(float(sub["letter_idx"].mean()), 2)})
    pd.DataFrame(cloze_year_rows).to_csv(OUT / "table18_cloze_year.csv", index=False, encoding="utf-8-sig")

    cloze_pos_rows = []
    for exam in EXAMS:
        for pos in range(1, 11):
            sub = cloze[(cloze["exam"] == exam) & (cloze["pos"] == pos)]
            cloze_pos_rows.append({
                "exam": exam, "blank": pos, "n": len(sub),
                "mean_letter_idx": round(float(sub["letter_idx"].mean()), 2),
                "top_letter": sub["answer"].value_counts().idxmax() if len(sub) else "",
            })
    pd.DataFrame(cloze_pos_rows).to_csv(OUT / "table19_cloze_position.csv", index=False, encoding="utf-8-sig")

    # 选词填空：每套是否 10 个不同字母
    cloze_unique = cloze.groupby(["exam", "paper_key"])["answer"].nunique()
    cloze_unique_stats = {
        "papers": int(cloze_unique.shape[0]),
        "all_distinct_papers": int((cloze_unique == 10).sum()),
        "pct_all_distinct": round(float((cloze_unique == 10).mean() * 100), 1),
    }

    # 口径十：段落匹配
    sm = materials[materials["section"] == "matching"].copy()
    sm["n_paragraphs"] = sm["content_json"].map(
        lambda x: len((json.loads(x) or {}).get("paragraphs") or []) if x else 0)
    pmeta = papers.rename(columns={"id": "pid"})[["pid", "paper_key", "exam_type", "year", "month", "set_no"]]
    sm = sm.merge(pmeta, left_on="paper_id", right_on="pid", how="left")
    match = questions[(questions["section"] == "matching") & questions["answer"].isin(LETTERS18)].copy()
    match = match.merge(pmeta, left_on="paper_id", right_on="pid", suffixes=("", "_p"))
    match["exam"] = match["exam_type"].map({"cet4": "四级", "cet6": "六级"})
    match = match.merge(sm[["paper_key", "n_paragraphs"]], on="paper_key", how="left")
    match["letter_idx"] = match["answer"].map(lambda x: ord(x) - 65)
    match["rel_bin"] = match.apply(
        lambda r: min(int(r["letter_idx"] / r["n_paragraphs"] * 5), 4) if r["n_paragraphs"] else np.nan, axis=1)
    match[["exam", "paper_key", "year", "month", "set_no", "q_no", "answer", "n_paragraphs", "rel_bin", "uid"]].to_csv(
        OUT / "matching_questions.csv", index=False, encoding="utf-8-sig")

    match_letter_rows = []
    match_rel_rows = []
    match_summary_rows = []
    for exam in EXAMS:
        sub = match[match["exam"] == exam]
        paper_levels = sm[sm["exam_type"] == EXAM_KEYS[exam]][["paper_key", "n_paragraphs"]].drop_duplicates()
        # 原始字母期望：每套 10 题，均匀落在 n 个段落上
        exp = np.zeros(18)
        for _, r in paper_levels.iterrows():
            n = int(r["n_paragraphs"])
            if n > 0:
                for i in range(min(n, 18)):
                    exp[i] += 10 / n
        obs = np.array([(sub["answer"] == ch).sum() for ch in LETTERS18], dtype=float)
        # 合并 P–R 为 P+，避免极小期望
        obs_c = np.append(obs[:15], obs[15:].sum())
        exp_c = np.append(exp[:15], exp[15:].sum())
        chi_raw = chisquare(obs_c, exp_c)
        # 蒙特卡洛 p（按每套段落数模拟 10 次均匀抽取）
        null_chi = []
        ns = [int(x) for x in paper_levels["n_paragraphs"].tolist() if int(x) > 0]
        for _ in range(3000):
            sim = np.zeros(16)
            for n in ns:
                for idx in RNG.integers(0, n, 10):
                    sim[min(idx, 15)] += 1
            null_chi.append(chisquare(sim, exp_c).statistic)
        null_chi = np.array(null_chi)
        p_mc = (1 + int((null_chi >= chi_raw.statistic).sum())) / (1 + len(null_chi))
        # 相对位置：精确期望
        rel_obs = np.zeros(5)
        rel_exp = np.zeros(5)
        for _, r in paper_levels.iterrows():
            n = int(r["n_paragraphs"])
            if n <= 0:
                continue
            for b in range(5):
                cnt = sum(1 for i in range(n) if b * n / 5 <= i < (b + 1) * n / 5)
                rel_exp[b] += cnt / n * 10
        for _, r in sub.iterrows():
            if pd.notna(r["rel_bin"]):
                rel_obs[int(r["rel_bin"])] += 1
        rel_exp = rel_exp * rel_obs.sum() / rel_exp.sum()
        chi_rel = chisquare(rel_obs, rel_exp)
        # 每套是否出现重复字母
        dup_papers = 0
        for pk, g in sub.groupby("paper_key"):
            if g["answer"].nunique() < len(g):
                dup_papers += 1
        match_summary_rows.append({
            "exam": exam, "papers": sub["paper_key"].nunique(), "answers": len(sub),
            "raw_chi2": round(float(chi_raw.statistic), 2), "raw_mc_p": float(p_mc),
            "rel_chi2": round(float(chi_rel.statistic), 2), "rel_p": float(chi_rel.pvalue),
            "duplicate_letter_papers": dup_papers,
            "pct_duplicate_letter_papers": round(dup_papers / sub["paper_key"].nunique() * 100, 1),
        })
        for i, ch in enumerate(LETTERS18):
            match_letter_rows.append({
                "exam": exam, "letter": ch, "count": int(obs[i]),
                "share": round(obs[i] / len(sub) * 100, 2),
                "expected_count": round(float(exp[i]), 1),
                "expected_share": round(float(exp[i] / len(sub) * 100), 2),
                "deviation_pp": round(float((obs[i] - exp[i]) / len(sub) * 100), 2),
            })
        bins = ["前20%", "20–40%", "40–60%", "60–80%", "后20%"]
        for b in range(5):
            match_rel_rows.append({
                "exam": exam, "bin_label": bins[b], "observed": int(rel_obs[b]),
                "share": round(rel_obs[b] / len(sub) * 100, 2),
                "expected": round(float(rel_exp[b]), 1),
                "expected_share": round(float(rel_exp[b] / len(sub) * 100), 2),
                "deviation_pp": round(float((rel_obs[b] - rel_exp[b]) / len(sub) * 100), 2),
            })
    match_letters = pd.DataFrame(match_letter_rows)
    match_rel = pd.DataFrame(match_rel_rows)
    match_summary = pd.DataFrame(match_summary_rows)
    match_letters.to_csv(OUT / "table20_matching_letters.csv", index=False, encoding="utf-8-sig")
    match_rel.to_csv(OUT / "table21_matching_relative.csv", index=False, encoding="utf-8-sig")
    match_summary.to_csv(OUT / "table22_matching_summary.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # 汇总 stats.json
    # ------------------------------------------------------------------
    def get_row(df, col, val):
        r = df[df[col] == val]
        return r.iloc[0].to_dict() if not r.empty else {}

    stats = {
        "generated": "2026-12-10",
        "db_path": "CET-Practice/_internal/seed/cet6.db（可用环境变量 CET_DB 覆盖）",
        "papers": int(len(papers)),
        "questions": int(total_questions),
        "coverage": coverage.to_dict(orient="records"),
        "mcq_n": int(len(mcq)),
        "mcq_by_exam": {exam: int((mcq["exam"] == exam).sum()) for exam in EXAMS},
        "cloze_n": int(len(cloze)),
        "matching_n": int(len(match)),
        "flagged_mcq": int((mcq["status"] == "needs_review").sum()),
        "flagged_uid": mcq[mcq["status"] == "needs_review"]["uid"].tolist(),
        "overall": overall.to_dict(orient="records"),
        "section": section_table.to_dict(orient="records"),
        "listen_subtype": listen_sub.to_dict(orient="records"),
        "year": year_table.to_dict(orient="records"),
        "season": season_table.to_dict(orient="records"),
        "set": set_table.to_dict(orient="records"),
        "position_reading": pos_read.to_dict(orient="records"),
        "position_listening": pos_listen.to_dict(orient="records"),
        "tests": tests_df.to_dict(orient="records"),
        "position_permutation": perm_df.to_dict(orient="records"),
        "balance_summary": bal_summary.to_dict(orient="records"),
        "patterns": patterns.to_dict(orient="records"),
        "sim_baseline": {
            "listen_pct_max_min_le1": round(float((listen_mm <= 1).mean() * 100), 1),
            "listen_pct_exact_7666": round(float(listen_7666 * 100), 1),
            "read_pct_all_four": round(float(read_all4.mean() * 100), 1),
            "read_pct_2111": round(float(read_2111 * 100), 1),
        },
        "sequence": seq.to_dict(orient="records"),
        "transition": trans.to_dict(orient="records"),
        "cloze_overall": cloze_overall[["exam", "n", "chi2", "p", "mean_letter_idx",
                                         "normalized_entropy", "max_dev_pp"]].to_dict(orient="records"),
        "cloze_unique": cloze_unique_stats,
        "matching_summary": match_summary.to_dict(orient="records"),
        "missing": {
            "papers_missing_listening": int(papers.shape[0] - questions[questions["section"] == "listening"]["paper_id"].nunique()),
            "papers_missing_cloze": int(papers.shape[0] - questions[questions["section"] == "cloze"]["paper_id"].nunique()),
            "papers_missing_reading": int(papers.shape[0] - questions[questions["section"].isin(["reading1", "reading2"])]["paper_id"].nunique()),
            "papers_only_writing_translation": int(
                missing[missing["section"].isin(["listening", "cloze", "matching", "reading1", "reading2"])]
                .groupby("paper_key").size().eq(5).sum()) if not missing.empty else 0,
        },
    }
    with open(OUT / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))

    # ------------------------------------------------------------------
    # 图
    # ------------------------------------------------------------------
    fig_coverage(papers, pd.Series([1] * total_questions), stats)
    fig_overall(overall)
    fig_section(mcq, section_table)
    fig_year(mcq)
    fig_season_set(mcq)
    fig_position(mcq)
    fig_balance(bal_summary, patterns, mcq)
    fig_sequence(seq, trans[trans["exam"] == "合计"])
    fig_cloze(cloze_long, cloze_overall)
    fig_matching(match_letters, match_rel, match_summary)

    print("分析完成。输出目录：", OUT)
    print("总体：")
    print(overall[["分组", "样本量N", "A占比%", "B占比%", "C占比%", "D占比%", "卡方", "p值"]].to_string(index=False))
    print("\n关键检验：")
    print(tests_df[["检验项目", "卡方", "p值", "FDR_q"]].to_string(index=False))
    print("\n套内均衡：")
    print(bal_summary.to_string(index=False))
    print("\n序列：")
    print(seq[["exam", "section", "adjacencies", "observed_rate", "expected_rate", "p_perm"]].to_string(index=False))
    print("\n选词填空：")
    print(cloze_overall[["exam", "n", "chi2", "p", "mean_letter_idx"]].to_string(index=False))
    print("\n段落匹配：")
    print(match_summary.to_string(index=False))


if __name__ == "__main__":
    main()
