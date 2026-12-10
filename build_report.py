#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把统计结果与图表组装成单文件 HTML 报告。"""
from __future__ import annotations

import base64
import html
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
STATS = json.loads((OUT / "stats.json").read_text(encoding="utf-8"))


def esc(x):
    return html.escape(str(x))


def fmt_p(p):
    try:
        p = float(p)
    except (TypeError, ValueError):
        return "—"
    if math.isnan(p):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def pcell(p):
    try:
        sig = float(p) < 0.05
    except (TypeError, ValueError):
        sig = False
    return f'<span class="p {"sig" if sig else "ns"}">{fmt_p(p)}</span>'


def pct(x, digits=1):
    try:
        return f"{float(x):.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def num(x, digits=1):
    try:
        return f"{float(x):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def img_tag(name, alt, caption=""):
    path = OUT / name
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    cap = f"<figcaption>{caption}</figcaption>" if caption else ""
    return f'<figure><img src="data:image/png;base64,{data}" alt="{esc(alt)}">{cap}</figure>'


def table(headers, rows, aligns=None, cls=""):
    if aligns is None:
        aligns = ["left"] + ["right"] * (len(headers) - 1)
    head = "".join(f'<th class="{a}">{h}</th>' for h, a in zip(headers, aligns))
    body = []
    for row in rows:
        cells = "".join(f'<td class="{a}">{c}</td>' for c, a in zip(row, aligns))
        body.append(f"<tr>{cells}</tr>")
    return f'<div class="table-wrap"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
overall = STATS["overall"]
section = [r for r in STATS["section"] if r["分组"].startswith(("四级", "六级"))]
listen_sub = STATS["listen_subtype"]
balance = STATS["balance_summary"]
seq = STATS["sequence"]
cloze = STATS["cloze_overall"]
matching = STATS["matching_summary"]
perm = STATS["position_permutation"]
coverage = STATS["coverage"]

SECTION_LABEL = {"listening": "听力", "reading1": "阅读篇章1", "reading2": "阅读篇章2"}


def perm_get(exam, sec, period="全期"):
    for r in perm:
        if r["exam"] == exam and r["section"] == sec and r["period"] == period:
            return r
    return {}


# ---------------------------------------------------------------------------
# 各表
# ---------------------------------------------------------------------------
overall_rows = []
for r in overall:
    cls = "total-row" if r["分组"] == "合计" else ""
    overall_rows.append([
        f'<span class="{cls}">{esc(r["分组"])}</span>', f'{int(r["样本量N"]):,}',
        num(r["A占比%"]), num(r["B占比%"]), num(r["C占比%"]), num(r["D占比%"]),
        num(r["卡方"], 2), pcell(r["p值"]), f'{num(r["最大偏离pp"], 2)} pp',
    ])
overall_table = table(
    ["分组", "N", "A %", "B %", "C %", "D %", "χ²", "p", "最大偏离"],
    overall_rows, ["left", "right", "right", "right", "right", "right", "right", "right", "right"],
)

section_rows = []
for r in section:
    section_rows.append([
        esc(r["分组"]), f'{int(r["样本量N"]):,}',
        num(r["A占比%"]), num(r["B占比%"]), num(r["C占比%"]), num(r["D占比%"]),
        num(r["卡方"], 2), pcell(r["p值"]),
    ])
section_table = table(
    ["分组", "N", "A %", "B %", "C %", "D %", "χ²", "p"],
    section_rows, ["left", "right", "right", "right", "right", "right", "right", "right"],
)

sub_rows = []
for r in listen_sub:
    sub_rows.append([
        esc(r["分组"]), f'{int(r["样本量N"]):,}',
        num(r["A占比%"]), num(r["B占比%"]), num(r["C占比%"]), num(r["D占比%"]),
        pcell(r["p值"]),
    ])
sub_table = table(
    ["听力子题型", "N", "A %", "B %", "C %", "D %", "p"],
    sub_rows, ["left", "right", "right", "right", "right", "right", "right"],
)

bal_rows = []
for r in balance:
    bal_rows.append([
        esc(r["exam"]), esc(SECTION_LABEL[r["section"]]), f'{int(r["papers"])}',
        num(r["mean_max_min"], 2), pct(r["pct_max_min_le1"]),
        pct(r["pct_all_four"]), f'{num(r["mean_repeat"], 2)}',
        pct(r["pct_zero_repeat"]), esc(r["top_pattern"]),
        pct(r["top_pattern_share"]),
    ])
bal_table = table(
    ["级别", "板块", "套/篇数", "平均极差", "极差≤1", "四字母齐全", "平均相邻重复", "零重复", "最常见模式", "模式占比"],
    bal_rows, ["left", "left", "right", "right", "right", "right", "right", "right", "left", "right"],
)

seq_rows = []
for r in seq:
    seq_rows.append([
        esc(r["exam"]), esc(SECTION_LABEL[r["section"]]), f'{int(r["adjacencies"]):,}',
        pct(r["observed_rate"] * 100), pct(r["expected_rate"] * 100),
        pcell(r["p_perm"]),
    ])
seq_table = table(
    ["级别", "板块", "相邻对数", "实际同答案率", "随机期望", "置换 p"],
    seq_rows, ["left", "left", "right", "right", "right", "right"],
)

perm_rows = []
for exam in ["四级", "六级"]:
    for sec in ["listening", "reading1", "reading2"]:
        full = perm_get(exam, sec, "全期")
        if not full:
            continue
        if exam == "四级":
            a = perm_get(exam, sec, "2020–2023")
            b = perm_get(exam, sec, "2024–2026")
            perm_rows.append([
                esc(exam), esc(SECTION_LABEL[sec]), num(full["chi2"], 2),
                pcell(full["p_perm"]), pcell(a.get("p_perm")), pcell(b.get("p_perm")),
            ])
        else:
            perm_rows.append([
                esc(exam), esc(SECTION_LABEL[sec]), num(full["chi2"], 2),
                pcell(full["p_perm"]), "—", "—",
            ])
perm_table = table(
    ["级别", "板块", "χ²", "全期置换 p", "四级 2020–23", "四级 2024–26"],
    perm_rows, ["left", "left", "right", "right", "right", "right"],
)

cloze_rows = []
for r in cloze:
    cloze_rows.append([
        esc(r["exam"]), f'{int(r["n"]):,}', num(r["chi2"], 2), pcell(r["p"]),
        num(r["mean_letter_idx"], 2), f'{num(r["max_dev_pp"], 2)} pp',
    ])
cloze_table = table(
    ["级别", "N", "χ²（df=14）", "p", "平均字母序号", "最大偏离"],
    cloze_rows, ["left", "right", "right", "right", "right", "right"],
)

match_rows = []
for r in matching:
    match_rows.append([
        esc(r["exam"]), f'{int(r["papers"])}', f'{int(r["answers"]):,}',
        num(r["raw_chi2"], 2), pcell(r["raw_mc_p"]),
        num(r["rel_chi2"], 2), pcell(r["rel_p"]),
        pct(r["pct_duplicate_letter_papers"]),
    ])
match_table = table(
    ["级别", "套数", "答案数", "原始字母 χ²", "蒙特卡洛 p", "相对位置 χ²", "相对位置 p", "出现重复字母的套"],
    match_rows, ["left", "right", "right", "right", "right", "right", "right", "right"],
)

cov_rows = []
for r in coverage:
    cov_rows.append([
        esc(r["级别"]), esc(r["年份范围"]), f'{int(r["套数"])}', f'{int(r["题目总数"]):,}',
        f'{int(r["有听力套数"])}', f'{int(r["有选词填空套数"])}', f'{int(r["有阅读套数"])}',
    ])
cov_table = table(
    ["级别", "年份", "套数", "题目", "有听力", "有选词填空", "有阅读"],
    cov_rows, ["left", "left", "right", "right", "right", "right", "right"],
)

overview_table = table(
    ["#", "口径", "分组方式", "结论"],
    [
        ["1", "考试级别", "四级 / 六级", "无差异（p = 0.913）"],
        ["2", "题型", "听力 / 阅读篇章1 / 阅读篇章2", "无显著差异；六级阅读1 A 29.1% 但 p = 0.128"],
        ["3", "听力子题型", "新闻 / 长对话 / 篇章 / 讲座", "全部均匀（p = 0.74–0.98）"],
        ["4", "年份", "2015–2026", "无趋势（p ≈ 1.000）"],
        ["5", "考次", "6 月 / 12 月 / 加考", "无差异（p = 0.993–0.999）"],
        ["6", "套卷", "第 1 / 2 / 3 套", "无差异（阅读口径 p = 0.996–0.997）"],
        ["7", "题位", "篇章内 1–5 / 听力每 5 题", "仅四级阅读篇章1 早期局部显著，近期消失"],
        ["8", "套内均衡", "每套 A/B/C/D 计数", "极强：7/6/6/6、2/1/1/1 占主导"],
        ["9", "答案序列", "相邻两题是否同字母", "显著低于随机：避免连续同字母"],
        ["10", "其他题型", "选词填空 / 段落匹配", "选词填空均匀；段落匹配校正后不显著"],
    ],
    ["right", "left", "left", "left"],
)

# ---------------------------------------------------------------------------
# 正文
# ---------------------------------------------------------------------------
HTML = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>四六级答案选项分布 · 多口径统计分析</title>
<style>
:root {{
  --bg: #f5f2ec;
  --paper: #fffdf8;
  --ink: #1c1c1a;
  --muted: #6d6a62;
  --line: #ddd8cc;
  --accent: #2e5c8a;
  --accent2: #b96336;
  --green: #4e7351;
}}
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; }}
body {{
  margin: 0; background: var(--bg); color: var(--ink);
  font-family: "Microsoft YaHei", "PingFang SC", "Hiragino Sans GB", sans-serif;
  font-size: 15px; line-height: 1.8;
  -webkit-font-smoothing: antialiased;
}}
.wrap {{ max-width: 1120px; margin: 0 auto; padding: 0 26px; }}
.hero {{
  padding: 66px 0 38px; border-bottom: 1px solid var(--line);
  background:
    radial-gradient(900px 380px at 82% -10%, rgba(46,92,138,.10), transparent 60%),
    radial-gradient(700px 320px at 8% 0%, rgba(185,99,54,.08), transparent 55%);
}}
.eyebrow {{
  display: inline-flex; align-items: center; gap: 10px;
  font-size: 12px; letter-spacing: .18em; text-transform: uppercase;
  color: var(--accent); font-weight: 700;
}}
.eyebrow::before {{ content: ""; width: 26px; height: 2px; background: var(--accent); display: inline-block; }}
h1 {{
  margin: 18px 0 14px; font-size: clamp(34px, 5.2vw, 60px); line-height: 1.12;
  letter-spacing: -.02em; font-weight: 800;
}}
h1 span {{ color: var(--accent); }}
.lede {{ max-width: 790px; margin: 0 0 26px; font-size: 17px; color: #49473f; }}
.meta {{ display: flex; flex-wrap: wrap; gap: 10px 26px; color: var(--muted); font-size: 13px; }}
.meta b {{ color: var(--ink); font-weight: 700; }}
.hero-stats {{
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0; margin-top: 34px; border-top: 2px solid var(--ink);
}}
.hero-stat {{ padding: 16px 18px 0 0; }}
.hero-stat + .hero-stat {{ padding-left: 18px; border-left: 1px solid var(--line); }}
.hero-stat .v {{ font-family: Georgia, "Times New Roman", serif; font-size: 34px; line-height: 1.1; font-weight: 700; }}
.hero-stat .k {{ margin-top: 4px; color: var(--muted); font-size: 12.5px; }}
nav.toc {{
  position: sticky; top: 0; z-index: 20; background: rgba(245,242,236,.92);
  backdrop-filter: blur(10px); border-bottom: 1px solid var(--line);
}}
nav.toc .wrap {{ display: flex; gap: 4px; overflow-x: auto; padding-top: 8px; padding-bottom: 8px; }}
nav.toc a {{
  flex: 0 0 auto; color: #4b4942; text-decoration: none; font-size: 12.5px;
  padding: 5px 10px; border-radius: 999px;
}}
nav.toc a:hover {{ background: #e9e4d9; color: var(--ink); }}
main {{ padding: 10px 0 70px; }}
section {{ padding: 46px 0 8px; border-bottom: 1px solid var(--line); scroll-margin-top: 54px; }}
section:last-of-type {{ border-bottom: 0; }}
h2 {{
  margin: 0 0 6px; font-size: 28px; line-height: 1.3; letter-spacing: -.01em;
  display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap;
}}
.tag {{
  font-family: Georgia, serif; font-size: 12px; letter-spacing: .08em;
  color: var(--accent); border: 1px solid currentColor; border-radius: 999px;
  padding: 2px 9px; font-weight: 700; white-space: nowrap;
}}
.sub {{ margin: 0 0 22px; color: var(--muted); max-width: 860px; }}
h3 {{ margin: 28px 0 10px; font-size: 18px; }}
p {{ margin: 10px 0; }}
.lead {{ font-size: 16.5px; }}
strong {{ font-weight: 700; }}
.small {{ font-size: 12.8px; color: var(--muted); }}
.kpis {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin: 24px 0 8px; }}
.kpi {{
  background: var(--paper); border: 1px solid var(--line); padding: 18px 18px 15px;
  position: relative; overflow: hidden;
}}
.kpi::after {{
  content: ""; position: absolute; left: 0; top: 0; width: 3px; height: 100%;
  background: var(--accent); opacity: .8;
}}
.kpi.alt::after {{ background: var(--accent2); }}
.kpi .n {{ font-family: Georgia, "Times New Roman", serif; font-size: 30px; font-weight: 700; line-height: 1.15; }}
.kpi .t {{ margin-top: 4px; font-weight: 700; font-size: 13.5px; }}
.kpi .d {{ margin-top: 5px; color: var(--muted); font-size: 12.5px; line-height: 1.6; }}
figure {{
  margin: 24px 0; background: var(--paper); border: 1px solid var(--line);
  padding: 12px 12px 8px;
}}
figure img {{ width: 100%; height: auto; display: block; }}
figcaption {{ padding: 9px 4px 3px; color: var(--muted); font-size: 12.3px; line-height: 1.6; }}
.table-wrap {{ width: 100%; overflow-x: auto; margin: 16px 0 6px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; background: transparent; }}
th {{
  text-align: left; font-weight: 700; color: #44423c; border-bottom: 1.5px solid var(--ink);
  padding: 8px 8px; white-space: nowrap;
}}
td {{ border-bottom: 1px solid var(--line); padding: 7px 8px; vertical-align: top; }}
tr:hover td {{ background: rgba(46,92,138,.035); }}
th.right, td.right {{ text-align: right; font-variant-numeric: tabular-nums; }}
th.left, td.left {{ text-align: left; }}
.total-row {{ font-weight: 700; }}
.p {{ font-variant-numeric: tabular-nums; white-space: nowrap; }}
.p.sig {{ color: #a33a2c; font-weight: 700; }}
.p.ns {{ color: #5f5c54; }}
.callout {{
  background: var(--paper); border: 1px solid var(--line); border-left: 3px solid var(--accent);
  padding: 15px 18px; margin: 20px 0;
}}
.callout.warn {{ border-left-color: var(--accent2); }}
.callout .h {{ font-weight: 700; margin-bottom: 4px; }}
ul, ol {{ margin: 10px 0; padding-left: 22px; }}
li {{ margin: 6px 0; }}
.grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 22px; align-items: start; }}
.note {{ color: var(--muted); font-size: 12.5px; }}
.filelist {{ columns: 2; column-gap: 28px; font-size: 13px; }}
.filelist a {{ color: var(--accent); text-decoration: none; }}
.filelist a:hover {{ text-decoration: underline; }}
footer {{ padding: 28px 0 50px; color: var(--muted); font-size: 12.5px; }}
@media (max-width: 820px) {{
  .hero {{ padding-top: 44px; }}
  .hero-stats {{ grid-template-columns: 1fr 1fr; }}
  .hero-stat:nth-child(3) {{ border-left: 0; padding-left: 0; }}
  .kpis {{ grid-template-columns: 1fr 1fr; }}
  .grid2 {{ grid-template-columns: 1fr; }}
  .filelist {{ columns: 1; }}
}}
@media (max-width: 520px) {{
  .wrap {{ padding: 0 16px; }}
  .kpis {{ grid-template-columns: 1fr; }}
  .hero-stats {{ grid-template-columns: 1fr; }}
  .hero-stat + .hero-stat {{ border-left: 0; padding-left: 0; border-top: 1px solid var(--line); }}
  h2 {{ font-size: 24px; }}
  body {{ font-size: 14px; }}
}}
@media print {{
  nav.toc {{ display: none; }}
  body {{ background: #fff; }}
  section {{ break-inside: avoid; }}
  figure {{ break-inside: avoid; }}
}}
</style>
</head>
<body>

<header class="hero">
  <div class="wrap">
    <div class="eyebrow">CET-4 / CET-6 · Answer Key Distribution</div>
    <h1>四六级答案选项分布<br><span>多口径统计分析</span></h1>
    <p class="lede">把 122 套四六级真题的正确答案拆成 3,535 个 A/B/C/D，再从考试级别、题型、年份、考次、套卷、题位、套内均衡与答案序列等口径逐层切开。结论不是“哪个字母更常对”，而是答案键是怎么被设计出来的。</p>
    <div class="meta">
      <span>数据源：<b>CET-Practice v1.1.0 题库</b></span>
      <span>样本：<b>122 套 / 6,089 题</b></span>
      <span>统计日期：<b>2026-12-10</b></span>
      <span>显著性水平：<b>α = 0.05，BH-FDR 校正</b></span>
    </div>
    <div class="hero-stats">
      <div class="hero-stat"><div class="v">122</div><div class="k">套真题（四级 46 / 六级 76）</div></div>
      <div class="hero-stat"><div class="v">3,535</div><div class="k">道四选一客观题</div></div>
      <div class="hero-stat"><div class="v">10</div><div class="k">个统计口径</div></div>
      <div class="hero-stat"><div class="v">0</div><div class="k">个稳定的“字母偏好”</div></div>
    </div>
  </div>
</header>

<nav class="toc" aria-label="目录">
  <div class="wrap">
    <a href="#findings">先看结论</a>
    <a href="#scope">数据边界</a>
    <a href="#overall">总体</a>
    <a href="#section">题型</a>
    <a href="#year">年份 / 考次 / 套卷</a>
    <a href="#position">题位</a>
    <a href="#balance">套内均衡</a>
    <a href="#sequence">答案序列</a>
    <a href="#other">选词填空 / 段落匹配</a>
    <a href="#conclusion">结论与启示</a>
    <a href="#method">方法</a>
  </div>
</nav>

<main class="wrap">

<section id="findings">
  <h2>先看结论 <span class="tag">TL;DR</span></h2>
  <p class="lead">如果只记一句话：<strong>四六级答案键没有全局字母偏好，真正稳定的是“每套内部调平”和“尽量避免连续两题同字母”。</strong></p>
  <div class="kpis">
    <div class="kpi">
      <div class="n">25.0%</div>
      <div class="t">总体几乎完美四分</div>
      <div class="d">四级 A/B/C/D = 25.3 / 25.3 / 24.4 / 25.0；六级 = 25.9 / 24.3 / 24.6 / 25.2。均匀性 p = 0.950 / 0.780。</div>
    </div>
    <div class="kpi alt">
      <div class="n">82.1%</div>
      <div class="t">听力套内 7/6/6/6</div>
      <div class="d">95 套有听力的卷子里，78 套的 A/B/C/D 计数恰好是 7/6/6/6；独立随机出现该模式的概率只有 2.9%。</div>
    </div>
    <div class="kpi">
      <div class="n">8.1%</div>
      <div class="t">四级听力相邻同答案率</div>
      <div class="d">随机排列期望约 22.1%；六级听力 11.5%，也远低于期望（p &lt; 0.001）。</div>
    </div>
    <div class="kpi alt">
      <div class="n">80.4%</div>
      <div class="t">四级阅读四字母齐全</div>
      <div class="d">每篇 5 题里 A–D 全部出现；独立随机只有约 23.4%。六级篇章 64.3%–77.1%。</div>
    </div>
    <div class="kpi">
      <div class="n">&lt;0.001 → 0.837</div>
      <div class="t">题位效应没有复现</div>
      <div class="d">四级阅读篇章1 的题位效应只在 2020–2023 显著（置换 p = 0.0005），2024–2026 完全消失（p = 0.837）。</div>
    </div>
    <div class="kpi alt">
      <div class="n">p = 0.94 / 0.34</div>
      <div class="t">选词填空 15 字母均匀</div>
      <div class="d">四级、六级都没有字母偏好；115/115 套都是 10 个不同字母。段落匹配校正后也不显著。</div>
    </div>
  </div>
  <div class="callout">
    <div class="h">为什么“总体 25%”不是随机？</div>
    如果每套题的答案只是独立随机，25 题听力里出现 7/6/6/6 的概率只有 2.9%，5 题阅读四字母齐全只有 23.4%。实际听力 82.1%、四级阅读 80.4%，说明答案键在每套内部被<strong>人工调平</strong>过。总体均匀是调平的结果，不是可用来蒙题的随机波动。
  </div>
</section>

<section id="scope">
  <h2>数据边界：这份报告统计了什么 <span class="tag">SCOPE</span></h2>
  <p>数据来自 <code>CET-Practice/_internal/seed/cet6.db</code>（v1.1.0 Windows 包）。库内只有四级与六级，没有考研英语；用户练习记录表为空，因此本报告不涉及作答数据，只分析题目与答案键。</p>
  {cov_table}
  <p class="small">题目构成：四选一客观题 3,535 道（听力 2,375 + 阅读篇章1 580 + 阅读篇章2 580）；选词填空 1,150 道（15 选 10）；段落匹配 1,160 道；写作 122 道、翻译 122 道不计入选项分布。</p>
  <div class="callout warn">
    <div class="h">三个必须说明的数据缺口</div>
    <ul>
      <li><strong>六级有 27 套没有听力</strong>（绝大多数是第 3 套或特殊场次），7 套没有选词填空，6 套只剩写作/翻译。统计按实际可用题量计算，不做插补；套卷口径因此只用阅读部分，避免“第 3 套缺听力”混杂结论。</li>
      <li><strong>答案来自第三方参考解析 PDF</strong>，不是官方唯一答案。库内 3,535 道客观题中仅 1 道标记“来源有分歧”：<code>cet4-2025-12-1:reading1:50</code>（答案 C）。剔除后四级总体 p 从 0.950 变为 0.940，阅读篇章1 p 从 0.820 变为 0.778，结论不变。</li>
      <li><strong>题目不是独立样本</strong>：同一套内答案被调平，题与题负相关。因此列联表卡方 p 值只作描述；题位与序列另做了“保持每套计数”的置换检验。</li>
    </ul>
  </div>
</section>

<section id="overall">
  <h2>口径一：四级 vs 六级 <span class="tag">LEVEL</span></h2>
  <p class="lead">四个字母各自接近 25%，最大偏离不到 1 个百分点；四级与六级的答案分布也没有差异（级别 × 答案 χ² = 0.53，p = 0.913）。</p>
  {img_tag("fig01_overall.png", "四级与六级 A/B/C/D 占比柱状图", "四级 N=1,610，六级 N=1,925；虚线为理论均匀 25%。误差可忽略，两个级别几乎重合。")}
  {overall_table}
  <p>B+C 合计：四级 49.75%，六级 48.94%，合计 49.31%——<strong>没有“B/C 合计过半”的蒙题红利</strong>。A 与 D 合计略高于一半，但差距同样在抽样误差内。</p>
</section>

<section id="section">
  <h2>口径二：题型与听力子题型 <span class="tag">SECTION</span></h2>
  <p>把听力、阅读篇章1、阅读篇章2 分开后，唯一“看起来显眼”的格子是<strong>六级阅读篇章1：A 29.1%、D 20.3%</strong>，相差 8.9 个百分点。但 χ² = 5.68、p = 0.128，BH-FDR 后 q = 0.885；在 350 题的样本量下，A 的 95% CI 为 24.6%–34.1%，D 为 16.4%–24.8%，区间仍然交叠。它更像抽样波动，而不是稳定的“六级阅读偏爱 A”。</p>
  {img_tag("fig02_section.png", "分级别分题型答案热力图", "行为级别 × 题型，列为 A–D；括号内为题数。颜色以 25% 为中心，红高蓝低。")}
  {section_table}
  <h3>听力再细分：新闻 / 长对话 / 篇章 / 讲座</h3>
  <p>四级听力分为新闻报道、长对话、听力篇章；六级分为长对话、听力篇章、讲座/讲话。六个子题型的均匀性检验 p 值在 0.74–0.98 之间，<strong>没有任何一个子题型偏向某个字母</strong>。</p>
  {sub_table}
</section>

<section id="year">
  <h2>口径三至五：年份、考次、套卷 <span class="tag">TIME</span></h2>
  <p class="lead">年份、考次、套卷三个口径全部“稳得发平”：没有哪一年偏 C，没有 12 月偏 B，也没有第 3 套更容易出现某个字母。</p>
  {img_tag("fig03_year.png", "四级和六级逐年答案占比折线图", "四级 2020–2026、六级 2015–2026；虚线为 25%。底部小字为当年题数。年份 × 答案独立性：四级 p = 0.9999，六级 p = 1.000。")}
  <div class="grid2">
    <div>
      <h3>年份与时期</h3>
      <ul>
        <li>四级年份 × 答案：χ² = 3.32，p = 0.9999；时期 × 答案 p = 0.909。</li>
        <li>六级年份 × 答案：χ² = 2.99，p = 1.000；时期 × 答案 p = 0.994。</li>
        <li>2020 年的 7 月、9 月特殊场次题量小（四级 245 题、六级 160 题），但分布同样接近 25%。</li>
      </ul>
    </div>
    <div>
      <h3>考次与套卷</h3>
      <ul>
        <li>6 月 vs 12 月：四级 p = 0.9993，六级 p = 0.9928。</li>
        <li>第 1/2/3 套（仅阅读，避免六级第 3 套缺听力）：四级 p = 0.997，六级 p = 0.996。</li>
        <li>“某月/某套答案有规律”在本库中没有证据。</li>
      </ul>
    </div>
  </div>
  {img_tag("fig04_season_set.png", "考次与套卷答案热力图", "左：6 月 vs 12 月；右：第 1/2/3 套（只统计阅读篇章1+2）。")}
</section>

<section id="position">
  <h2>口径六：题位效应 <span class="tag">POSITION</span></h2>
  <p class="lead">题位是整份报告里唯一出现“统计显著”的地方，但它<strong>没有在近期复现</strong>，因此不能当作规律使用。</p>
  <p>按篇章内第 1–5 题做 5×4 列联表，四级阅读篇章1 的 χ² = 38.08、p &lt; 0.001；但题位在同一套内并不独立，改用<strong>保持每套答案计数的套内置换检验</strong>后，全期 p = 0.0015，仍然显著。继续按时期拆开：2020–2023 年 p = 0.0005，2024–2026 年 p = 0.837。也就是说，这个效应只存在于早期，近三年完全消失。</p>
  <p>四级阅读篇章2 的列联表 p = 0.021，但更稳健的置换检验 p = 0.052，只能算边缘；六级两篇的置换 p 分别为 0.479 和 0.743，听力为 0.83 和 0.82，均不显著。</p>
  {img_tag("fig05_position.png", "听力每5题与阅读篇章内题位的答案热力图", "左侧为听力每 5 题一块；右侧四张热力图为四级/六级阅读篇章1/2 的篇章内第 1–5 题。标题中的 p 为 5×4 列联表 p。")}
  {perm_table}
  <div class="callout warn">
    <div class="h">正确解读</div>
    2020–2023 年四级阅读篇章1 确实出现了一些很偏的单元格（例如第 2 题 B 17/31、第 5 题 D 16/31），但这是事后观察到的局部现象，且 2024–2026 没有复现。把它当成“四级阅读最后一题选 D”的口诀，风险远大于收益。
  </div>
</section>

<section id="balance">
  <h2>口径七：套内均衡 <span class="tag">BALANCE</span></h2>
  <p class="lead">这是整份报告最强的结构信号：答案键不是“总体上均匀”，而是“每一套内部都被调平”。</p>
  <p>听力 25 题里，95 套有听力的卷子中有 <strong>78 套（82.1%）</strong>的 A/B/C/D 计数恰好是 <strong>7/6/6/6</strong>；四级 87.0% 的套、六级 77.6% 的套都是这个模式。独立随机抽 25 题，出现该模式的概率只有 <strong>2.9%</strong>。阅读每篇 5 题，四级 80.4% 的篇章是 2/1/1/1，六级篇章 1 为 64.3%、篇章 2 为 77.1%；独立随机下“四字母齐全”只有 <strong>23.4%</strong>，实际四级 80.4%、六级 64.3%–77.1%。</p>
  {img_tag("fig06_balance.png", "套内答案计数模式与四字母齐全比例", "上：听力/阅读套内计数模式；下：套内极差 ≤1 的比例、阅读四字母齐全比例。")}
  {bal_table}
  <p>这张表解释了一个常见误解：<strong>总体 25% 的均匀，并不等于题目答案是随机排列的</strong>。恰恰相反，命题或答案整理环节在每套内部做了明显调平，才把总体拉回 25%。因此，任何“按字母频率蒙题”的策略，长期都没有优势。</p>
</section>

<section id="sequence">
  <h2>口径八：答案序列 <span class="tag">SEQUENCE</span></h2>
  <p class="lead">除了调平，答案键还有第二个明显约束：<strong>尽量避免连续两题同字母</strong>。</p>
  <p>如果只把每套计数调平、顺序随机，听力相邻两题同答案的期望约为 22%，阅读约为 12%–14%。实际值：四级听力 <strong>8.1%</strong>、六级听力 <strong>11.5%</strong>；四级阅读 <strong>3.3%</strong>；六级阅读1 11.8%（p = 0.099，不显著）、阅读2 8.2%（p = 0.0025）。转移矩阵的对角线只有 7.7%–9.9%，非对角线 27%–34%，视觉上非常直观。</p>
  {img_tag("fig07_sequence.png", "相邻同答案率与答案转移矩阵", "左：实际相邻同答案率 vs 保持每套计数的随机排列期望；右：上一题→下一题的转移矩阵（行内占比）。")}
  {seq_table}
  <p>对考生来说，这最多是一个“检查提示”：如果连续多题选了同一个字母，可以回看；但<strong>不能因为“连着三个 B 不可能”就改答案</strong>。命题人可以避免相邻重复，却不会保证你的答案分布符合调平。</p>
</section>

<section id="other">
  <h2>口径九至十：选词填空与段落匹配 <span class="tag">OTHERS</span></h2>
  <h3>选词填空：15 个字母完全均匀</h3>
  <p>1,150 个空覆盖 A–O 十五个字母。四级 χ² = 6.76、p = 0.944；六级 χ² = 15.65、p = 0.335；平均字母序号 6.88 / 6.52（A=0、O=14，期望 7）。115/115 套都是 <strong>10 个不同字母</strong>，没有一套重复使用同一个词——这是“15 选 10”题型结构决定的，不是答案偏好。</p>
  {img_tag("fig08_cloze.png", "选词填空 A–O 字母分布", "四级 N=460，六级 N=690；虚线为 15 个字母的均匀期望 6.67%。")}
  {cloze_table}
  <h3>段落匹配：原始字母的“偏前”是结构效应</h3>
  <p>直接看原始字母，A–J 明显多、M–O 少、P–R 极少。但每套的段落数在 9–18 之间，不能直接比较原始计数。按每套段落数构造期望后，四级 p = 0.855、六级 p = 0.858；按答案在文中的相对位置分五档，四级 p = 0.343、六级 p = 0.212，<strong>都不显著</strong>。表面上的“答案偏前”主要是段落数量结构造成的。</p>
  {img_tag("fig09_matching.png", "段落匹配原始字母分布与相对位置偏差", "左：原始字母占比；右：实际占比 − 随机期望（百分点）。正值表示偏前，负值表示偏后。")}
  {match_table}
  <p>另外，四级 19.6%、六级 11.4% 的套出现重复使用同一段落字母（同一篇里两个题选同一个字母）。这可能是原卷允许重复，也可能是答案整理误差；不影响“没有稳定位置偏好”的结论。</p>
</section>

<section id="conclusion">
  <h2>结论与备考启示 <span class="tag">TAKEAWAY</span></h2>
  <div class="grid2">
    <div>
      <h3>三个稳定结论</h3>
      <ol>
        <li><strong>没有全局字母偏好。</strong>四级、六级、各题型、各年份、各考次、各套卷都接近 25%；“C 位玄学”“B/C 合计更多”在本库不成立。</li>
        <li><strong>套内调平是最强规律。</strong>听力 82.1% 的卷子恰好 7/6/6/6；四级阅读 80.4% 的篇章四字母齐全。总体均匀是调平的结果。</li>
        <li><strong>答案键避免相邻同字母。</strong>听力相邻同答案率只有 8.1%–11.5%，远低于随机期望 22%；四级阅读只有 3.3%。</li>
      </ol>
    </div>
    <div>
      <h3>三个“不要”</h3>
      <ol>
        <li><strong>不要按字母频率蒙题。</strong>答案键被调平后，任何固定字母策略的长期期望都回到 25%。</li>
        <li><strong>不要套用题位口诀。</strong>四级阅读篇章1 的题位效应只在 2020–2023 出现，2024–2026 已消失；篇章2 的显著性在置换检验下也只是边缘。</li>
        <li><strong>不要用“连续同字母不可能”改答案。</strong>这是命题层面的统计规律，不是判断你答案对错的依据。</li>
      </ol>
    </div>
  </div>
  <div class="callout">
    <div class="h">如果一定要给一条可操作的检查规则</div>
    阅读每篇 5 题通常覆盖多个字母：四级 80.4%、六级 64.3%–77.1% 的篇章 A–D 四字母齐全。如果你的答案连续 3 题以上都是同一个字母，值得回看；但请以文中定位和选项比对为准，不要单纯为了“字母分布”改答案。
  </div>
  <h3>口径总览</h3>
  {overview_table}
</section>

<section id="method">
  <h2>方法、复现与文件 <span class="tag">METHOD</span></h2>
  <h3>统计方法</h3>
  <ul>
    <li><strong>均匀性：</strong>对 A–D（或 A–O）做卡方拟合优度检验；比例给出 Wilson 95% 置信区间。</li>
    <li><strong>组间差异：</strong>考试级别 × 答案、年份 × 答案、考次 × 答案、套卷 × 答案、题位 × 答案均用列联表卡方；同一张表内用 BH-FDR 控制多重比较。</li>
    <li><strong>题位稳健性：</strong>保持每套答案计数，仅在套内打乱题序，重复 2,000 次得到置换 p；这避免了“同套答案不独立”导致列联表 p 偏小。</li>
    <li><strong>序列：</strong>保持每套计数做 2,000 次套内随机排列，比较相邻同答案数；同时给出解析期望与转移矩阵。</li>
    <li><strong>套内均衡基线：</strong>用 200,000 次多项分布模拟，计算“恰好 7/6/6/6”和“5 题四字母齐全”的随机概率。</li>
    <li><strong>段落匹配：</strong>按每套实际段落数构造每个字母的期望频数；原始字母用 3,000 次蒙特卡洛检验，相对位置按 5 等分档做卡方。</li>
  </ul>
  <h3>局限</h3>
  <ul>
    <li>答案来自第三方参考解析，不是官方答案；本报告描述的是“这个题库的答案键”，不是官方命题的唯一事实。</li>
    <li>题目在同一套内被调平，不满足独立同分布；所有 p 值都应视为描述性证据，尤其是题位和年份这类组间比较。</li>
    <li>六级缺听力的 27 套集中在第 3 套/特殊场次，套卷口径已改用阅读规避；但听力子题型仍只覆盖有听力的 95 套。</li>
    <li>特殊场次（3 月、7 月、9 月）题量小，未单独做推断统计，只并入“加考”描述。</li>
  </ul>
  <h3>复现</h3>
  <p>在 <code>E:\\dsh\\四六级\\analysis</code> 下运行：</p>
  <pre><code>python analyze.py         # 重新生成全部 CSV / PNG / stats.json
python build_report.py    # 重新生成本报告
python build_workbook.py  # 重新生成 Excel 工作簿</code></pre>
  <h3>文件索引</h3>
  <p><a href="四六级答案分布统计.xlsx"><strong>四六级答案分布统计.xlsx</strong></a> · 26 张统计表 + 索引，带筛选、冻结窗格与格式</p>
  <div class="filelist">
    <a href="table00_coverage.csv">table00_coverage.csv</a> · 覆盖与完整性<br>
    <a href="table00_missing_sections.csv">table00_missing_sections.csv</a> · 缺失板块清单<br>
    <a href="table01_overall.csv">table01_overall.csv</a> · 总体分布<br>
    <a href="table02_section.csv">table02_section.csv</a> · 级别 × 题型<br>
    <a href="table03_listening_subtype.csv">table03_listening_subtype.csv</a> · 听力子题型<br>
    <a href="table04_year.csv">table04_year.csv</a> · 逐年<br>
    <a href="table05_season.csv">table05_season.csv</a> · 考次<br>
    <a href="table06_set.csv">table06_set.csv</a> · 套卷<br>
    <a href="table07_position_reading.csv">table07_position_reading.csv</a> · 阅读题位<br>
    <a href="table08_position_listening.csv">table08_position_listening.csv</a> · 听力题位<br>
    <a href="table09_tests.csv">table09_tests.csv</a> · 全部检验<br>
    <a href="table09b_position_permutation.csv">table09b_position_permutation.csv</a> · 题位置换检验<br>
    <a href="table10_shares_ci.csv">table10_shares_ci.csv</a> · 比例与 CI<br>
    <a href="table11_paper_balance_detail.csv">table11_paper_balance_detail.csv</a> · 套内明细<br>
    <a href="table12_paper_balance_summary.csv">table12_paper_balance_summary.csv</a> · 套内汇总<br>
    <a href="table13_balance_patterns.csv">table13_balance_patterns.csv</a> · 计数模式<br>
    <a href="table14_sequence.csv">table14_sequence.csv</a> · 序列<br>
    <a href="table15_transition.csv">table15_transition.csv</a> · 转移矩阵<br>
    <a href="table16_cloze_overall.csv">table16_cloze_overall.csv</a> · 选词填空<br>
    <a href="table17_cloze_letters.csv">table17_cloze_letters.csv</a> · 选词填空字母<br>
    <a href="table18_cloze_year.csv">table18_cloze_year.csv</a> · 选词填空逐年<br>
    <a href="table19_cloze_position.csv">table19_cloze_position.csv</a> · 选词填空空位<br>
    <a href="table20_matching_letters.csv">table20_matching_letters.csv</a> · 匹配原始字母<br>
    <a href="table21_matching_relative.csv">table21_matching_relative.csv</a> · 匹配相对位置<br>
    <a href="table22_matching_summary.csv">table22_matching_summary.csv</a> · 匹配汇总<br>
    <a href="table23_paper_index.csv">table23_paper_index.csv</a> · 试卷索引（各板块题量）<br>
  </div>
  <p class="note">图表文件：fig00–fig09（PNG，170 dpi）。报告为单文件 HTML，图表已内嵌，可直接分享。逐题答案明细（<code>mcq_questions.csv</code>、<code>cloze_questions.csv</code>、<code>matching_questions.csv</code>、<code>table24_answer_sequences.csv</code>）含完整答案键，默认只在本机生成，不随公开仓库发布。</p>
</section>

</main>

<footer>
  <div class="wrap">
    四六级答案选项分布 · 多口径统计分析 · 2026-12-10 · 基于 CET-Practice v1.1.0 题库（122 套 / 6,089 题）<br>
    统计口径与代码见 <code>analysis/analyze.py</code>，原始数据见 <code>analysis/output/</code>。
  </div>
</footer>

</body>
</html>
"""

(OUT / "report.html").write_text(HTML, encoding="utf-8")
print("报告已生成：", OUT / "report.html")
print("大小：", round((OUT / "report.html").stat().st_size / 1024 / 1024, 2), "MB")
