#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把主要统计表汇总成一个带格式的 Excel 工作簿。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"

SHEETS = [
    ("table01_overall.csv", "01 总体"),
    ("table02_section.csv", "02 级别×题型"),
    ("table03_listening_subtype.csv", "03 听力子题型"),
    ("table04_year.csv", "04 逐年"),
    ("table05_season.csv", "05 考次"),
    ("table06_set.csv", "06 套卷"),
    ("table07_position_reading.csv", "07 阅读题位"),
    ("table08_position_listening.csv", "08 听力题位"),
    ("table09_tests.csv", "09 全部检验"),
    ("table09b_position_permutation.csv", "10 题位置换"),
    ("table10_shares_ci.csv", "11 比例与CI"),
    ("table12_paper_balance_summary.csv", "12 套内均衡"),
    ("table13_balance_patterns.csv", "13 计数模式"),
    ("table14_sequence.csv", "14 答案序列"),
    ("table15_transition.csv", "15 转移矩阵"),
    ("table16_cloze_overall.csv", "16 选词填空"),
    ("table17_cloze_letters.csv", "17 选词字母"),
    ("table20_matching_letters.csv", "18 匹配字母"),
    ("table21_matching_relative.csv", "19 匹配位置"),
    ("table22_matching_summary.csv", "20 匹配汇总"),
    ("table00_missing_sections.csv", "21 缺失清单"),
    ("mcq_questions.csv", "22 客观题明细"),
    ("cloze_questions.csv", "23 选词填空明细"),
    ("matching_questions.csv", "24 匹配题明细"),
    ("table23_paper_index.csv", "25 试卷索引"),
    ("table24_answer_sequences.csv", "26 答案序列"),
]


RENAME = {
    "exam": "级别", "section": "题型", "papers": "套/篇数", "period": "时期",
    "mean_max_min": "平均极差", "pct_max_min_le1": "极差≤1占比",
    "mean_distinct": "平均不同字母数", "pct_all_four": "四字母齐全占比",
    "mean_repeat": "平均相邻重复", "pct_zero_repeat": "零重复占比",
    "top_pattern": "最常见模式", "top_pattern_share": "模式占比",
    "adjacencies": "相邻对数", "observed_repeats": "实际重复数",
    "observed_rate": "实际同答案率", "expected_repeats": "期望重复数",
    "expected_rate": "期望同答案率", "null_mean_rate": "零分布均值",
    "null_p2.5": "零分布2.5分位", "null_p97.5": "零分布97.5分位",
    "chi2": "卡方", "p": "p值", "p_perm": "置换p", "null_p95": "零分布95分位",
    "prev": "上一题", "next": "下一题", "count": "次数", "row_share": "行内占比",
    "letter": "字母", "share": "占比", "expected_share": "期望占比",
    "deviation_pp": "偏离pp", "expected_count": "期望题数",
    "raw_chi2": "原始字母卡方", "raw_mc_p": "蒙特卡洛p",
    "rel_chi2": "相对位置卡方", "rel_p": "相对位置p",
    "duplicate_letter_papers": "重复字母套数", "pct_duplicate_letter_papers": "重复字母套占比",
    "n_paragraphs": "段落数", "rel_bin": "相对位置档",
    "q_no": "题号", "q_index": "题内序号", "pos": "题位", "answer": "答案",
    "exam_type": "类型", "paper_key": "试卷", "year": "年份", "month": "月份",
    "set_no": "套", "section_label": "题型名", "status": "状态", "uid": "UID",
    "n": "N", "df": "自由度", "mean_letter_idx": "平均字母序号",
    "normalized_entropy": "归一化熵", "max_dev_pp": "最大偏离pp",
    "blank": "空位", "top_letter": "最常见字母",
    "letter_idx": "字母序号", "应有题数": "应有题数", "实际题数": "实际题数",
}

HEADER_FILL = PatternFill("solid", fgColor="1F3B57")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=10)
TITLE_FONT = Font(bold=True, size=14, color="1F3B57")
NOTE_FONT = Font(size=10, color="555555")
THIN = Side(style="thin", color="D9D4C8")
BORDER = Border(bottom=THIN)
WRAP = Alignment(vertical="top", wrap_text=True)
NUM_ALIGN = Alignment(horizontal="right", vertical="top")


def write_df(ws, df):
    ws.append(list(df.columns))
    for c in range(1, len(df.columns) + 1):
        cell = ws.cell(row=1, column=c)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    def clean(v):
        try:
            if pd.isna(v):
                return None
        except (TypeError, ValueError):
            pass
        if hasattr(v, "item"):
            try:
                return v.item()
            except (ValueError, AttributeError):
                pass
        return v

    for row in df.itertuples(index=False):
        ws.append([clean(v) for v in row])
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    # 列宽
    for idx, col in enumerate(df.columns, start=1):
        vals = [str(col)] + [str(v) for v in df[col].head(200).tolist() if v is not None]
        width = min(max(8, max(len(v) for v in vals) + 2), 34)
        ws.column_dimensions[get_column_letter(idx)].width = width
    # 数字格式：p 值、百分比
    for idx, col in enumerate(df.columns, start=1):
        letter = get_column_letter(idx)
        if "p值" in str(col) or str(col) == "p" or "FDR" in str(col) or "p_perm" in str(col):
            for cell in ws[letter][1:]:
                cell.number_format = "0.0000"
                cell.alignment = NUM_ALIGN
        elif "率" in str(col) or "占比" in str(col) or "%" in str(col):
            is_fraction = any(k in str(col) for k in ["同答案率", "零分布"])
            for cell in ws[letter][1:]:
                if isinstance(cell.value, (int, float)):
                    cell.number_format = "0.00%" if is_fraction else "0.00"
                cell.alignment = NUM_ALIGN
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.border = BORDER
            if cell.alignment.horizontal is None:
                cell.alignment = WRAP


PUBLIC = "--public" in sys.argv
EXCLUDE_PUBLIC = {"22 客观题明细", "23 选词填空明细", "24 匹配题明细", "26 答案序列"}
SHEETS_TO_WRITE = [x for x in SHEETS if not (PUBLIC and x[1] in EXCLUDE_PUBLIC)]

wb = Workbook()
ws = wb.active
ws.title = "00 索引"
ws["A1"] = "四六级答案选项分布 · 多口径统计"
ws["A1"].font = TITLE_FONT
ws["A3"] = "数据源"
ws["B3"] = "CET-Practice v1.1.0 题库 seed/cet6.db"
ws["A4"] = "样本"
ws["B4"] = "122 套（四级 46 / 六级 76），6,089 题"
ws["A5"] = "客观题"
ws["B5"] = "3,535 道四选一（听力 + 阅读篇章1 + 篇章2）"
ws["A6"] = "统计日期"
ws["B6"] = "2026-12-10"
ws["A8"] = "核心结论"
ws["A8"].font = Font(bold=True, size=12, color="1F3B57")
conclusions = [
    "1. 总体 A/B/C/D 接近 25%，四级/六级均无字母偏好（p=0.950 / 0.780）。",
    "2. 套内调平是最强规律：听力 78/95 套恰好 7/6/6/6；四级阅读 80.4% 的篇章四字母齐全。",
    "3. 答案键避免相邻同字母：听力相邻同答案率 8.1%–11.5%，随机期望约 22%。",
    "4. 题位效应只在四级阅读篇章1 的 2020–2023 局部显著，2024–2026 未复现。",
    "5. 年份、考次、套卷、听力子题型均无显著差异；选词填空 15 字母均匀。",
]
for i, text in enumerate(conclusions, start=9):
    ws.cell(row=i, column=1, value=text).font = NOTE_FONT
ws["A15"] = "工作表"
ws["A15"].font = Font(bold=True, size=12, color="1F3B57")
for i, (_, title) in enumerate(SHEETS_TO_WRITE, start=16):
    ws.cell(row=i, column=1, value=title).font = NOTE_FONT
ws.column_dimensions["A"].width = 62
ws.column_dimensions["B"].width = 48

for filename, title in SHEETS_TO_WRITE:
    path = OUT / filename
    if not path.exists():
        continue
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df.rename(columns={k: v for k, v in RENAME.items() if k in df.columns})
    section_map = {"listening": "听力", "reading1": "阅读篇章1", "reading2": "阅读篇章2",
                   "cloze": "选词填空", "matching": "段落匹配", "writing": "写作", "translation": "翻译"}
    if "题型" in df.columns:
        df["题型"] = df["题型"].map(lambda x: section_map.get(x, x))
    if "题型名" in df.columns:
        df["题型名"] = df["题型名"].map(lambda x: section_map.get(x, x))
    if "类型" in df.columns:
        df["类型"] = df["类型"].map({"cet4": "四级", "cet6": "六级"}).fillna(df["类型"])
    sh = wb.create_sheet(title[:31])
    write_df(sh, df)

target = OUT / ("cet-answer-distribution.xlsx" if PUBLIC else "四六级答案分布统计.xlsx")
wb.save(target)
print("工作簿已生成：", target)
print("工作表数：", len(wb.sheetnames))
