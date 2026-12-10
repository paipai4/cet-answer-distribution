# Data source, attribution and content notice

## What this repository contains

This repository contains **derived aggregate statistics**, figures, a report, and the Python code used to produce them. It does **not** contain:

- CET-4/CET-6 exam questions, reading passages, listening transcripts or audio;
- the source SQLite database (`cet6.db`);
- per-question answer keys or full per-paper answer sequences.

## Source

The analysis was run against the seed question bank bundled with **CET-Practice v1.1.0**:

- Project: <https://github.com/o-Sakurajimamai-o/cet-practice>
- File: `_internal/seed/cet6.db`
- Coverage: CET-4 46 papers (2020–2026), CET-6 76 papers (2015–2026), 6,089 questions

The source project states that no single open-source license is assigned to its complete project or exam-material collection. Exam questions, reference explanations, audio and PDFs retain the rights of their respective owners. This repository therefore publishes only derived statistics and code, not the underlying materials.

## Answer keys

The question bank's answers come from third-party reference explanation PDFs, not from an official answer key. Of the 3,535 four-option objective questions, one is flagged as having a source disagreement (`cet4-2025-12-1:reading1:50`). Excluding it does not change the conclusions.

## License scope

The MIT license in this repository applies to the analysis code and the derived aggregate statistics created here. It does not grant any rights to CET exam content or to third-party answer explanations.

## Affiliation

This is an independent, non-commercial research/educational project. It is not affiliated with or endorsed by the National Education Examinations Authority (NEEA), the CET test designers, or the CET-Practice project.
