#!/usr/bin/env python3
"""Lightweight web UI for reviewing human_review_50.jsonl and saving JSONL annotations."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

DEFAULT_MERGED_INPUT = Path("data/beir/arxiv_silver_synth/human_review_50_merged.jsonl")
DEFAULT_RAW_INPUT = Path("data/beir/arxiv_silver_synth/human_review_50.jsonl")
DEFAULT_INPUT = DEFAULT_MERGED_INPUT if DEFAULT_MERGED_INPUT.exists() else DEFAULT_RAW_INPUT
DEFAULT_CORPUS = Path("data/beir/arxiv_silver_synth/corpus.jsonl")

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Human Review UI — JSONL Annotator</title>
  <style>
    :root {
      --bg: #f6f7fb;
      --surface: #ffffff;
      --surface-muted: #f1f5f9;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #475569;
      --subtle: #64748b;
      --primary: #2563eb;
      --primary-hover: #1d4ed8;
      --yes-bg: #dcfce7;
      --yes-border: #16a34a;
      --yes-text: #166534;
      --no-bg: #fee2e2;
      --no-border: #dc2626;
      --no-text: #991b1b;
      --warn-bg: #fef3c7;
      --warn-text: #92400e;
      --radius: 10px;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .topbar {
      position: sticky;
      top: 0;
      z-index: 20;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 12px 20px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .title-group h1 {
      margin: 0;
      font-size: 16px;
      font-weight: 700;
    }
    .title-group .paths {
      font-size: 12px;
      color: var(--subtle);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .stats-row {
      display: flex;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }
    .progress-wrap {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 13px;
      font-weight: 600;
    }
    .progress-bar {
      width: 140px;
      height: 8px;
      background: var(--surface-muted);
      border-radius: 999px;
      overflow: hidden;
      border: 1px solid var(--border);
    }
    .progress-fill {
      height: 100%;
      background: var(--primary);
      width: 0%;
      transition: width 0.2s ease;
    }
    .save-status {
      font-size: 12px;
      padding: 3px 8px;
      border-radius: 999px;
      background: var(--surface-muted);
      color: var(--muted);
    }
    .save-status.saved { background: var(--yes-bg); color: var(--yes-text); }
    .save-status.saving { background: var(--warn-bg); color: var(--warn-text); }
    .save-status.error { background: var(--no-bg); color: var(--no-text); }

    .layout {
      max-width: 1560px;
      margin: 18px auto;
      padding: 0 16px 32px;
      display: grid;
      grid-template-columns: 240px minmax(0, 1fr) 380px;
      gap: 16px;
      align-items: start;
    }
    @media (max-width: 1180px) {
      .layout { grid-template-columns: 240px minmax(0, 1fr); }
      .corpus-panel { grid-column: 1 / -1; position: static !important; max-height: 520px !important; }
    }
    @media (max-width: 820px) {
      .layout { grid-template-columns: 1fr; }
      .sidebar { position: static !important; max-height: 300px !important; }
    }
    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .sidebar, .corpus-panel {
      padding: 12px;
      position: sticky;
      top: 76px;
      max-height: calc(100vh - 96px);
      display: flex;
      flex-direction: column;
      gap: 10px;
      overflow: hidden;
    }
    .corpus-header, .corpus-search, .corpus-search-actions, .corpus-pager, .filters {
      flex-shrink: 0;
    }
    .corpus-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .corpus-header h2 {
      margin: 0;
      font-size: 14px;
      font-weight: 700;
    }
    .corpus-search {
      display: flex;
      gap: 6px;
    }
    .corpus-search input {
      flex: 1;
      min-width: 0;
      padding: 6px 8px;
      border: 1px solid var(--border);
      border-radius: 6px;
      font: inherit;
      font-size: 13px;
      color: var(--text);
    }
    .corpus-search-actions {
      display: flex;
      gap: 6px;
    }
    .btn-sm {
      padding: 5px 8px;
      font-size: 12px;
      border-radius: 6px;
    }
    .corpus-list {
      display: block;
      overflow-y: auto;
      padding-right: 4px;
      flex: 1 1 auto;
      min-height: 0;
    }
    .corpus-item {
      border: 1px solid var(--border);
      border-radius: 7px;
      background: #fff;
      margin-bottom: 6px;
    }
    .corpus-item:last-child {
      margin-bottom: 0;
    }
    .corpus-item.expanded {
      border-color: #93c5fd;
      background: #f8fafc;
    }
    .corpus-title-btn {
      width: 100%;
      text-align: left;
      padding: 9px 10px;
      border: none;
      border-radius: 7px;
      background: transparent;
      color: var(--text);
      font-size: 13px;
      font-weight: 500;
      line-height: 1.4;
      display: block;
      word-break: break-word;
    }
    .corpus-title-btn:hover {
      background: var(--surface-muted);
    }
    .corpus-item.expanded .corpus-title-btn {
      font-weight: 600;
      background: #eff6ff;
      border-bottom-left-radius: 0;
      border-bottom-right-radius: 0;
    }
    .corpus-abstract {
      padding: 8px 10px 10px;
      border-top: 1px solid var(--border);
      font-size: 12.5px;
      line-height: 1.55;
      color: var(--muted);
      white-space: pre-wrap;
      word-break: break-word;
    }
    .corpus-doc-meta {
      font-size: 11px;
      color: var(--subtle);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      margin-bottom: 4px;
    }
    .corpus-pager {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      font-size: 12px;
      color: var(--subtle);
      padding-top: 4px;
      border-top: 1px solid var(--border);
    }
    .filters {
      display: grid;
      gap: 8px;
    }
    .filters select {
      width: 100%;
      padding: 6px 8px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: var(--surface);
      font-size: 13px;
      color: var(--text);
    }
    .item-list {
      display: block;
      overflow-y: auto;
      padding-right: 4px;
      flex: 1 1 auto;
      min-height: 0;
    }
    .item-row {
      width: 100%;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 7px 9px;
      margin-bottom: 4px;
      border-radius: 6px;
      border: 1px solid transparent;
      background: transparent;
      cursor: pointer;
      text-align: left;
      font-size: 12px;
      color: var(--text);
    }
    .item-row:hover { background: var(--surface-muted); }
    .item-row.active {
      background: #eff6ff;
      border-color: #93c5fd;
      font-weight: 600;
    }
    .item-row .qid {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      color: var(--muted);
    }
    .dot {
      width: 9px;
      height: 9px;
      border-radius: 999px;
      flex-shrink: 0;
      background: #cbd5e1;
    }
    .dot.complete-yes { background: #16a34a; }
    .dot.complete-mixed { background: #dc2626; }
    .dot.partial { background: #f59e0b; }

    .main-card {
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }
    .meta-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }
    .badges {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: center;
    }
    .badge {
      font-size: 12px;
      padding: 3px 8px;
      border-radius: 6px;
      background: var(--surface-muted);
      color: var(--muted);
      border: 1px solid var(--border);
      font-weight: 500;
    }
    .badge strong { color: var(--text); }
    .badge a { color: var(--primary); text-decoration: none; }
    .badge a:hover { text-decoration: underline; }

    .nav-btns {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
    }
    button {
      font: inherit;
      cursor: pointer;
    }
    .btn {
      padding: 7px 12px;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      font-size: 13px;
      font-weight: 500;
    }
    .btn:hover:not(:disabled) { background: var(--surface-muted); }
    .btn:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn-primary {
      background: var(--primary);
      border-color: var(--primary);
      color: #fff;
    }
    .btn-primary:hover:not(:disabled) { background: var(--primary-hover); }

    .section-label {
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      font-weight: 700;
      color: var(--subtle);
      margin-bottom: 6px;
    }
    .query-box {
      background: #f8fafc;
      border: 1px solid var(--border);
      border-left: 4px solid var(--primary);
      border-radius: 8px;
      padding: 14px 16px;
      font-size: 17px;
      font-weight: 600;
      color: var(--text);
    }
    .paper-box {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 16px;
      background: #fff;
    }
    .paper-title {
      margin: 0 0 10px 0;
      font-size: 17px;
      font-weight: 700;
      color: var(--text);
    }
    .paper-abstract {
      margin: 0;
      font-size: 14.5px;
      line-height: 1.68;
      color: #1e293b;
      white-space: pre-wrap;
    }

    .model-review-box {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 14px;
      background: #f8fafc;
      display: grid;
      gap: 10px;
    }
    .model-review-header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .model-review-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 10px;
    }
    .judge-card {
      background: #fff;
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 10px 12px;
      display: grid;
      gap: 6px;
      align-content: start;
    }
    .judge-title {
      font-size: 12px;
      font-weight: 700;
      color: var(--text);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }
    .pill-row {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: center;
    }
    .pill {
      font-size: 11.5px;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface-muted);
      color: var(--muted);
    }
    .pill-yes {
      background: var(--yes-bg);
      border-color: var(--yes-border);
      color: var(--yes-text);
    }
    .pill-no {
      background: var(--no-bg);
      border-color: var(--no-border);
      color: var(--no-text);
    }
    .pill-warn {
      background: var(--warn-bg);
      border-color: #f59e0b;
      color: var(--warn-text);
    }
    .pill-info {
      background: #eff6ff;
      border-color: #93c5fd;
      color: #1d4ed8;
    }
    .note-quote {
      font-size: 12.5px;
      line-height: 1.5;
      color: var(--text);
      background: #f8fafc;
      border-left: 3px solid #cbd5e1;
      padding: 6px 8px;
      border-radius: 4px;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .note-empty {
      font-size: 12px;
      color: var(--subtle);
      font-style: italic;
    }
    .sidebar-tags {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      flex-shrink: 0;
    }
    .mini-tag {
      font-size: 10px;
      font-weight: 700;
      padding: 1px 5px;
      border-radius: 4px;
      text-transform: uppercase;
    }
    .mini-tag.disputed {
      background: var(--no-bg);
      color: var(--no-text);
    }
    .mini-tag.ext {
      background: var(--warn-bg);
      color: var(--warn-text);
    }
    .mini-tag.gem {
      background: #eff6ff;
      color: #1d4ed8;
    }

    .review-controls {
      border-top: 1px solid var(--border);
      padding-top: 16px;
      display: grid;
      gap: 14px;
    }
    .toggle-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 14px;
    }
    .control-group {
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
    }
    .choice-row {
      display: flex;
      gap: 8px;
      margin-top: 6px;
    }
    .choice-btn {
      flex: 1;
      padding: 9px 10px;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: var(--surface);
      font-size: 13px;
      font-weight: 600;
      color: var(--muted);
      transition: all 0.12s ease;
    }
    .choice-btn:hover { background: var(--surface-muted); }
    .choice-btn.selected-yes {
      background: var(--yes-bg);
      border-color: var(--yes-border);
      color: var(--yes-text);
    }
    .choice-btn.selected-no {
      background: var(--no-bg);
      border-color: var(--no-border);
      color: var(--no-text);
    }
    .choice-btn.clear-btn {
      flex: 0 0 auto;
      padding: 9px 12px;
      font-weight: 500;
    }
    textarea {
      width: 100%;
      min-height: 78px;
      padding: 10px 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      font: inherit;
      font-size: 14px;
      resize: vertical;
      color: var(--text);
    }
    textarea:focus {
      outline: 2px solid #93c5fd;
      border-color: var(--primary);
    }
    .shortcuts {
      font-size: 12px;
      color: var(--subtle);
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
    }
    kbd {
      background: var(--surface-muted);
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 1px 5px;
      font-size: 11px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .empty-state {
      padding: 40px 20px;
      text-align: center;
      color: var(--subtle);
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="title-group">
      <h1>Human Review UI</h1>
      <div class="paths" id="paths-label">Loading...</div>
    </div>
    <div class="stats-row">
      <div class="progress-wrap">
        <div class="progress-bar"><div class="progress-fill" id="progress-fill"></div></div>
        <span id="progress-text">0 / 0 reviewed</span>
      </div>
      <span class="save-status" id="save-status">Ready</span>
      <a class="btn" href="/api/export" download>Download JSONL</a>
    </div>
  </header>

  <main class="layout">
    <aside class="panel sidebar">
      <div class="filters">
        <select id="status-filter">
          <option value="all">Status: All</option>
          <option value="unreviewed">Status: Unreviewed</option>
          <option value="reviewed">Status: Reviewed</option>
          <option value="disputed">Merged: Disputed</option>
          <option value="gemini_only">Merged: Gemini Only</option>
          <option value="needs_ext">Needs External Check</option>
          <option value="has_gemini_notes">Has Gemini Notes</option>
          <option value="not_answerable">Answerable = No</option>
          <option value="not_best_match">Best Match = No</option>
        </select>
        <select id="style-filter">
          <option value="all">Style: All</option>
        </select>
      </div>
      <div class="item-list" id="item-list"></div>
    </aside>

    <section class="panel main-card" id="main-card">
      <div class="empty-state">Loading records...</div>
    </section>

    <aside class="panel corpus-panel">
      <div class="corpus-header">
        <h2>Corpus</h2>
        <span class="badge" id="corpus-count">Loading...</span>
      </div>
      <div class="corpus-search">
        <input type="text" id="corpus-search-input" placeholder="Search corpus titles..." />
      </div>
      <div class="corpus-search-actions">
        <button type="button" class="btn btn-sm" id="corpus-from-query-btn">Match Current Query</button>
        <button type="button" class="btn btn-sm" id="corpus-clear-btn">Clear</button>
      </div>
      <div class="corpus-list" id="corpus-list">
        <div class="empty-state">Loading corpus...</div>
      </div>
      <div class="corpus-pager">
        <button type="button" class="btn btn-sm" id="corpus-prev-btn" disabled>← Prev</button>
        <span id="corpus-page-info">-</span>
        <button type="button" class="btn btn-sm" id="corpus-next-btn" disabled>Next →</button>
      </div>
    </aside>
  </main>

  <script>
    const state = {
      items: [],
      filteredIndices: [],
      currentIndex: 0,
      statusFilter: "all",
      styleFilter: "all",
      notesTimer: null,
      corpusQuery: "",
      corpusOffset: 0,
      corpusLimit: 50,
      corpusTotalMatches: 0,
      corpusItems: [],
      corpusExpanded: new Set(),
      corpusDocs: {},
      corpusSearchTimer: null,
    };

    const statusEl = document.getElementById("save-status");
    const listEl = document.getElementById("item-list");
    const mainEl = document.getElementById("main-card");
    const statusFilterEl = document.getElementById("status-filter");
    const styleFilterEl = document.getElementById("style-filter");
    const corpusListEl = document.getElementById("corpus-list");
    const corpusCountEl = document.getElementById("corpus-count");
    const corpusSearchInputEl = document.getElementById("corpus-search-input");
    const corpusPageInfoEl = document.getElementById("corpus-page-info");
    const corpusPrevBtn = document.getElementById("corpus-prev-btn");
    const corpusNextBtn = document.getElementById("corpus-next-btn");

    function setSaveStatus(kind, text) {
      statusEl.className = "save-status " + kind;
      statusEl.textContent = text;
    }

    function isReviewed(item) {
      return typeof item.answerable === "boolean" && typeof item.target_is_best_match === "boolean";
    }

    function itemDotClass(item) {
      const a = item.answerable;
      const b = item.target_is_best_match;
      if (typeof a === "boolean" && typeof b === "boolean") {
        return a && b ? "complete-yes" : "complete-mixed";
      }
      if (typeof a === "boolean" || typeof b === "boolean" || (item.notes || "").trim()) {
        return "partial";
      }
      return "";
    }

    function escapeHtml(str) {
      return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function updateProgress() {
      const total = state.items.length;
      const reviewed = state.items.filter(isReviewed).length;
      const pct = total ? Math.round((reviewed / total) * 100) : 0;
      document.getElementById("progress-fill").style.width = pct + "%";
      document.getElementById("progress-text").textContent = `${reviewed} / ${total} reviewed`;
    }

    function applyFilters() {
      const sf = state.statusFilter;
      const stf = state.styleFilter;
      state.filteredIndices = [];
      state.items.forEach((item, idx) => {
        if (stf !== "all" && item.style !== stf) return;
        if (sf === "unreviewed" && isReviewed(item)) return;
        if (sf === "reviewed" && !isReviewed(item)) return;
        if (sf === "disputed" && item.label_source !== "disputed") return;
        if (sf === "gemini_only" && item.label_source !== "gemini_only_unreviewed") return;
        if (sf === "needs_ext" && !item.needs_external_check) return;
        if (sf === "has_gemini_notes" && !(item.gemini_notes || "").trim()) return;
        if (sf === "not_answerable" && item.answerable !== false) return;
        if (sf === "not_best_match" && item.target_is_best_match !== false) return;
        state.filteredIndices.push(idx);
      });
      if (!state.filteredIndices.includes(state.currentIndex)) {
        state.currentIndex = state.filteredIndices.length ? state.filteredIndices[0] : -1;
      }
    }

    function renderSidebar() {
      listEl.innerHTML = "";
      if (!state.filteredIndices.length) {
        const empty = document.createElement("div");
        empty.style.fontSize = "12px";
        empty.style.color = "var(--subtle)";
        empty.style.padding = "8px";
        empty.textContent = "No matching items.";
        listEl.appendChild(empty);
        return;
      }
      state.filteredIndices.forEach((idx) => {
        const item = state.items[idx];
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "item-row" + (idx === state.currentIndex ? " active" : "");
        const tags = [];
        if (item.label_source === "disputed") {
          tags.push(`<span class="mini-tag disputed" title="Disputed">dis</span>`);
        } else if (item.label_source === "gemini_only_unreviewed") {
          tags.push(`<span class="mini-tag gem" title="Gemini only">gem</span>`);
        }
        if (item.needs_external_check) {
          tags.push(`<span class="mini-tag ext" title="Needs external check">ext</span>`);
        }
        btn.innerHTML = `
          <span>#${idx + 1} <span class="qid">${escapeHtml(item.qid)}</span></span>
          <span class="sidebar-tags">${tags.join("")}<span class="dot ${itemDotClass(item)}"></span></span>
        `;
        btn.addEventListener("click", () => selectItem(idx));
        listEl.appendChild(btn);
      });
    }

    function formatBoolPill(label, value) {
      if (value === true) return `<span class="pill pill-yes">${escapeHtml(label)}: Yes</span>`;
      if (value === false) return `<span class="pill pill-no">${escapeHtml(label)}: No</span>`;
      return `<span class="pill">${escapeHtml(label)}: Unset</span>`;
    }

    function renderModelReviewSection(item) {
      const hasGemini =
        "gemini_answerable" in item ||
        "gemini_best_match" in item ||
        "gemini_notes" in item;
      const hasHuman =
        "human_answerable" in item ||
        "human_best_match" in item ||
        "human_notes" in item;
      if (!hasGemini && !hasHuman && !item.label_source) return "";

      const source = item.label_source || "";
      let sourceClass = "pill";
      if (source === "disputed") sourceClass = "pill pill-no";
      else if (source === "gemini+human_agree") sourceClass = "pill pill-yes";
      else if (source === "gemini_only_unreviewed") sourceClass = "pill pill-info";

      const geminiNotes = (item.gemini_notes || "").trim();
      const humanNotes = (item.human_notes || "").trim();

      return `
        <div class="model-review-box">
          <div class="model-review-header">
            <div class="pill-row">
              <span class="section-label" style="margin:0;">Gemini &amp; Prior Markings</span>
              ${source ? `<span class="${sourceClass}">${escapeHtml(source)}</span>` : ""}
              ${item.needs_external_check ? `<span class="pill pill-warn">needs_external_check</span>` : ""}
              ${item.human_flag_too_specific ? `<span class="pill pill-warn">too_specific</span>` : ""}
            </div>
            ${hasGemini ? `<button type="button" class="btn btn-sm" id="accept-gemini-btn">Use Gemini Marks</button>` : ""}
          </div>
          <div class="model-review-grid">
            ${hasGemini ? `
              <div class="judge-card">
                <div class="judge-title"><span>Gemini</span></div>
                <div class="pill-row">
                  ${formatBoolPill("Answerable", item.gemini_answerable)}
                  ${formatBoolPill("Best Match", item.gemini_best_match)}
                </div>
                ${geminiNotes
                  ? `<div class="note-quote">${escapeHtml(geminiNotes)}</div>`
                  : `<div class="note-empty">No Gemini notes.</div>`}
              </div>
            ` : ""}
            ${hasHuman ? `
              <div class="judge-card">
                <div class="judge-title"><span>Prior Human</span></div>
                <div class="pill-row">
                  ${formatBoolPill("Answerable", item.human_answerable)}
                  ${formatBoolPill("Best Match", item.human_best_match)}
                </div>
                ${humanNotes
                  ? `<div class="note-quote">${escapeHtml(humanNotes)}</div>`
                  : `<div class="note-empty">No prior human notes.</div>`}
              </div>
            ` : ""}
          </div>
        </div>
      `;
    }

    function renderMain() {
      if (state.currentIndex < 0 || state.currentIndex >= state.items.length) {
        mainEl.innerHTML = `<div class="empty-state">No item matches the current filter.</div>`;
        return;
      }
      const idx = state.currentIndex;
      const item = state.items[idx];
      const posInFilter = state.filteredIndices.indexOf(idx);
      const prevDisabled = posInFilter <= 0;
      const nextDisabled = posInFilter < 0 || posInFilter >= state.filteredIndices.length - 1;
      const docUrl = item.target_doc_id
        ? `https://arxiv.org/abs/${encodeURIComponent(item.target_doc_id)}`
        : null;

      mainEl.innerHTML = `
        <div class="meta-bar">
          <div class="badges">
            <span class="badge"><strong>#${idx + 1}</strong> / ${state.items.length}</span>
            <span class="badge">qid: <strong>${escapeHtml(item.qid)}</strong></span>
            <span class="badge">style: <strong>${escapeHtml(item.style)}</strong></span>
            <span class="badge">cat: <strong>${escapeHtml(item.primary_cat)}</strong></span>
            <span class="badge">doc: ${docUrl ? `<a href="${docUrl}" target="_blank" rel="noreferrer">${escapeHtml(item.target_doc_id)}</a>` : escapeHtml(item.target_doc_id)}</span>
            <span class="badge">title_jaccard: <strong>${escapeHtml(item.title_jaccard)}</strong></span>
            <span class="badge">abs_contain: <strong>${escapeHtml(item.abstract_containment)}</strong></span>
          </div>
          <div class="nav-btns">
            <button type="button" class="btn" id="prev-btn" ${prevDisabled ? "disabled" : ""}>← Prev</button>
            <button type="button" class="btn" id="next-btn" ${nextDisabled ? "disabled" : ""}>Next →</button>
            <button type="button" class="btn btn-primary" id="next-unreviewed-btn">Next Unreviewed</button>
          </div>
        </div>

        <div>
          <div class="section-label">Query</div>
          <div class="query-box">${escapeHtml(item.query)}</div>
        </div>

        <div class="paper-box">
          <div class="section-label">Target Paper</div>
          <h2 class="paper-title">${escapeHtml(item.target_title)}</h2>
          <p class="paper-abstract">${escapeHtml(item.target_abstract)}</p>
        </div>

        ${renderModelReviewSection(item)}

        <div class="review-controls">
          <div class="toggle-grid">
            <div class="control-group">
              <div class="section-label">Answerable</div>
              <div class="choice-row">
                <button type="button" class="choice-btn ${item.answerable === true ? "selected-yes" : ""}" data-field="answerable" data-value="true">Yes (true)</button>
                <button type="button" class="choice-btn ${item.answerable === false ? "selected-no" : ""}" data-field="answerable" data-value="false">No (false)</button>
                <button type="button" class="choice-btn clear-btn" data-field="answerable" data-value="null" title="Clear">Clear</button>
              </div>
            </div>

            <div class="control-group">
              <div class="section-label">Target Is Best Match</div>
              <div class="choice-row">
                <button type="button" class="choice-btn ${item.target_is_best_match === true ? "selected-yes" : ""}" data-field="target_is_best_match" data-value="true">Yes (true)</button>
                <button type="button" class="choice-btn ${item.target_is_best_match === false ? "selected-no" : ""}" data-field="target_is_best_match" data-value="false">No (false)</button>
                <button type="button" class="choice-btn clear-btn" data-field="target_is_best_match" data-value="null" title="Clear">Clear</button>
              </div>
            </div>
          </div>

          <div>
            <div class="section-label">Notes</div>
            <textarea id="notes-input" placeholder="Optional notes about query quality, ambiguity, or why the target paper is/isn't the best match...">${escapeHtml(item.notes || "")}</textarea>
          </div>

          <div class="shortcuts">
            <span><kbd>1</kbd>/<kbd>Y</kbd> Answerable Yes</span>
            <span><kbd>2</kbd>/<kbd>N</kbd> Answerable No</span>
            <span><kbd>3</kbd>/<kbd>B</kbd> Best Match Yes</span>
            <span><kbd>4</kbd>/<kbd>M</kbd> Best Match No</span>
            <span><kbd>G</kbd> Use Gemini Marks</span>
            <span><kbd>←</kbd>/<kbd>K</kbd> Prev</span>
            <span><kbd>→</kbd>/<kbd>J</kbd> Next</span>
            <span><kbd>U</kbd> Next Unreviewed</span>
            <span><kbd>E</kbd> Notes</span>
          </div>
        </div>
      `;

      document.getElementById("prev-btn").addEventListener("click", () => stepFiltered(-1));
      document.getElementById("next-btn").addEventListener("click", () => stepFiltered(1));
      document.getElementById("next-unreviewed-btn").addEventListener("click", jumpNextUnreviewed);
      document.getElementById("accept-gemini-btn")?.addEventListener("click", () => applyGeminiMarks(idx));

      mainEl.querySelectorAll(".choice-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const field = btn.dataset.field;
          const raw = btn.dataset.value;
          const value = raw === "true" ? true : raw === "false" ? false : null;
          setField(idx, field, value);
        });
      });

      const notesEl = document.getElementById("notes-input");
      notesEl.addEventListener("input", () => {
        item.notes = notesEl.value;
        scheduleNotesSave(idx);
      });
      notesEl.addEventListener("blur", () => {
        if (state.notesTimer) {
          clearTimeout(state.notesTimer);
          state.notesTimer = null;
        }
        persistItem(idx);
      });
    }

    function renderAll() {
      applyFilters();
      updateProgress();
      renderSidebar();
      renderMain();
    }

    function flushCurrentNotes() {
      if (state.notesTimer) {
        clearTimeout(state.notesTimer);
        state.notesTimer = null;
        if (state.currentIndex >= 0) {
          persistItem(state.currentIndex);
        }
      }
    }

    function selectItem(idx) {
      flushCurrentNotes();
      state.currentIndex = idx;
      renderSidebar();
      renderMain();
    }

    function stepFiltered(delta) {
      const pos = state.filteredIndices.indexOf(state.currentIndex);
      if (pos < 0) return;
      const nextPos = pos + delta;
      if (nextPos >= 0 && nextPos < state.filteredIndices.length) {
        selectItem(state.filteredIndices[nextPos]);
      }
    }

    function jumpNextUnreviewed() {
      flushCurrentNotes();
      const total = state.items.length;
      for (let offset = 1; offset <= total; offset++) {
        const idx = (Math.max(state.currentIndex, 0) + offset) % total;
        if (!isReviewed(state.items[idx])) {
          if (!state.filteredIndices.includes(idx)) {
            state.statusFilter = "all";
            state.styleFilter = "all";
            statusFilterEl.value = "all";
            styleFilterEl.value = "all";
            applyFilters();
          }
          state.currentIndex = idx;
          renderSidebar();
          renderMain();
          return;
        }
      }
      setSaveStatus("saved", "All items reviewed!");
    }

    function setField(idx, field, value) {
      state.items[idx][field] = value;
      updateProgress();
      renderSidebar();
      renderMain();
      persistItem(idx);
    }

    function applyGeminiMarks(idx) {
      const item = state.items[idx];
      if (!item) return;
      if ("gemini_answerable" in item) {
        item.answerable = item.gemini_answerable ?? null;
      }
      if ("gemini_best_match" in item) {
        item.target_is_best_match = item.gemini_best_match ?? null;
      }
      updateProgress();
      renderSidebar();
      renderMain();
      persistItem(idx);
    }

    function scheduleNotesSave(idx) {
      setSaveStatus("saving", "Saving...");
      if (state.notesTimer) clearTimeout(state.notesTimer);
      state.notesTimer = setTimeout(() => {
        state.notesTimer = null;
        persistItem(idx);
      }, 350);
    }

    async function persistItem(idx) {
      const item = state.items[idx];
      setSaveStatus("saving", "Saving...");
      try {
        const resp = await fetch("/api/save", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            index: idx,
            qid: item.qid,
            answerable: item.answerable,
            target_is_best_match: item.target_is_best_match,
            notes: item.notes ?? "",
          }),
        });
        if (!resp.ok) {
          throw new Error(await resp.text());
        }
        const data = await resp.json();
        setSaveStatus("saved", `Saved (${data.reviewed}/${data.total})`);
      } catch (err) {
        console.error(err);
        setSaveStatus("error", "Save failed");
      }
    }

    statusFilterEl.addEventListener("change", () => {
      state.statusFilter = statusFilterEl.value;
      renderAll();
    });

    styleFilterEl.addEventListener("change", () => {
      state.styleFilter = styleFilterEl.value;
      renderAll();
    });

    document.addEventListener("keydown", (e) => {
      const activeTag = document.activeElement?.tagName;
      if (activeTag === "TEXTAREA" || activeTag === "INPUT" || activeTag === "SELECT") {
        if (e.key === "Escape") {
          document.activeElement.blur();
        }
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const idx = state.currentIndex;
      if (idx < 0) return;

      const key = e.key.toLowerCase();
      if (key === "1" || key === "y") {
        e.preventDefault();
        setField(idx, "answerable", true);
      } else if (key === "2" || key === "n") {
        e.preventDefault();
        setField(idx, "answerable", false);
      } else if (key === "3" || key === "b") {
        e.preventDefault();
        setField(idx, "target_is_best_match", true);
      } else if (key === "4" || key === "m") {
        e.preventDefault();
        setField(idx, "target_is_best_match", false);
      } else if (e.key === "ArrowLeft" || key === "k") {
        e.preventDefault();
        stepFiltered(-1);
      } else if (e.key === "ArrowRight" || key === "j") {
        e.preventDefault();
        stepFiltered(1);
      } else if (key === "u") {
        e.preventDefault();
        jumpNextUnreviewed();
      } else if (key === "g") {
        e.preventDefault();
        applyGeminiMarks(idx);
      } else if (key === "e") {
        e.preventDefault();
        document.getElementById("notes-input")?.focus();
      }
    });

    async function fetchCorpus() {
      const params = new URLSearchParams({
        q: state.corpusQuery,
        offset: String(state.corpusOffset),
        limit: String(state.corpusLimit),
      });
      const resp = await fetch("/api/corpus?" + params.toString());
      const data = await resp.json();
      if (!data.available) {
        corpusCountEl.textContent = "Unavailable";
        corpusListEl.innerHTML = `<div class="empty-state">Corpus file not found.</div>`;
        corpusPageInfoEl.textContent = "-";
        corpusPrevBtn.disabled = true;
        corpusNextBtn.disabled = true;
        return;
      }
      state.corpusItems = data.items || [];
      state.corpusTotalMatches = data.total_matches || 0;
      corpusCountEl.textContent = state.corpusQuery.trim()
        ? `${state.corpusTotalMatches.toLocaleString()} / ${data.total.toLocaleString()}`
        : `${data.total.toLocaleString()} docs`;
      renderCorpusList();
    }

    function renderCorpusList() {
      corpusListEl.innerHTML = "";
      if (!state.corpusItems.length) {
        corpusListEl.innerHTML = `<div class="empty-state" style="padding:20px 10px;">No matching titles.</div>`;
      } else {
        state.corpusItems.forEach((doc) => {
          const isOpen = state.corpusExpanded.has(doc.id);
          const wrap = document.createElement("div");
          wrap.className = "corpus-item" + (isOpen ? " expanded" : "");

          const titleBtn = document.createElement("button");
          titleBtn.type = "button";
          titleBtn.className = "corpus-title-btn";
          titleBtn.textContent = doc.title || "(untitled)";
          titleBtn.addEventListener("click", () => toggleCorpusDoc(doc.id));
          wrap.appendChild(titleBtn);

          if (isOpen) {
            const absDiv = document.createElement("div");
            absDiv.className = "corpus-abstract";
            const cached = state.corpusDocs[doc.id];
            if (!cached) {
              absDiv.textContent = "Loading abstract...";
            } else if (cached.error) {
              absDiv.textContent = "Failed to load abstract.";
            } else {
              absDiv.innerHTML = `<div class="corpus-doc-meta">id: ${escapeHtml(cached.id)}</div>${escapeHtml(cached.abstract || "(No abstract)")}`;
            }
            wrap.appendChild(absDiv);
          }
          corpusListEl.appendChild(wrap);
        });
      }

      const start = state.corpusTotalMatches ? state.corpusOffset + 1 : 0;
      const end = Math.min(state.corpusOffset + state.corpusItems.length, state.corpusTotalMatches);
      corpusPageInfoEl.textContent = `${start}-${end} of ${state.corpusTotalMatches.toLocaleString()}`;
      corpusPrevBtn.disabled = state.corpusOffset <= 0;
      corpusNextBtn.disabled = state.corpusOffset + state.corpusLimit >= state.corpusTotalMatches;
    }

    async function toggleCorpusDoc(docId) {
      if (state.corpusExpanded.has(docId)) {
        state.corpusExpanded.delete(docId);
        renderCorpusList();
        return;
      }
      state.corpusExpanded.add(docId);
      renderCorpusList();
      if (!state.corpusDocs[docId]) {
        try {
          const resp = await fetch("/api/corpus/doc?id=" + encodeURIComponent(docId));
          if (!resp.ok) throw new Error(await resp.text());
          state.corpusDocs[docId] = await resp.json();
        } catch (err) {
          console.error(err);
          state.corpusDocs[docId] = { error: true };
        }
        renderCorpusList();
      }
    }

    corpusSearchInputEl.addEventListener("input", () => {
      state.corpusQuery = corpusSearchInputEl.value;
      state.corpusOffset = 0;
      if (state.corpusSearchTimer) clearTimeout(state.corpusSearchTimer);
      state.corpusSearchTimer = setTimeout(() => {
        fetchCorpus().catch(console.error);
      }, 200);
    });

    document.getElementById("corpus-from-query-btn").addEventListener("click", () => {
      const item = state.items[state.currentIndex];
      if (!item) return;
      corpusSearchInputEl.value = item.query || "";
      state.corpusQuery = corpusSearchInputEl.value;
      state.corpusOffset = 0;
      fetchCorpus().catch(console.error);
    });

    document.getElementById("corpus-clear-btn").addEventListener("click", () => {
      corpusSearchInputEl.value = "";
      state.corpusQuery = "";
      state.corpusOffset = 0;
      fetchCorpus().catch(console.error);
    });

    corpusPrevBtn.addEventListener("click", () => {
      state.corpusOffset = Math.max(0, state.corpusOffset - state.corpusLimit);
      fetchCorpus().catch(console.error);
    });

    corpusNextBtn.addEventListener("click", () => {
      if (state.corpusOffset + state.corpusLimit < state.corpusTotalMatches) {
        state.corpusOffset += state.corpusLimit;
        fetchCorpus().catch(console.error);
      }
    });

    async function init() {
      const resp = await fetch("/api/items");
      const data = await resp.json();
      state.items = data.items || [];
      document.getElementById("paths-label").textContent =
        `${data.input_path} -> ${data.output_path}`;

      const styles = [...new Set(state.items.map((x) => x.style).filter(Boolean))].sort();
      styles.forEach((style) => {
        const opt = document.createElement("option");
        opt.value = style;
        opt.textContent = `Style: ${style}`;
        styleFilterEl.appendChild(opt);
      });

      const firstUnreviewed = state.items.findIndex((x) => !isReviewed(x));
      state.currentIndex = firstUnreviewed >= 0 ? firstUnreviewed : 0;
      renderAll();
      setSaveStatus("saved", "Loaded");
      fetchCorpus().catch(console.error);
    }

    init().catch((err) => {
      console.error(err);
      mainEl.innerHTML = `<div class="empty-state">Failed to load items: ${escapeHtml(err.message)}</div>`;
      setSaveStatus("error", "Load failed");
    });
  </script>
</body>
</html>
"""


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def normalize_bool_or_none(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if val is None:
        return None
    if isinstance(val, str):
        lower = val.strip().lower()
        if lower in {"true", "yes", "y", "1"}:
            return True
        if lower in {"false", "no", "n", "0"}:
            return False
    return None


class ReviewStore:
    """Thread-safe store backing the JSONL review dataset and output file."""

    def __init__(self, input_path: Path, output_path: Path) -> None:
        self.input_path = input_path
        self.output_path = output_path
        self.lock = threading.Lock()
        self.items = load_jsonl(input_path)
        for item in self.items:
            if "notes" not in item:
                item["notes"] = str(item.get("human_notes") or "")
        self._merge_existing_output()

    def _merge_existing_output(self) -> None:
        if not self.output_path.exists():
            return
        saved_by_qid: dict[str, dict[str, Any]] = {}
        for rec in load_jsonl(self.output_path):
            qid = rec.get("qid")
            if qid is not None:
                saved_by_qid[str(qid)] = rec
        for item in self.items:
            saved = saved_by_qid.get(str(item.get("qid")))
            if saved:
                item["answerable"] = normalize_bool_or_none(saved.get("answerable"))
                item["target_is_best_match"] = normalize_bool_or_none(
                    saved.get("target_is_best_match")
                )
                if "notes" in saved:
                    item["notes"] = str(saved.get("notes") or "")
                elif "human_notes" in saved:
                    item["notes"] = str(saved.get("human_notes") or "")

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "input_path": str(self.input_path),
                "output_path": str(self.output_path),
                "items": list(self.items),
            }

    def update_item(
        self,
        index: int,
        qid: str | None,
        answerable: Any,
        target_is_best_match: Any,
        notes: str,
    ) -> dict[str, int]:
        with self.lock:
            if not (0 <= index < len(self.items)):
                raise IndexError("Item index out of range")
            item = self.items[index]
            if qid is not None and item.get("qid") != qid:
                raise ValueError("Item qid mismatch")
            item["answerable"] = normalize_bool_or_none(answerable)
            item["target_is_best_match"] = normalize_bool_or_none(
                target_is_best_match
            )
            item["notes"] = str(notes or "")
            write_jsonl_atomic(self.output_path, self.items)
            reviewed = sum(
                1
                for rec in self.items
                if isinstance(rec.get("answerable"), bool)
                and isinstance(rec.get("target_is_best_match"), bool)
            )
            return {"reviewed": reviewed, "total": len(self.items)}

    def export_jsonl_bytes(self) -> bytes:
        with self.lock:
            content = "".join(
                json.dumps(rec, ensure_ascii=False) + "\n" for rec in self.items
            )
            return content.encode("utf-8")


class CorpusStore:
    """Byte-offset index over corpus.jsonl for fast title search and lazy abstract loading."""

    STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "how", "in", "into", "is", "it", "of", "on", "or", "the", "to",
        "using", "via", "what", "when", "where", "which", "with",
    }

    def __init__(self, corpus_path: Path | None) -> None:
        self.corpus_path = corpus_path
        self.lock = threading.Lock()
        self.available = bool(corpus_path and corpus_path.exists())
        self.entries: list[tuple[str, str, str, int]] = []
        self.offsets_by_id: dict[str, int] = {}
        if self.available and corpus_path is not None:
            self._build_index(corpus_path)

    def _build_index(self, corpus_path: Path) -> None:
        with corpus_path.open("rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                rec = json.loads(line)
                doc_id = str(rec.get("_id") or rec.get("id") or "")
                title = str(rec.get("title") or "").strip()
                if doc_id:
                    self.offsets_by_id[doc_id] = offset
                self.entries.append((doc_id, title, title.lower(), offset))

    def search(self, query: str, offset: int = 0, limit: int = 50) -> dict[str, Any]:
        if not self.available:
            return {
                "available": False,
                "total": 0,
                "total_matches": 0,
                "offset": offset,
                "limit": limit,
                "items": [],
            }
        q = query.strip().lower()
        offset = max(0, offset)
        limit = max(1, min(limit, 200))

        if not q:
            slice_entries = self.entries[offset : offset + limit]
            return {
                "available": True,
                "total": len(self.entries),
                "total_matches": len(self.entries),
                "offset": offset,
                "limit": limit,
                "items": [{"id": doc_id, "title": title} for doc_id, title, _, _ in slice_entries],
            }

        raw_tokens = re.findall(r"[a-z0-9]+", q)
        tokens = [t for t in raw_tokens if len(t) > 1 and t not in self.STOPWORDS]
        if not tokens:
            tokens = raw_tokens

        scored: list[tuple[int, int]] = []
        phrase_bonus = len(tokens) + 1
        for idx, (_, _, title_lower, _) in enumerate(self.entries):
            if q in title_lower:
                scored.append((phrase_bonus, idx))
                continue
            if tokens:
                hits = sum(1 for tok in tokens if tok in title_lower)
                if hits > 0:
                    scored.append((hits, idx))

        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        page = scored[offset : offset + limit]
        items = [
            {"id": self.entries[idx][0], "title": self.entries[idx][1]}
            for _, idx in page
        ]
        return {
            "available": True,
            "total": len(self.entries),
            "total_matches": len(scored),
            "offset": offset,
            "limit": limit,
            "items": items,
        }

    def get_doc(self, doc_id: str) -> dict[str, Any] | None:
        if not self.available or self.corpus_path is None:
            return None
        offset = self.offsets_by_id.get(doc_id)
        if offset is None:
            return None
        with self.lock:
            with self.corpus_path.open("rb") as f:
                f.seek(offset)
                line = f.readline()
        if not line:
            return None
        rec = json.loads(line)
        return {
            "id": str(rec.get("_id") or rec.get("id") or doc_id),
            "title": str(rec.get("title") or "").strip(),
            "abstract": str(rec.get("text") or rec.get("abstract") or "").strip(),
        }


def make_handler(store: ReviewStore, corpus: CorpusStore) -> type[BaseHTTPRequestHandler]:
    class ReviewHandler(BaseHTTPRequestHandler):
        def _send_bytes(
            self,
            status: HTTPStatus,
            body: bytes,
            content_type: str,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for key, val in extra_headers.items():
                    self.send_header(key, val)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, body, "application/json; charset=utf-8")

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            if path == "/":
                self._send_bytes(
                    HTTPStatus.OK,
                    HTML_PAGE.encode("utf-8"),
                    "text/html; charset=utf-8",
                )
            elif path == "/api/items":
                self._send_json(HTTPStatus.OK, store.snapshot())
            elif path == "/api/corpus":
                q = qs.get("q", [""])[0]
                try:
                    offset = int(qs.get("offset", ["0"])[0])
                    limit = int(qs.get("limit", ["50"])[0])
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid offset/limit"})
                    return
                self._send_json(HTTPStatus.OK, corpus.search(q, offset=offset, limit=limit))
            elif path == "/api/corpus/doc":
                doc_id = qs.get("id", [""])[0]
                if not doc_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing id"})
                    return
                doc = corpus.get_doc(doc_id)
                if doc is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Document not found"})
                    return
                self._send_json(HTTPStatus.OK, doc)
            elif path == "/api/export":
                filename = html.escape(store.output_path.name)
                self._send_bytes(
                    HTTPStatus.OK,
                    store.export_jsonl_bytes(),
                    "application/x-ndjson; charset=utf-8",
                    {"Content-Disposition": f'attachment; filename="{filename}"'},
                )
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path != "/api/save":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                stats = store.update_item(
                    index=int(payload["index"]),
                    qid=payload.get("qid"),
                    answerable=payload.get("answerable"),
                    target_is_best_match=payload.get("target_is_best_match"),
                    notes=payload.get("notes", ""),
                )
                self._send_json(HTTPStatus.OK, {"ok": True, **stats})
            except (KeyError, ValueError, IndexError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)}
                )

        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output quiet unless debugging.
            return

    return ReviewHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch a local web UI to review human_review_50.jsonl."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Input JSONL path (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL path (default: <input stem>_marked.jsonl)",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help=f"Corpus JSONL path (default: <input dir>/corpus.jsonl or {DEFAULT_CORPUS})",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind")
    parser.add_argument("--port", type=int, default=8765, help="Port to bind")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open a browser window",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise SystemExit(f"Input file not found: {args.input}")

    output_path = (
        args.output
        if args.output is not None
        else args.input.with_name(f"{args.input.stem}_marked.jsonl")
    )
    corpus_path = args.corpus if args.corpus is not None else args.input.parent / "corpus.jsonl"
    if args.corpus is None and not corpus_path.exists() and DEFAULT_CORPUS.exists():
        corpus_path = DEFAULT_CORPUS

    store = ReviewStore(args.input, output_path)
    corpus = CorpusStore(corpus_path)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store, corpus))
    url = f"http://{args.host}:{args.port}"
    print(f"Human Review UI running at {url}")
    print(f"Input : {args.input}")
    print(f"Output: {output_path}")
    print(f"Corpus: {corpus_path} ({len(corpus.entries)} docs)" if corpus.available else f"Corpus: not found ({corpus_path})")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
