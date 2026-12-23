#!/usr/bin/env python3
"""Create a standalone, blind HTML preview of a pooled judge JSONL file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = Path("data/beir/arxiv_silver_synth/pools_cheap_judge_view.jsonl")
DEFAULT_OUTPUT = Path("data/beir/arxiv_silver_synth/pools_cheap_preview.html")


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blind pooled judge preview</title>
<style>
:root{color-scheme:light;--ink:#172033;--muted:#627089;--line:#dbe2ec;--paper:#f4f6fa;--card:#fff;--accent:#2558a8}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
header{position:sticky;top:0;background:#fffffff2;border-bottom:1px solid var(--line);backdrop-filter:blur(10px);padding:16px max(20px,calc((100vw - 1100px)/2));z-index:2}
h1{font-size:20px;margin:0 0 10px}.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap}select{font:inherit;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:white;color:var(--ink)}
main{max-width:1100px;margin:24px auto;padding:0 20px 48px}.query-box{padding:18px 20px;border:1px solid var(--line);border-radius:12px;background:var(--card);margin-bottom:16px}.query-box h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:0 0 6px}.query-box p{font-size:19px;margin:0}.candidate{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;margin:12px 0}.candidate-head{display:flex;align-items:center;gap:10px;margin-bottom:8px}.label{background:#e9f0ff;color:var(--accent);border-radius:6px;padding:3px 8px;font-weight:750;font-size:13px}.candidate h3{font-size:17px;margin:0}.abstract{white-space:pre-wrap;color:#354157;margin:8px 0 0}.empty{color:var(--muted)}
</style></head><body>
<header><h1>Blind pooled judge preview</h1><div class="controls"><label for="qid">Audit query</label><select id="qid"></select><span id="pool-count"></span></div></header>
<main><section class="query-box"><h2 id="query-id"></h2><p id="query-text"></p></section><section id="candidates"></section></main>
<script>
const rows=__POOL_DATA__;
const select=document.getElementById('qid');
const text=(tag,value,className)=>{const node=document.createElement(tag);if(className)node.className=className;node.textContent=value;return node;};
for(const row of rows){const option=document.createElement('option');option.value=row.qid;option.textContent=row.qid;select.append(option);}
function render(){const row=rows.find(item=>item.qid===select.value);const list=document.getElementById('candidates');list.replaceChildren();document.getElementById('query-id').textContent='Query '+row.qid;document.getElementById('query-text').textContent=row.query;document.getElementById('pool-count').textContent=row.candidates.length+' candidates';for(const candidate of row.candidates){const card=document.createElement('article');card.className='candidate';const head=document.createElement('div');head.className='candidate-head';head.append(text('span',candidate.label,'label'));head.append(text('h3',candidate.title||'(untitled)'));card.append(head);card.append(text('p',candidate.abstract||'(no abstract)','abstract'));list.append(card);}}
select.addEventListener('change',render);if(rows.length)render();
</script></body></html>"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = (ROOT / args.input).resolve()
    output_path = (ROOT / args.output).resolve()
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"{output_path} exists; pass --overwrite to replace it")
    rows = [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for row in rows:
        if set(row) != {"qid", "query", "candidates"}:
            raise ValueError("Input is not a blind judge view: unexpected top-level fields")
        if any(set(candidate) != {"label", "title", "abstract"} for candidate in row["candidates"]):
            raise ValueError("Input candidates must contain only label, title, and abstract")

    payload = json.dumps(rows, ensure_ascii=False)
    payload = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(PAGE.replace("__POOL_DATA__", payload), encoding="utf-8")
    print(f"Preview: {output_path}")
    print(f"Audit queries: {len(rows)}")


if __name__ == "__main__":
    main()
