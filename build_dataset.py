import json
import os
import random
import re
from collections import defaultdict

import pyarrow as pa
import pyarrow.parquet as pq

JSON_PATH = "./dataset/arxiv-metadata-oai-snapshot.json"  # update if needed
OUT_DIR = "./dataset/processed"
FULL_OUT = os.path.join(OUT_DIR, "corpus_clean.parquet")
SUBSET_OUT = os.path.join(OUT_DIR, "subset_150k.parquet")

SUBSET_SIZE = 150_000
BATCH_SIZE = 100_000
SEED = 42

os.makedirs(OUT_DIR, exist_ok=True)
year_re = re.compile(r"\b(19\d{2}|20\d{2})\b")

SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("title", pa.string()),
        ("abstract", pa.string()),
        ("year", pa.int16()),
        ("primary_cat", pa.string()),
        ("split", pa.string()),
    ]
)


def clean_text(s: str) -> str:
    return " ".join((s or "").split())


def get_split(year: int) -> str:
    if year <= 2024:
        return "train"
    if year == 2025:
        return "val"
    return "test"


# Pass 1: Stream JSON -> clean Parquet in low-RAM batches
print("Pass 1: Building corpus_clean.parquet...")
cols = {name: [] for name in SCHEMA.names}
writer = pq.ParquetWriter(FULL_OUT, SCHEMA, compression="zstd")
kept = 0
skipped = 0

with open(JSON_PATH, "r", encoding="utf-8") as f:
    for line in f:
        rec = json.loads(line)
        abstract = clean_text(rec.get("abstract"))
        title = clean_text(rec.get("title"))

        if not title or not abstract:
            skipped += 1
            continue
        if len(abstract) < 350 and "withdrawn" in abstract.lower():
            skipped += 1
            continue

        versions = rec.get("versions") or []
        m = year_re.search(versions[0].get("created", "")) if versions else None
        if not m:
            skipped += 1
            continue
        year = int(m.group(1))

        cats = (rec.get("categories") or "unknown").split()
        primary_cat = cats[0].split(".")[0] if cats else "unknown"

        cols["id"].append(rec["id"])
        cols["title"].append(title)
        cols["abstract"].append(abstract)
        cols["year"].append(year)
        cols["primary_cat"].append(primary_cat)
        cols["split"].append(get_split(year))
        kept += 1

        if len(cols["id"]) >= BATCH_SIZE:
            writer.write_table(pa.table(cols, schema=SCHEMA))
            cols = {name: [] for name in SCHEMA.names}
            print(f"  written {kept:,} rows...")

if cols["id"]:
    writer.write_table(pa.table(cols, schema=SCHEMA))
writer.close()
print(f"Done Pass 1: kept={kept:,}, skipped={skipped:,}")

# Pass 2: Build stratified 150k subset preserving (split, primary_cat) ratios
print("Pass 2: Sampling stratified 150k subset...")
meta = pq.read_table(FULL_OUT, columns=["split", "primary_cat"])
groups = defaultdict(list)
for idx, (sp, cat) in enumerate(
    zip(meta["split"].to_pylist(), meta["primary_cat"].to_pylist())
):
    groups[(sp, cat)].append(idx)

rng = random.Random(SEED)
selected = set()
total_rows = meta.num_rows

for key, indices in groups.items():
    k = max(1, round(len(indices) * (SUBSET_SIZE / total_rows)))
    selected.update(rng.sample(indices, min(k, len(indices))))

# Stream-write selected rows so we never load all 3.27M abstracts into RAM
pf = pq.ParquetFile(FULL_OUT)
sub_writer = pq.ParquetWriter(SUBSET_OUT, SCHEMA, compression="zstd")
offset = 0
written_sub = 0

for rg in range(pf.num_row_groups):
    tbl = pf.read_row_group(rg)
    n = tbl.num_rows
    take_idx = [i for i in range(n) if (offset + i) in selected]
    if take_idx:
        sub_writer.write_table(tbl.take(take_idx))
        written_sub += len(take_idx)
    offset += n

sub_writer.close()
print(f"Done Pass 2: wrote {written_sub:,} rows to {SUBSET_OUT}")
