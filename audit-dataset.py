import json
import re
from collections import Counter

JSON_PATH = "./dataset/arxiv-metadata-oai-snapshot.json"  # update to your local path

total = 0
withdrawn = 0
has_doi = 0
years = Counter()
top_cats = Counter()
word_counts = []

year_re = re.compile(r"\b(19\d{2}|20\d{2})\b")

with open(JSON_PATH, "r", encoding="utf-8") as f:
    for line in f:
        total += 1
        rec = json.loads(line)
        abstract = (rec.get("abstract") or "").strip()

        # Flag withdrawn stubs without dropping normal papers mentioning "withdrawn"
        if len(abstract) < 350 and "withdrawn" in abstract.lower():
            withdrawn += 1
            continue

        if rec.get("doi"):
            has_doi += 1

        versions = rec.get("versions") or []
        if versions and "created" in versions[0]:
            m = year_re.search(versions[0]["created"])
            if m:
                years[int(m.group(1))] += 1

        cats = (rec.get("categories") or "").split()
        if cats:
            top_cats[cats[0].split(".")[0]] += 1

        word_counts.append(len(abstract.split()))

word_counts.sort()
clean = len(word_counts)
avg_words = sum(word_counts) / clean if clean else 0
p95_words = word_counts[int(clean * 0.95)] if clean else 0

print(f"Total rows:      {total:,}")
print(f"Withdrawn stubs: {withdrawn:,}")
print(f"Clean papers:    {clean:,}")
print(f"Has DOI:         {has_doi:,} ({has_doi / clean * 100:.1f}%)")
print(f"Abstract words:  avg={avg_words:.1f}, p95={p95_words}")
print("\nRecent years (v1 submission):")
for y in sorted(years)[-8:]:
    print(f"  {y}: {years[y]:,}")
print("\nTop 10 primary categories:")
for cat, cnt in top_cats.most_common(10):
    print(f"  {cat:<12} {cnt:,}")
