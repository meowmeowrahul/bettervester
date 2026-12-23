import argparse
import gc
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBSET_PATH = REPO_ROOT / "data" / "processed" / "subset_150k.parquet"
ALT_SUBSET_PATH = REPO_ROOT / "dataset" / "processed" / "subset_150k.parquet"
OUTPUT_DIR = REPO_ROOT / "data" / "beir" / "arxiv_silver_synth"
TARGET_SAMPLES = 320
SEED = 42

MAX_TITLE_JACCARD = 0.40
MAX_ABSTRACT_CONTAINMENT = 0.84
VAGUE_MAX_ABSTRACT_CONTAINMENT = 0.60
KEYWORD_MAX_ABSTRACT_CONTAINMENT = 0.85
MIN_QUERY_WORDS = 4
MAX_QUERY_WORDS = 22
MAX_PROMPT_LENGTH = 768
TEMPERATURE = 0.7
TOP_P = 0.9
MAX_NEW_TOKENS = 72
MAX_ATTEMPTS = 3
MAX_REPLACEMENTS_PER_SLOT = 5
BATCH_SIZE = 8

STYLE_PROMPTS = {
    "question": """You are a researcher searching an academic literature database.
Read the paper title and abstract below, then write a single specific research question that a scientist would ask when looking for findings like this paper.

Rules:
1. Do NOT reuse the exact title or copy specialized jargon or phrases from the abstract; rephrase concepts in natural scientific wording.
2. Do NOT use the paper's coined system, model, dataset, or method acronym or proper name (e.g., if the paper introduces 'TurboAngle', ask about angular KV-cache quantization instead).
3. Keep the question between 7 and 18 words and end with a question mark (?).
4. Output ONLY the question text with no quotes, prefixes, or meta-commentary.

Title: {title}
Abstract: {abstract}

Search Query:""",
    "keyword": """You are a researcher typing a concise keyword query into an academic search bar.
Read the paper title and abstract below, then write a realistic 4 to 9 word search query capturing the core topic or method in your own words.

Rules:
1. Do NOT copy the title or full sentences from the abstract.
2. Do NOT use the paper's coined system, model, dataset, or method acronym or proper name.
3. Use 4 to 9 words as plain space-separated terms—NO quotes, NO Boolean operators (AND/OR/NOT), NO underscores, and NO comma-separated lists.
4. Output ONLY the query text with no quotes, prefixes, or meta-commentary.

Title: {title}
Abstract: {abstract}

Search Query:""",
    "vague": """You are a graduate student who remembers reading about a study like this paper, without remembering its exact terminology.
Read the title and abstract below, then write an exploratory search query describing the problem or phenomenon in broader terms.

Rules:
1. Avoid copying specialized terms or technical jargon from BOTH the title and the abstract; rewrite the core idea using higher-level, conceptual, or synonymous phrasing.
2. Do NOT use the paper's coined system, model, dataset, or method acronym or proper name.
3. Keep the query between 8 and 18 words.
4. Output ONLY the query text with no quotes, prefixes, or meta-commentary.

Title: {title}
Abstract: {abstract}

Search Query:""",
    "methodology": """You are an engineer looking for papers that introduce or evaluate a specific technique or model.
Read the paper title and abstract below, then write a search query focused on the method, experimental setup, or core mechanism.

Rules:
1. Do NOT repeat the exact title or copy consecutive words from the abstract.
2. Do NOT use the paper's coined system, model, dataset, or method acronym or proper name.
3. Keep the query between 6 and 16 words—NO quotes, NO Boolean operators (AND/OR/NOT), and NO comma-separated keyword lists.
4. Output ONLY the query text with no quotes, prefixes, or meta-commentary.

Title: {title}
Abstract: {abstract}

Search Query:""",
}
STYLES = list(STYLE_PROMPTS.keys())

_META_PHRASE_RE = re.compile(
    r"(?:"
    r"\bthis paper\b|\bthis study\b|\bthe paper\b|\bthe study\b|"
    r"\bscientist might ask\b|\bresearcher looking for\b|\bsearch query\b|"
    r"\bbroader terms\b|\bpropose the following\b|\bstudy about\b|"
    r"\bfinding(?:s)? like\b|\bessential concepts\b|"
    r"\bi propose\b|\bpaper introduces\b|\bpaper presents\b|"
    r"\barticle discusses\b|\bhere is\b"
    r")",
    re.IGNORECASE,
)

_BOOLEAN_OP_RE = re.compile(r"\b(?:AND|OR|NOT)\b")
_REPEATED_WORD_RE = re.compile(r"\b([a-z0-9]+(?:-[a-z0-9]+)*)\s+\1\b", re.IGNORECASE)
_UNBALANCED_SINGLE_QUOTE_RE = re.compile(r"(?:^|\s)'|(?<![sS])'(?:\s|[.,?!:;]|$)")
_TRAILING_DANGLING_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "in", "into", "is", "of", "on", "or", "that", "the", "to", "via", "was",
    "were", "which", "who", "with",
}
_COMMON_MIXED_CASE = {
    "arxiv", "chatgpt", "deepseek", "fastapi", "graphql", "huggingface",
    "ios", "javascript", "lora", "macos", "moe", "nerf", "openai", "pytorch",
    "qlora", "resnet", "roberta", "sbert", "scibert", "tensorflow", "typescript",
    "unet", "yolov8",
}
_GENERIC_TITLE_ACRONYMS = {
    "1d", "2d", "3d", "ai", "api", "bci", "bert", "cfd", "clip", "cmb", "cnn",
    "cnns", "covid", "cpu", "dft", "dna", "dpo", "eeg", "fmri", "fpga", "gan",
    "gans", "gflops", "gnn", "gnns", "gpt", "gpu", "gpus", "grpo", "gru",
    "hevc", "http", "ii", "iii", "iot", "iv", "jwst", "kdd", "kl", "kv", "lhc",
    "llm", "llms", "lora", "lstm", "mcmc", "mdp", "mdps", "ml", "mlp", "moe",
    "mri", "ner", "nerf", "nlp", "ode", "pde", "ppo", "qcd", "qed", "qlora",
    "rag", "relu", "rl", "rlhf", "rmse", "rnn", "rnns", "roc", "roi", "rssi",
    "sar", "sgd", "slam", "smote", "snr", "sota", "sql", "svm", "tpu", "uav",
    "uavs", "vae", "vaes", "vi", "vii", "viii", "vit", "vlm", "vlms", "vqa",
    "wgan", "yolo",
}

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "how",
    "in",
    "into",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "using",
    "via",
    "was",
    "we",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(tok) >= 3 and tok not in _STOPWORDS
    }


def _norm_title(title: str) -> str:
    return re.sub(r"\W+", " ", (title or "").lower()).strip()


def jaccard_overlap(s1: str, s2: str) -> float:
    t1 = _content_tokens(s1)
    t2 = _content_tokens(s2)
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / len(t1 | t2)


def query_containment(query: str, reference: str) -> float:
    q_toks = _content_tokens(query)
    r_toks = _content_tokens(reference)
    if not q_toks or not r_toks:
        return 0.0
    return len(q_toks & r_toks) / len(q_toks)


def overlap_bucket(abs_containment: float) -> str:
    if abs_containment < 0.35:
        return "low"
    if abs_containment < 0.55:
        return "medium"
    return "high"


def filter_train_near_duplicates(
    train_meta_rows: list[tuple[str, str]], test_rows: list[dict]
) -> tuple[list[dict], int]:
    """Drops test papers whose normalized title matches or closely overlaps any train/val paper."""
    train_norm_titles = set()
    train_cat_tokens: dict[str, list[set[str]]] = defaultdict(list)

    for title, primary_cat in train_meta_rows:
        nt = _norm_title(title)
        if nt:
            train_norm_titles.add(nt)
            toks = _content_tokens(nt)
            if len(toks) >= 4:
                train_cat_tokens[primary_cat].append(toks)

    # Build lightweight inverted token index per category for fast >=0.85 Jaccard near-dup check
    cat_token_inv: dict[str, dict[str, list[int]]] = {}
    for cat, tok_lists in train_cat_tokens.items():
        inv: dict[str, list[int]] = defaultdict(list)
        for idx, toks in enumerate(tok_lists):
            for tok in toks:
                inv[tok].append(idx)
        cat_token_inv[cat] = inv

    clean_test = []
    filtered_count = 0
    for r in test_rows:
        nt = _norm_title(r.get("title") or "")
        if nt in train_norm_titles:
            filtered_count += 1
            continue

        cat = r.get("primary_cat") or "unknown"
        q_toks = _content_tokens(nt)
        is_near_dup = False
        if len(q_toks) >= 4 and cat in cat_token_inv:
            inv = cat_token_inv[cat]
            cand_hits: Counter[int] = Counter()
            for tok in q_toks:
                for doc_idx in inv.get(tok, ()):
                    cand_hits[doc_idx] += 1
            train_lists = train_cat_tokens[cat]
            for doc_idx, inter in cand_hits.items():
                if inter / len(q_toks) < 0.7:
                    continue
                t_toks = train_lists[doc_idx]
                jacc = inter / len(q_toks | t_toks)
                if jacc >= 0.85:
                    is_near_dup = True
                    break

        if is_near_dup:
            filtered_count += 1
        else:
            clean_test.append(r)

    return clean_test, filtered_count


def _hamilton_quotas(cat_counts: dict[str, int], target_count: int) -> dict[str, int]:
    """Largest-remainder proportional allocation preserving exact stratum weights."""
    total = sum(cat_counts.values())
    if target_count >= total:
        return dict(cat_counts)

    exact = {cat: (cnt * target_count) / total for cat, cnt in cat_counts.items()}
    quotas = {cat: math.floor(val) for cat, val in exact.items()}
    remainder = target_count - sum(quotas.values())

    by_rem = sorted(
        cat_counts.keys(),
        key=lambda c: (exact[c] - quotas[c], cat_counts[c], c),
        reverse=True,
    )
    for cat in by_rem[:remainder]:
        quotas[cat] += 1
    return quotas


def sample_2026_test_papers(parquet_path: Path, target_count: int, seed: int):
    """Samples target_count papers from split == 'test', keeping only test rows in RAM."""
    pf = pq.ParquetFile(parquet_path)
    total_corpus_docs = pf.metadata.num_rows
    train_meta_rows: list[tuple[str, str]] = []
    raw_test_rows: list[dict] = []

    for batch in pf.iter_batches(
        batch_size=25_000,
        columns=["id", "title", "abstract", "primary_cat", "split"],
    ):
        ids = batch.column("id").to_pylist()
        titles = batch.column("title").to_pylist()
        abstracts = batch.column("abstract").to_pylist()
        cats = batch.column("primary_cat").to_pylist()
        splits = batch.column("split").to_pylist()

        for doc_id, title, abstract, cat, split in zip(
            ids, titles, abstracts, cats, splits
        ):
            cat_str = cat or "unknown"
            if split != "test":
                train_meta_rows.append((title or "", cat_str))
            elif len((abstract or "").split()) >= 30:
                raw_test_rows.append(
                    {
                        "id": doc_id,
                        "title": title or "",
                        "abstract": abstract or "",
                        "primary_cat": cat_str,
                        "split": split,
                    }
                )

    test_rows, filtered_dups = filter_train_near_duplicates(train_meta_rows, raw_test_rows)
    del train_meta_rows, raw_test_rows
    print(
        f"Total eligible 2026 test papers: {len(test_rows):,} "
        f"(filtered {filtered_dups} train/val title near-duplicates)"
    )
    if not test_rows:
        raise ValueError(
            f"No eligible test rows (split == 'test', >=30 abstract words) in {parquet_path}"
        )

    by_cat = defaultdict(list)
    for r in test_rows:
        by_cat[r.get("primary_cat") or "unknown"].append(r)

    rng = random.Random(seed)
    quotas = _hamilton_quotas(
        {c: len(rows) for c, rows in by_cat.items()}, target_count
    )

    sampled = []
    reserve_by_cat = defaultdict(list)
    for cat in sorted(by_cat.keys()):
        rows = list(by_cat[cat])
        rng.shuffle(rows)
        q = min(quotas.get(cat, 0), len(rows))
        sampled.extend(rows[:q])
        reserve_by_cat[cat].extend(rows[q:])

    rng.shuffle(sampled)
    return sampled, reserve_by_cat, total_corpus_docs, len(test_rows), filtered_dups


def _clean_generated_query(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    query = lines[0] if lines else ""
    query = re.sub(
        r"^(?:search\s*query|query|question)\s*:\s*", "", query, flags=re.IGNORECASE
    )
    query = re.sub(r"^(?:[-•]+|\d+[.)])\s+", "", query)
    query = query.strip()
    if len(query) >= 2 and query[0] == query[-1] and query[0] in "\"'`":
        query = query[1:-1].strip()
    return query


def _has_balanced_brackets(text: str) -> bool:
    pairs = {")": "(", "]": "["}
    stack = []
    for ch in text:
        if ch in ("(", "["):
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return not stack


_GENERIC_HYPHEN_SUFFIXES = {
    "accelerated", "assisted", "aware", "based", "driven", "enabled", "enhanced",
    "free", "guided", "level", "like", "only", "oriented", "powered", "scale",
    "specific", "style", "trained", "tuned",
}
_ALLCAPS_NON_ACRONYMS = {
    "all", "can", "deep", "fast", "high", "low", "may", "new", "non", "not",
    "off", "one", "open", "out", "two",
}
_GENERIC_EDITORIAL_PREFIXES = {
    "appendix", "benchmarking", "beyond", "chapter", "comment", "corrigendum",
    "erratum", "evaluating", "evaluation", "exploring", "introduction", "lessons",
    "note", "notes", "overview", "part", "perspective", "perspectives", "preface",
    "rebuttal", "reflections", "reply", "rethinking", "review", "revisiting",
    "roadmap", "study", "summary", "supplement", "survey", "toward", "towards",
    "tutorial", "understanding", "update",
}


def extract_coined_title_terms(title: str) -> set[str]:
    """Extracts likely coined system/model names from a paper title (CamelCase, hyphenated mixed/acronyms, or ALL-CAPS)."""
    coined = set()
    alpha_chars = [c for c in (title or "") if c.isalpha()]
    mostly_upper_title = bool(alpha_chars) and (
        sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars) > 0.70
    )

    for tok in re.findall(r"\b[A-Za-z][A-Za-z0-9-]{2,}\b", title or ""):
        low = tok.lower()
        if low in _COMMON_MIXED_CASE or low in _GENERIC_TITLE_ACRONYMS:
            continue
        # Mixed-case identifiers like TurboAngle, FoundaRF, treVM, ConserveEdit
        if re.search(r"[a-z][A-Z]", tok):
            coined.add(low)
            continue
        # Standalone ALL-CAPS acronyms anywhere in title (skip ALL-CAPS titles & emphasized words)
        if (
            not mostly_upper_title
            and tok.isupper()
            and len(tok) >= 3
            and tok.isalpha()
            and low not in _STOPWORDS
            and low not in _ALLCAPS_NON_ACRONYMS
        ):
            coined.add(low)
            continue
        # Hyphenated mixed/acronym names like Omni-VLM, Bio-GPT (skip generic LLM-Based, GPU-Accelerated)
        if "-" in tok:
            segs = tok.split("-")
            has_coined_seg = any(
                (seg.isupper() and len(seg) >= 2 and seg.lower() not in _GENERIC_TITLE_ACRONYMS)
                or re.search(r"[a-z][A-Z]", seg)
                for seg in segs
            )
            has_novel_compound = (
                any(seg.isupper() and len(seg) >= 2 for seg in segs)
                and any(
                    seg.istitle() and len(seg) >= 3 and seg.lower() not in _GENERIC_HYPHEN_SUFFIXES
                    for seg in segs
                )
            )
            if has_coined_seg or has_novel_compound:
                coined.add(low)

    if ":" in (title or ""):
        prefix = title.split(":", 1)[0].strip()
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9-]{2,24}", prefix):
            low = prefix.lower()
            if (
                low not in _COMMON_MIXED_CASE
                and low not in _GENERIC_TITLE_ACRONYMS
                and low not in _STOPWORDS
                and low not in _ALLCAPS_NON_ACRONYMS
                and low not in _GENERIC_EDITORIAL_PREFIXES
                and (prefix.isupper() or prefix.istitle() or re.search(r"[a-z][A-Z]", prefix))
            ):
                coined.add(low)
    return coined


def validate_query_quality(
    candidate: str,
    style: str,
    title: str,
    abstract: str,
    hit_token_limit: bool,
    max_title_jaccard: float,
    max_abs_containment: float,
) -> tuple[bool, str, float, float, float]:
    """Runs deterministic quality, formatting, truncation, and leakage gates."""
    if not candidate:
        return False, "empty", 0.0, 0.0, 0.0
    if hit_token_limit:
        return False, "token_limit_cutoff", 0.0, 0.0, 0.0

    words = candidate.split()
    n_words = len(words)
    if n_words < MIN_QUERY_WORDS or n_words > MAX_QUERY_WORDS:
        return False, "word_count", 0.0, 0.0, 0.0
    if style == "keyword" and n_words > 12:
        return False, "keyword_too_long", 0.0, 0.0, 0.0

    if _META_PHRASE_RE.search(candidate):
        return False, "meta_phrase", 0.0, 0.0, 0.0
    if re.search(r"\*\*|^\s*(?:[-*•]+|\d+[.)])\s+|(?:^|\s)\*[^*\s]", candidate):
        return False, "markdown_or_bullet", 0.0, 0.0, 0.0
    if '"' in candidate or "_" in candidate or _UNBALANCED_SINGLE_QUOTE_RE.search(candidate):
        return False, "quote_or_underscore", 0.0, 0.0, 0.0
    if not _has_balanced_brackets(candidate):
        return False, "unbalanced_brackets", 0.0, 0.0, 0.0
    if _BOOLEAN_OP_RE.search(candidate):
        return False, "boolean_operator", 0.0, 0.0, 0.0
    if candidate.count(",") >= 3 or candidate.count(";") >= 2:
        return False, "comma_dump", 0.0, 0.0, 0.0

    raw_tokens = re.findall(r"\S+", candidate)
    for tok in raw_tokens:
        clean_tok = tok.strip(".,?!:;()[]'\"")
        if len(clean_tok) > 24:
            return False, "overlong_token", 0.0, 0.0, 0.0
        if len(clean_tok) >= 18 and re.search(r"[a-z][A-Z]", clean_tok):
            return False, "glued_camelcase", 0.0, 0.0, 0.0

    if _REPEATED_WORD_RE.search(candidate):
        return False, "repeated_adjacent_word", 0.0, 0.0, 0.0
    lower_words = [w.strip(".,?!:;()[]'\"").lower() for w in words]
    lower_words = [w for w in lower_words if w]
    bigrams = list(zip(lower_words, lower_words[1:]))
    if len(bigrams) != len(set(bigrams)):
        return False, "repeated_bigram", 0.0, 0.0, 0.0

    content_seq = [
        tok
        for tok in re.findall(r"[a-z0-9]+", candidate.lower())
        if len(tok) >= 3 and tok not in _STOPWORDS
    ]
    if content_seq and Counter(content_seq).most_common(1)[0][1] >= 3:
        return False, "repeated_content_token", 0.0, 0.0, 0.0

    if candidate.endswith((",", ";", ":", "-", "(", "/", "$", "\\", "...")):
        return False, "trailing_punctuation_fragment", 0.0, 0.0, 0.0
    last_raw_word = words[-1].strip(".,?!:;()[]'\"")
    if (
        len(last_raw_word) == 1
        and last_raw_word.islower()
        and (not candidate.endswith(("?", ".")) or re.search(r",\s*[a-z][?.!]*$", candidate))
    ):
        return False, "trailing_single_letter", 0.0, 0.0, 0.0
    if lower_words and lower_words[-1] in _TRAILING_DANGLING_WORDS:
        return False, "trailing_stopword", 0.0, 0.0, 0.0
    if style == "question" and not candidate.endswith("?"):
        return False, "question_missing_qmark", 0.0, 0.0, 0.0

    coined_terms = extract_coined_title_terms(title)
    if coined_terms:
        q_word_set = set(re.findall(r"[a-z0-9-]+", candidate.lower())) | set(
            re.findall(r"[a-z0-9]+", candidate.lower())
        )
        if coined_terms & q_word_set:
            return False, "coined_name_leak", 0.0, 0.0, 0.0

    t_jacc = jaccard_overlap(candidate, title)
    a_jacc = jaccard_overlap(candidate, abstract)
    a_cont = query_containment(candidate, abstract)
    if t_jacc > max_title_jaccard:
        return False, "title_overlap", t_jacc, a_jacc, a_cont
    if style == "vague":
        effective_max_cont = min(max_abs_containment, VAGUE_MAX_ABSTRACT_CONTAINMENT)
    elif style == "keyword":
        effective_max_cont = max(max_abs_containment, KEYWORD_MAX_ABSTRACT_CONTAINMENT)
    else:
        effective_max_cont = max_abs_containment
    if a_cont > effective_max_cont:
        return False, "abstract_containment", t_jacc, a_jacc, a_cont

    return True, "ok", t_jacc, a_jacc, a_cont


def generate_queries_local_llm(
    sampled_papers: list[dict],
    reserve_by_cat: dict[str, list[dict]],
    model_id: str,
    device: str,
    seed: int = SEED,
    max_title_jaccard: float = MAX_TITLE_JACCARD,
    max_abs_containment: float = MAX_ABSTRACT_CONTAINMENT,
    batch_size: int = BATCH_SIZE,
):
    """Generates multi-style synthetic queries in waves, dropping & resampling leaky/collapsed items."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    print(f"Loading generator model {model_id} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    model_kwargs = {"torch_dtype": torch.float16 if device == "cuda" else torch.float32}
    try:
        import accelerate  # noqa: F401
        model_kwargs["low_cpu_mem_usage"] = True
    except ImportError:
        pass
    if device == "cuda":
        model_kwargs["attn_implementation"] = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs).to(device)
    model.eval()
    model_revision = getattr(model.config, "_commit_hash", None)

    eos_ids = set()
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    cfg_eos = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(cfg_eos, int):
        eos_ids.add(cfg_eos)
    elif isinstance(cfg_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in cfg_eos)

    has_chat_template = bool(getattr(tokenizer, "chat_template", None))
    add_special = not has_chat_template

    def _format_prompt(paper: dict, style: str) -> str:
        title = (paper.get("title") or "").strip()
        abstract = (paper.get("abstract") or "").strip()
        prompt = STYLE_PROMPTS[style].format(title=title, abstract=abstract[:1200])
        if has_chat_template:
            msgs = [{"role": "user", "content": prompt}]
            try:
                return tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                return tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        return prompt

    flat_reserve = [r for rows in reserve_by_cat.values() for r in rows]
    random.Random(seed + 1).shuffle(flat_reserve)

    def _pop_replacement(cat: str, used_ids: set[str]) -> dict | None:
        cat_pool = reserve_by_cat.get(cat, [])
        while cat_pool:
            cand = cat_pool.pop()
            if str(cand["id"]) not in used_ids:
                return cand
        while flat_reserve:
            cand = flat_reserve.pop()
            if str(cand["id"]) not in used_ids:
                return cand
        return None

    queries: dict[str, dict] = {}
    used_ids = {str(p["id"]) for p in sampled_papers}
    rejection_counts: Counter[str] = Counter()
    dropped_count = 0
    dropped_permanently = 0
    total_target = len(sampled_papers)

    active_slots = [
        {
            "idx": idx,
            "style": STYLES[(idx - 1) % len(STYLES)],
            "orig_cat": paper.get("primary_cat") or "unknown",
            "paper": paper,
            "attempt": 1,
            "replacements": 0,
        }
        for idx, paper in enumerate(sampled_papers, start=1)
    ]

    max_waves = MAX_ATTEMPTS * (MAX_REPLACEMENTS_PER_SLOT + 1)
    print(
        f"Generating multi-style queries for {total_target} papers (batch_size={batch_size})..."
    )
    wave = 0
    while active_slots and wave < max_waves:
        wave += 1
        next_slots = []
        for start in range(0, len(active_slots), batch_size):
            batch_slots = active_slots[start : start + batch_size]
            prompts = [_format_prompt(s["paper"], s["style"]) for s in batch_slots]
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_PROMPT_LENGTH,
                add_special_tokens=add_special,
            ).to(device)
            prompt_len = inputs["input_ids"].shape[1]

            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    temperature=TEMPERATURE,
                    do_sample=True,
                    top_p=TOP_P,
                    pad_token_id=tokenizer.pad_token_id,
                )

            pad_id = (
                int(tokenizer.pad_token_id)
                if tokenizer.pad_token_id is not None
                else None
            )
            for i, slot in enumerate(batch_slots):
                gen_tokens = output_ids[i, prompt_len:]
                eff_tokens = gen_tokens
                if pad_id is not None and pad_id not in eos_ids:
                    eff_len = len(eff_tokens)
                    while eff_len > 0 and int(eff_tokens[eff_len - 1]) == pad_id:
                        eff_len -= 1
                    eff_tokens = eff_tokens[:eff_len]
                has_eos = any(int(t) in eos_ids for t in eff_tokens)
                hit_limit = len(eff_tokens) >= MAX_NEW_TOKENS and not has_eos
                candidate = _clean_generated_query(
                    tokenizer.decode(gen_tokens, skip_special_tokens=True)
                )

                paper = slot["paper"]
                title = (paper.get("title") or "").strip()
                abstract = (paper.get("abstract") or "").strip()
                ok, reason, t_jacc, a_jacc, a_cont = validate_query_quality(
                    candidate,
                    slot["style"],
                    title,
                    abstract,
                    hit_token_limit=hit_limit,
                    max_title_jaccard=max_title_jaccard,
                    max_abs_containment=max_abs_containment,
                )
                if ok:
                    qid = f"synth_{slot['idx']:04d}"
                    queries[qid] = {
                        "query": candidate,
                        "doc_id": str(paper["id"]),
                        "title": title,
                        "primary_cat": paper.get("primary_cat") or "unknown",
                        "style": slot["style"],
                        "attempts": slot["attempt"],
                        "title_jaccard": round(t_jacc, 4),
                        "abstract_jaccard": round(a_jacc, 4),
                        "abstract_containment": round(a_cont, 4),
                        "overlap_bucket": overlap_bucket(a_cont),
                        "fallback_used": False,
                    }
                else:
                    rejection_counts[reason] += 1
                    if slot["attempt"] < MAX_ATTEMPTS:
                        slot["attempt"] += 1
                        next_slots.append(slot)
                    else:
                        dropped_count += 1
                        if slot["replacements"] >= MAX_REPLACEMENTS_PER_SLOT:
                            dropped_permanently += 1
                            print(
                                f"  [warn] Slot synth_{slot['idx']:04d} exceeded "
                                f"max replacements ({MAX_REPLACEMENTS_PER_SLOT}); dropping."
                            )
                            continue
                        repl = _pop_replacement(slot["orig_cat"], used_ids)
                        if repl is not None:
                            used_ids.add(str(repl["id"]))
                            slot["paper"] = repl
                            slot["attempt"] = 1
                            slot["replacements"] += 1
                            next_slots.append(slot)
                        else:
                            dropped_permanently += 1
                            print(
                                f"  [warn] Exhausted reserve pool for slot synth_{slot['idx']:04d}."
                            )

        print(
            f"  wave {wave}: completed {len(queries)}/{total_target} | "
            f"remaining={len(next_slots)} | dropped_resampled={dropped_count}"
        )
        active_slots = next_slots

    if active_slots:
        dropped_permanently += len(active_slots)
        print(
            f"  [warn] Reached max_waves={max_waves}; {len(active_slots)} slots unfinished."
        )

    del model, tokenizer
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    queries = dict(sorted(queries.items()))
    if rejection_counts:
        print(f"Rejection breakdown: {dict(rejection_counts.most_common())}")

    gen_meta = {
        "generator_model": model_id,
        "generator_revision": model_revision,
        "sampling_params": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_new_tokens": MAX_NEW_TOKENS,
            "max_prompt_length": MAX_PROMPT_LENGTH,
            "max_attempts": MAX_ATTEMPTS,
            "max_replacements_per_slot": MAX_REPLACEMENTS_PER_SLOT,
            "batch_size": batch_size,
            "seed": seed,
        },
        "thresholds": {
            "max_title_jaccard": max_title_jaccard,
            "max_abstract_containment": max_abs_containment,
            "vague_max_abstract_containment": min(
                max_abs_containment, VAGUE_MAX_ABSTRACT_CONTAINMENT
            ),
            "keyword_max_abstract_containment": max(
                max_abs_containment, KEYWORD_MAX_ABSTRACT_CONTAINMENT
            ),
            "min_query_words": MIN_QUERY_WORDS,
            "max_query_words": MAX_QUERY_WORDS,
        },
        "prompts": STYLE_PROMPTS,
        "dropped_and_resampled": dropped_count,
        "dropped_permanently": dropped_permanently,
        "rejection_counts": dict(rejection_counts),
    }
    return queries, gen_meta


def write_human_review_sample(
    output_dir: Path,
    queries_dict: dict,
    corpus_by_id: dict[str, dict],
    n: int = 50,
    seed: int = SEED,
):
    """Exports a stratified 50-query sample for manual answerability & best-match auditing."""
    by_style = defaultdict(list)
    for qid, qdata in queries_dict.items():
        by_style[qdata["style"]].append((qid, qdata))

    rng = random.Random(seed)
    quotas = _hamilton_quotas(
        {s: len(items) for s, items in by_style.items()},
        min(n, len(queries_dict)),
    )
    review_items = []
    for style in sorted(by_style.keys()):
        items = list(by_style[style])
        rng.shuffle(items)
        review_items.extend(items[: quotas.get(style, 0)])
    rng.shuffle(review_items)

    review_path = output_dir / "human_review_50.jsonl"
    with open(review_path, "w", encoding="utf-8") as f:
        for qid, qdata in review_items:
            doc = corpus_by_id.get(qdata["doc_id"], {})
            f.write(
                json.dumps(
                    {
                        "qid": qid,
                        "style": qdata["style"],
                        "primary_cat": qdata["primary_cat"],
                        "query": qdata["query"],
                        "target_doc_id": qdata["doc_id"],
                        "target_title": qdata["title"],
                        "target_abstract": (doc.get("abstract") or "").strip(),
                        "title_jaccard": qdata["title_jaccard"],
                        "abstract_containment": qdata["abstract_containment"],
                        "answerable": None,
                        "target_is_best_match": None,
                        "notes": "",
                    }
                )
                + "\n"
            )
    print(f"Exported {len(review_items)}-query human audit sheet -> {review_path}")


def write_beir_benchmark(
    output_dir: Path,
    queries_dict: dict,
    subset_path: Path,
    gen_meta: dict,
    dataset_stats: dict,
):
    """Streams corpus.jsonl directly from Parquet (hashing in-flight) and writes queries/qrels/manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "qrels").mkdir(parents=True, exist_ok=True)

    corpus_path = output_dir / "corpus.jsonl"
    target_doc_ids = {q["doc_id"] for q in queries_dict.values()}
    pf = pq.ParquetFile(subset_path)
    total_docs = pf.metadata.num_rows
    print(f"Streaming {total_docs:,} documents to {corpus_path}...")

    corpus_by_id: dict[str, dict] = {}
    corpus_hasher = hashlib.sha256()
    with open(corpus_path, "wb") as f:
        for batch in pf.iter_batches(batch_size=10_000, columns=["id", "title", "abstract"]):
            ids = batch.column("id").to_pylist()
            titles = batch.column("title").to_pylist()
            abstracts = batch.column("abstract").to_pylist()
            lines = []
            for doc_id, title, abstract in zip(ids, titles, abstracts):
                doc_id_str = str(doc_id)
                clean_title = (title or "").strip()
                clean_abstract = (abstract or "").strip()
                if doc_id_str in target_doc_ids:
                    corpus_by_id[doc_id_str] = {"abstract": clean_abstract}
                lines.append(
                    json.dumps(
                        {
                            "_id": doc_id_str,
                            "title": clean_title,
                            "text": clean_abstract,
                        }
                    )
                    + "\n"
                )
            chunk = "".join(lines).encode("utf-8")
            f.write(chunk)
            corpus_hasher.update(chunk)

    queries_path = output_dir / "queries.jsonl"
    qrels_path = output_dir / "qrels" / "test.tsv"
    print(
        f"Writing {len(queries_dict):,} queries to {queries_path} and {qrels_path}..."
    )
    with (
        open(queries_path, "w", encoding="utf-8") as f_q,
        open(qrels_path, "w", encoding="utf-8") as f_r,
    ):
        f_r.write("query-id\tcorpus-id\tscore\n")
        for qid, qdata in queries_dict.items():
            f_q.write(json.dumps({"_id": qid, "text": qdata["query"]}) + "\n")
            f_r.write(f"{qid}\t{qdata['doc_id']}\t1\n")

    bucket_counts = Counter(q["overlap_bucket"] for q in queries_dict.values())
    style_counts = Counter(q["style"] for q in queries_dict.values())

    manifest = {
        "dataset_name": output_dir.name,
        "benchmark_tier": "silver_synthetic_known_item",
        "source_parquet": str(subset_path),
        "source_parquet_sha256": sha256_file(subset_path),
        "output_hashes": {
            "corpus.jsonl": corpus_hasher.hexdigest(),
            "queries.jsonl": sha256_file(queries_path),
            "qrels/test.tsv": sha256_file(qrels_path),
        },
        "dataset_stats": {
            **dataset_stats,
            "num_queries": len(queries_dict),
            "style_counts": dict(style_counts),
            "overlap_bucket_counts": dict(bucket_counts),
        },
        **gen_meta,
        "queries": queries_dict,
    }
    manifest_path = output_dir / "silver_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f_m:
        json.dump(manifest, f_m, indent=2)

    write_human_review_sample(output_dir, queries_dict, corpus_by_id, n=50)
    print(f"Style counts: {dict(style_counts)}")
    print(f"Overlap buckets: {dict(bucket_counts)}")
    print(f"Silver synthetic benchmark frozen at: {output_dir}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subset-path", type=Path, default=SUBSET_PATH)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    p.add_argument("--samples", type=int, default=TARGET_SAMPLES)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument(
        "--model",
        default="microsoft/Phi-3.5-mini-instruct",
        help="Non-Qwen causal LM for unbiased eval query synthesis",
    )
    p.add_argument("--max-title-jaccard", type=float, default=MAX_TITLE_JACCARD)
    p.add_argument(
        "--max-abstract-containment", type=float, default=MAX_ABSTRACT_CONTAINMENT
    )
    p.add_argument(
        "--skip-generation",
        action="store_true",
        help="Only sample papers without running LLM generation",
    )
    args = p.parse_args()

    if not args.subset_path.exists() and args.subset_path == SUBSET_PATH and ALT_SUBSET_PATH.exists():
        args.subset_path = ALT_SUBSET_PATH

    assert args.subset_path.exists(), (
        f"Missing {args.subset_path}. Run build_dataset.py first."
    )

    sampled, reserve_by_cat, total_corpus_docs, eligible_count, filtered_dups = (
        sample_2026_test_papers(args.subset_path, args.samples, args.seed)
    )
    print(f"Sampled {len(sampled)} papers across primary categories:")
    cat_counts = defaultdict(int)
    for s in sampled:
        cat_counts[s["primary_cat"]] += 1
    for c, cnt in sorted(cat_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {c:<12}: {cnt}")

    if args.skip_generation:
        manifest_path = args.output_dir / "sampled_holdout_targets.json"
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(sampled, f, indent=2)
        print(f"Saved holdout paper targets -> {manifest_path}")
        return

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    queries, gen_meta = generate_queries_local_llm(
        sampled,
        reserve_by_cat,
        args.model,
        device,
        seed=args.seed,
        max_title_jaccard=args.max_title_jaccard,
        max_abs_containment=args.max_abstract_containment,
        batch_size=args.batch_size,
    )
    dataset_stats = {
        "total_corpus_docs": total_corpus_docs,
        "eligible_test_pool": eligible_count,
        "filtered_train_near_dups": filtered_dups,
        "dedup_scope": "subset_150k",
    }
    write_beir_benchmark(
        args.output_dir, queries, args.subset_path, gen_meta, dataset_stats
    )


if __name__ == "__main__":
    main()
