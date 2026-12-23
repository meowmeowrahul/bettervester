# **Arcvester 2.0: Final Engineering Specification & Build Plan**

Prepared for Rahul Dubey \| Flagship AI & Applied ML Engineering Portfolio Project

# **Section 1: Executive Overview & Strategic Positioning**

* **Objective:** Transform Arcvester 1.0 (a custom decoupled hybrid academic search engine indexing 3.06 million papers using a 7-byte binary-packed BM25 inverted index, FAISS, custom LSH, Reciprocal Rank Fusion, and Pareto latency tuning within a 16 GB RAM budget) into Arcvester 2.0—an end-to-end, production-grade research-literature AI agent powered by custom-trained retrieval, reranking, and grounded generation models.  
* **Why This Project Works:** Most AI portfolios are thin wrappers around hosted LLM APIs over tiny document sets. Arcvester 2.0 demonstrates the entire AI engineering and applied ML lifecycle—leakage-free evaluation, contrastive and distillation training, Matryoshka memory compression, LLM post-training, agentic orchestration, inference optimization, CI/CD eval gates, and scale-to-zero deployment—at 3.06M-document scale.  
* **Target Roles:** AI Engineer, Applied ML Engineer, Search/Retrieval Engineer, and Post-Training Engineer (targeting internships first and full-time conversion afterward).  
* **Capability Gaps Addressed:** Bridges strong existing systems/backend engineering fundamentals with proven hands-on mastery of PyTorch, Hugging Face Transformers, contrastive learning, knowledge distillation, QLoRA/GRPO post-training, vLLM/ONNX/llama.cpp inference benchmarking, observability, and automated ML CI/CD.  
* **Milestone-First Execution:** Treat Arcvester v2.1 (Phases 0–2: evaluation harness, baselines, custom MRL embedder, distilled ONNX cross-encoder, and 3.06M quantized mmap index) as Milestone 1—a complete, shippable, resume-ready retrieval release—before proceeding to Phase 3–5 LLM post-training, agent orchestration, and live deployment (v2.2).

# **Section 2: Pre-Flight Audits & System Constraints**

## **1\. Corpus Licensing & Citation Metadata Audit (Do Before Publishing Anything)**

* Audit the exact data license of the 3.06M-paper corpus before uploading derived embeddings, training/evaluation datasets, or hosting abstracts publicly.  
* Determine what can be hosted openly on Hugging Face Hub versus what must be distributed as paper-ID manifests plus a reproducible fetch script.  
* Verify in Phase 0 whether the 3.06M corpus actually contains citation links or citation-context sentences, and define the exact query-generation method (for example, extracting citation-context sentences). If citation links are absent, specify a fallback silver-benchmark design up front (such as synthetic query generation from titles/abstracts or joining open citation graphs like OpenAlex or Semantic Scholar).

## **2\. Memory & Vector Storage Budget (Preserving the 16 GB Systems Identity)**

* **Constraint:** Storing 3.06M float32 768-dimensional vectors requires approximately 9.4 GB of RAM alone, leaving insufficient headroom once the 7-byte binary-packed BM25 postings, FAISS graph/index structures, ONNX reranker, and generator weights are loaded.  
* **Engineering Solution:** Train the custom embedder with Matryoshka Representation Learning (MRL) and apply int8 or binary quantization, storing all index files in memory-mapped (mmap) format.  
* **Target Footprint:** Storing 3.06M papers at 256 dimensions in int8 requires approximately 780 MB, while binary quantization at 256 dimensions requires approximately 98 MB (approximately 93.4 MiB), clarifying that approximately 290 MB corresponds to 768-dim binary. To maximize speed and memory efficiency, implement a two-stage binary retrieval architecture: hold binary vectors in RAM for fast first-stage candidate search, then perform int8 rescoring from mmap (or local disk).  
* **FAISS HNSW Graph Overhead:** Explicitly include the HNSW graph structure in the RAM budget (it adds roughly a few hundred bytes per vector depending on M—for example, roughly 256+ bytes/vector at M=32, or \~780+ MB across 3.06M papers). Measure and report total index RSS rather than raw vector bytes alone.

## **3\. Compute, Teacher Labeling & Zero-Dollar Hosting Architecture**

* **Training & Benchmarking Compute:** Google Colab Free Tier (1x T4, 16 GB VRAM, Turing SM75, fp16 only, no bf16 or FlashAttention-2) paired with Kaggle Notebooks (approximately 30 free GPU hours/week, up to 2x T4, up to 12 hours per GPU session). Complete Kaggle phone verification in Phase 0 to unlock GPU and internet access, use non-interactive "Save Version \-\> Save & Run All" for long training or encoding jobs (since interactive sessions time out when idle), and keep all data preprocessing and CPU indexing off GPUs.  
* **Teacher Labeling Plan & Terms:** Resolve the "\$0" vs. teacher-label conflict in Phase 0\. Decide explicitly between running a permissively licensed open-weight teacher model on Kaggle 2x T4s or allocating a small API budget for reranker distillation and grounded-QA data generation. Do not use Modal's Shared Model APIs for teacher labeling (they bill per token from request \#1 and do not draw from the \$30 Starter compute credit). Verify the teacher model's license terms permit training on its outputs, and always use a strictly different model family for the evaluation judge.  
* **Live Hosting Separation:** Gradio/Docker compute Spaces appear gated or restricted on newer free accounts even though some documentation still lists CPU Basic as free—test a small Space on your own account before designing around it, and remember local disk is non-persistent. Separate reproducible inference benchmarking (run on Kaggle T4s) from always-on demo hosting.  
* **Primary \$0 Hosting Stack:** Deploy the FastAPI backend, mmap-backed persistent index, and fine-tuned models on Modal Starter (\$0/month base, \$30/month recurring free compute credits, 250 containers, 10 GPU concurrency, 1 TiB/month free persistent Volume storage with \$0.09/GiB/month after, and 1 TiB/month free network egress with \$0.04/GiB after; Volume reads and writes do not count as egress). Operational caveats: (a) unlocking the full \$30 credit requires a payment method on file, making overages billable—verify and configure Modal's Workspace monthly spend budget before sharing any public link; (b) with T4 GPU pricing (\$0.59/hr) plus attached CPU, RAM, and the default 60-second scaledown window, \$30 stretches far for scale-to-zero traffic, but per-IP rate limits remain essential; (c) leave container region selection unset (pinning a broad region like "us" applies a 1.15x compute multiplier and a narrow region like "us-west" applies 1.75x) and use standard Functions rather than Modal Sandboxes (\~3x standard CPU/RAM rates); (d) because Modal Volumes are distributed storage, benchmark random-read mmap performance on a Volume versus copying the compact index to local container disk at startup; and (e) loading vLLM and the model onto a T4 incurs real cold-start latency—measure cold-start p50/p95 and display a "warming up" state in the UI. Host the lightweight static UI on Vercel, Cloudflare Pages, or a free Hugging Face Static Space.  
* **Backup / Local Fallback Stack:** Beam Cloud also offers \$30/month in free credits, but its serverless GPUs start at RTX 4090 (\$0.69/hr GPU alone, roughly \$1.77/hr with attached 4 vCPU and 16 GiB RAM), so Modal's T4 stretches free credits further; retain 4-bit GGUF of the fine-tuned Qwen3-1.7B via llama.cpp on CPU as the local/CPU fallback preserving end-to-end ownership of your weights.

# **Section 3: End-to-End System Architecture**

| Layer | Component | Execution Environment | Technical Responsibilities |
| :---- | :---- | :---- | :---- |
| 1\. Frontend | Static UI | Vercel / Cloudflare / HF Static | Clean UI supporting SSE token streaming, inline citations, hoverable abstract previews, a "warming up" indicator for scale-to-zero cold starts, and latency trace drawer. |
| 2\. API Gateway | FastAPI & Guardrails | Modal (Serverless CPU) | Async streaming endpoints, Pydantic schemas, IP rate limiting, input size caps, and error fallback execution. |
| 3\. Router | Smart Query Classifier | Modal (Serverless CPU) | Route single-fact queries to single-hop path; route complex/comparative queries to multi-hop agent loop. |
| 4\. Hybrid Index | BM25 \+ MRL Dense | Modal (Persistent Volume) | Arcvester 1.0 7-byte binary BM25 \+ two-stage MRL dense search (binary vectors in RAM for first-stage recall \-\> int8 rescoring from mmap or startup-copied local disk, accounting for HNSW graph RAM), fused via RRF. |
| 5\. Reranking | Custom Cross-Encoder | Modal (Serverless CPU/GPU) | Rescore top-k hybrid candidates using distilled ONNX/int8 cross-encoder model for precision targeting. |
| 6\. Agent Loop | Orchestrator & Verifier | Modal (Serverless CPU) | Bounded sub-query decomposition, multi-hop retrieval, deduplication, and post-generation citation check. |
| 7\. Generator | Fine-Tuned Qwen3-1.7B | Modal (vLLM on T4 GPU) | Grounded generation via scale-to-zero T4 GPU (or 4-bit GGUF via llama.cpp on CPU fallback), enforcing citations. |
| 8\. Observability | Tracing & Metrics | Langfuse / OpenTelemetry | Per-stage latency tracking, token consumption, routing distribution metrics, and citation pass rate logging. |

# **Section 4: Detailed Build Specifications**

## **Module 1: Leakage-Free Evaluation Harness (Build First)**

* **Public Benchmarks:** BEIR scientific retrieval subsets (SciFact, SCIDOCS, TREC-COVID) scored on nDCG@10, Recall@10, Recall@100, and MRR.  
* **Custom Arcvester Corpus Benchmark (300+ Queries):**  
  * Silver Evaluation Set: Citation-derived query-paper relevance pairs mined from the Arcvester corpus (depending on Phase 0 citation-metadata verification, using citation-context sentences if available or the agreed fallback design if citations are absent).  
  * Golden Holdout Set: Hand-curated and hand-labeled test queries that training and tuning pipelines never touch. Explicitly write and freeze the golden holdout set early—before inspecting any model outputs—and never tune against it.  
* **Strict Anti-Leakage Splits:** Partition all training, validation, and test data strictly by BOTH paper ID AND publication year (temporal split) so neither overlapping citation graphs nor future papers leak into training.  
* **Two-Scale Evaluation Protocol:**  
  * Fast Iteration Subset: A stratified 100k–200k paper subset (stratified by scientific field and publication year to preserve realistic distractor density, guaranteed to contain all relevant papers for the benchmark queries).  
  * Full-Scale Validation: Final evaluation on the complete 3.06M-paper corpus. Report both subset and full-3.06M metrics side by side to prove retrieval quality holds under real 3M-scale distractor density.  
* **Answer-Level Metrics:** Citation precision, citation recall, claim-level faithfulness (verifying each claim actually appears in the cited paper), and abstention accuracy on unanswerable queries.  
* **LLM-Judge Reliability Protocol:**  
  * Never use the same model family as both distillation teacher and evaluation judge (eliminates self-preference bias).  
  * Manually spot-check a stratified sample of LLM-judge ratings and publish the exact human-vs-LLM agreement rate (e.g., percentage agreement and Cohen's kappa).  
* **Statistical Rigor:** Report bootstrap confidence intervals on nDCG and faithfulness deltas across the 300+ queries so "beats baseline" claims are statistically meaningful.

## **Module 2: Strong Modern Baselines**

Evaluate and log quality (nDCG@10, Recall@k), p50/p95 latency, memory footprint, and indexing time for:

* Arcvester 1.0 BM25 alone, FAISS dense alone, and RRF hybrid.  
* Arcvester 1.0 custom Locality-Sensitive Hashing (LSH) engine.  
* Modern heavy embedding baseline: Qwen3-Embedding-0.6B (on BEIR and the stratified 100k–200k subset so "beats the baseline" claims are anchored against a strong contemporary model).  
* Lightweight off-the-shelf embedding baselines: ModernBERT-base, bge-small, or e5-small.  
* Public off-the-shelf cross-encoder reranker baseline.

## **Module 3: Custom Embedder & Reranker Training (Fits on Free T4)**

* **Fine-Tuned Dense Embedder:**  
  * Base Model: Compact encoder in the 33M–150M parameter range (e.g., ModernBERT-base or MiniLM-class) so full 3.06M-corpus re-encoding remains practical on free T4 GPUs. When using ModernBERT-base on T4 (Turing SM75, no FlashAttention-2 support), load the model explicitly with `attn_implementation="sdpa"` (or `"eager"`) at initialization time—do not mutate the attention backend after loading, which can trigger unpadded rotary embedding errors.  
  * Training Objective: Contrastive learning (MultipleNegativesRankingLoss) wrapped in Matryoshka Representation Learning (MRL) across nested dimensions (e.g., 768, 512, 256, 128).  
  * Hard Negative Mining: Mine lexical hard negatives directly from Arcvester's own BM25 index (high BM25 overlap papers that are non-relevant/uncited).  
  * Post-Training Compression: Quantize embeddings to int8 and binary; evaluate two-stage binary-in-RAM \+ int8 mmap rescoring, benchmark recall/nDCG drop, latency, and total measured index RSS (vectors \+ FAISS HNSW graph).  
* **Fine-Tuned Cross-Encoder Reranker:**  
  * Knowledge Distillation: Generate graded relevance scores on query-passage pairs using a strong teacher model (from a different model family than the eval judge), then train a compact cross-encoder reranker on those soft/graded targets.  
  * Deployment Optimization: Export to ONNX and apply int8 dynamic/static quantization.  
  * Teacher Labeling Terms: Adhere to the Phase 0 teacher-label budget/open-weight choice and verify teacher license terms for training permission.  
* **Required Ablation Matrix:**  
  * In-batch negatives only vs. BM25 hard negatives.  
  * MRL dimension and quantization sweep (768/512/256/128 x fp32/int8/binary), including two-stage binary-in-RAM \+ int8 mmap rescoring and total measured index RSS (vectors \+ FAISS HNSW graph).  
  * Model size vs. nDCG@10 vs. latency.  
  * 100k–200k subset vs. full 3.06M-paper index.

## **Module 4: Grounded Answer Generation & LLM Post-Training**

* **Base Model:** Qwen3-1.7B (clean causal LM supported natively by Unsloth on 16 GB T4, fast under stable vLLM, and usable as a 4-bit GGUF on CPU). Retain Qwen3-1.7B as the default rather than swapping blindly to Qwen3.5-2B—Qwen3.5-2B uses a hybrid Gated DeltaNet \+ Vision Encoder architecture requiring main-branch vLLM/SGLang builds and introducing extra kernel friction on Turing T4s (only reconsider if explicitly verified on T4 in Phase 0). Configure Qwen3-1.7B with `enable_thinking=False` for crisp, bounded grounded QA (or use recommended non-greedy sampling parameters if thinking mode is evaluated).  
* **Stage 1 — QLoRA Supervised Fine-Tuning (Core Requirement):**  
  * Train via Unsloth in 4-bit QLoRA on curated multi-document grounded QA examples constructed from the training split only, ensuring any synthetic data adheres to the Phase 0 teacher-label choice, license check, and teacher-vs-judge family separation.  
  * Enforce strict inline citation formatting, schema-compliant structured outputs, multi-paper synthesis, and explicit abstention when retrieved abstracts lack supporting evidence.  
  * Always export merged fp16 LoRA weights before vLLM benchmarking and serving on T4 (avoiding raw bitsandbytes LoRA serving quirks on Turing GPUs), alongside a 4-bit GGUF artifact for llama.cpp fallback.  
* **Stage 2 — GRPO Reinforcement Learning (Stretch Goal):**  
  * Run GRPO via Unsloth on Qwen3-1.7B with programmatic, verifiable rewards: (1) valid citation syntax, (2) cited IDs exist in retrieved context, and (3) entailment/NLI verification that each cited abstract actually supports the associated claim.  
  * Monitor and document reward-hacking behaviors (such as over-abstaining or stuffing citations) honestly in the final report.

## **Module 5: Agentic Loop, Router & Inference Benchmarking**

* **Agent Workflow:** Query router \-\> (if complex) query decomposition into 2–4 targeted sub-queries \-\> parallel/iterative hybrid retrieval \+ ONNX reranking \-\> deduplicated evidence buffer \-\> grounded Qwen3-1.7B synthesis \-\> deterministic \+ lightweight verification pass.  
* **Dedicated Inference Benchmarks (Kaggle 2x T4, Decoupled from Live Hosting):**  
  * Serve the merged fine-tuned Qwen3-1.7B with vLLM (comparing fp16 vs. quantized AWQ/GPTQ/4-bit) and publish reproducible benchmark scripts measuring Time-to-First-Token (TTFT), inter-token latency, p50/p95/p99 latency, and tokens/sec across concurrency levels.  
  * Benchmark ONNX/int8 retriever \+ reranker latency on CPU and 4-bit GGUF throughput via llama.cpp.  
  * Measure Modal Volume mmap random-read latency vs. copying the index to local container disk at startup, and profile Modal T4 \+ vLLM cold-start p50/p95 latency.  
* **Signature Multi-Objective Pareto Analysis:**  
  * Extend Arcvester 1.0's Pareto frontier analysis across four axes: Quality (nDCG@10 and Citation Faithfulness) vs. End-to-End Latency vs. RAM Footprint vs. Estimated Cost per 1,000 Queries.

## **Module 6: Production Engineering, CI/CD & Live Deployment**

* **FastAPI & Docker:** Clean modular repository with strict Pydantic schemas, SSE streaming, structured JSON logging, Dockerfile, and one-command docker-compose.yml that launches the full app locally with a lightweight sample index in under 2 minutes.  
* **Real GitHub Actions CI/CD (Zero Dead-End Pipelines):**  
  * On Every PR: Automated linting, unit tests (FastAPI routes, retrieval index loaders, citation parser/validator), and an automated CI eval regression gate running against a fast deterministic fixture set (blocking merges or posting metric deltas on PRs if nDCG, faithfulness, or latency regresses).  
  * On Main / Release Tag: Build and push versioned Docker images to GitHub Container Registry (GHCR), deploy the updated backend directly to Modal, deploy the static frontend to Vercel/Cloudflare Pages, and optionally sync updated model cards/eval reports to Hugging Face Hub.  
* **Observability:** Instrument the FastAPI \+ agent pipeline with Langfuse or OpenTelemetry and include screenshots/exports of real query traces in the README and blog post.

# **Section 5: Phased Build Plan & Exit Criteria**

| Phase | Focus & Key Tasks | Estimated Effort | Exit Criteria (Definition of Done) |
| :---- | :---- | :---- | :---- |
| Phase 0 | Foundations & Pre-Flight: License audit & citation-link verification, teacher-label budget/license decision, Kaggle phone verification, Modal Workspace monthly budget verification (with region selection unset), optional HF Space test, Modal/Kaggle/Colab pipeline configuration, repository & Docker skeleton creation. | \~1 week | Clean repo structure, verified license & citation verification policy, teacher-label strategy finalized, Kaggle GPU/internet unlocked, Modal monthly spend budget configured, working GPU checkpoint script to Drive/Kaggle, verified Modal hello-world endpoint. |
| Phase 1 | Eval Harness & Baselines (Milestone 1 — v2.1): Temporal/ID splits, early freeze of hand-labeled golden holdout set, 300+ query silver/gold sets, BEIR \+ 100k subset \+ 3.06M baselines (including Arcvester 1.0 LSH), bootstrap confidence intervals, LLM-judge agreement audit. | 3–4 weeks | Automated eval CLI producing reproducible JSON/Markdown scorecards with bootstrap confidence intervals, frozen golden set, documented human-vs-LLM judge agreement rate. |
| Phase 2 | Embedder, Reranker & MRL (Milestone 1 — v2.1 Release): BM25 hard negative mining, MRL embedder tuning (with explicit SDPA on T4 for ModernBERT), cross-encoder distillation, ONNX export, 3.06M int8/binary mmap re-indexing, tagged v2.1 standalone portfolio release. | 4–6 weeks | Fine-tuned retriever \+ reranker measurably beating baselines at lower RAM; quantized 3.06M mmap index verified; v2.1 Milestone 1 tagged with published HF model weights, benchmarks, and standalone writeup. |
| Phase 3 | Grounded LLM Post-Training (Milestone 2 — v2.2): Grounded QA dataset generation, Qwen3-1.7B QLoRA SFT via Unsloth, merged fp16 \+ 4-bit GGUF export, citation evals, optional GRPO run. | 4–6 weeks | Fine-tuned Qwen3-1.7B outperforming base model on citation accuracy/faithfulness with reproducible evals and exported merged \+ GGUF weights. |
| Phase 4 | Agent Loop & Benchmarks (Milestone 2 — v2.2): Query router, multi-hop agent loop, FastAPI SSE streaming, Langfuse tracing, Kaggle vLLM benchmarks (merged fp16 vs. quantized), Modal Volume mmap vs. local-disk copy benchmarking, T4 cold-start p50/p95 profiling, Pareto charts. | 3–4 weeks | Working end-to-end streaming API, full Kaggle vLLM benchmark suite, Modal storage/cold-start profile, and complete quality-latency-RAM-cost Pareto charts. |
| Phase 5 | CI/CD, Deployment & Proof (Milestone 2 — v2.2 Release): GitHub Actions CI gates, GHCR/Modal CD, static UI, HF Hub model cards, 60s demo video, technical writeup, outreach. | 2–3 weeks | Live URL running on \$0 stack, green CI/CD pipeline, public HF models, published technical blog post, and updated resume. |

# **Section 6: Free-Tier Compute & Operations Survival Playbook**

* **Checkpoint Everything:** Colab T4 sessions disconnect unexpectedly. Write all PyTorch/Unsloth training scripts to auto-resume from Google Drive or Kaggle output checkpoints every few hundred steps.  
* **Kaggle Non-Interactive Runs:** Interactive Kaggle GPU sessions time out when idle; always execute long training or encoding jobs via "Save Version \-\> Save & Run All" (up to 12 hours per run, \~30 GPU hours/week) after verifying your phone number to unlock GPU/internet access.  
* **T4 (Turing SM75) Kernel & FP16 Discipline:** Free T4 GPUs do not support native bf16 or FlashAttention-2. Configure training scripts explicitly for fp16 and gradient checkpointing, load ModernBERT-base with `attn_implementation="sdpa"` (or `"eager"`) at initialization time, and merge LoRA adapters into fp16 weights before serving or benchmarking with vLLM.  
* **Single-Pass Full Indexing Rule:** Never re-encode all 3.06M abstracts during hyperparameter sweeps. Iterate exclusively on BEIR \+ the stratified 100k–200k subset; re-encode the full 3.06M corpus exactly once for the final winning embedder using short abstracts and sharded disk-cached memmaps across sessions.  
* **Modal Credit Guardrails:** Verify and configure Modal's Workspace monthly spend budget before publishing the demo link (since adding a payment method unlocks the \$30 credit and enables overage billing). Keep container region selection turned off (to avoid 1.15x broad or 1.75x narrow region multipliers), stick to standard Functions rather than Sandboxes (\~3x CPU/RAM rate), and do not use Modal's Shared Model APIs for teacher labeling (billed per token outside the \$30 compute credit). Enforce aggressive idle scaledown, per-IP rate limits, and max token caps. Benchmark Modal Volume random-read mmap performance versus copying the compact index to local container disk at startup, measure vLLM \+ T4 cold-start p50/p95 latency, and display a "warming up" UI state.  
* **Teacher Label Caching & Licensing:** Cache all synthetic teacher labels to persistent storage so you never pay or re-run generation twice, and confirm teacher model terms permit downstream training.

# **Section 7: Proof Package, Distribution & Resume Strategy**

* **GitHub Repository:** Clean README with architecture diagram, headline benchmark table, 60-second unedited demo video/GIF at the very top, one-command local Docker setup, and links to live demo, HF Hub, and writeup.  
* **Hugging Face Hub Releases:** Publish the fine-tuned MRL embedder, ONNX/int8 reranker, Qwen3-1.7B LoRA \+ 4-bit GGUF weights, and license-compliant eval artifacts with detailed Model Cards documenting training data, hyperparameters, and limitations.  
* **Flagship Technical Writeup:** Publish one rigorous engineering blog post covering problem framing, anti-leakage methodology, hard-negative & MRL ablations, human-vs-judge agreement, Pareto frontiers, and honest failure analysis (including any GRPO quirks). Share on LinkedIn, X, and ML engineering communities.  
* **Milestone-First Release Strategy (v2.1 \-\> v2.2):** Treat v2.1 (completed right after Phase 2\) as Milestone 1—tagging, publishing weights/benchmarks, and updating your resume with a complete, verifiable 3.06M-paper retrieval system while LLM post-training and agent work continue for v2.2.  
* **Real Usage Signal:** Share the live Modal-backed demo with peers, professors, and online communities to gather real queries (even 20–50 genuine users) and inspect real Langfuse/OTel traces.  
* **Resume Optimization:**  
  * Move Arcvester 2.0 to the \#1 project position with the headline metric in the first bullet (e.g., "Fine-tuned MRL retriever \+ ONNX cross-encoder and QLoRA Qwen3-1.7B agent over 3.06M papers, improving nDCG@10 by X% (with 95% bootstrap CI) over modern baselines while cutting measured total index RAM by Y% via MRL truncation and int8/binary quantization, served end-to-end via FastAPI/Modal" — reporting the actual measured total RAM reduction, noting int8 quantization alone is a 75% vector-byte cut before MRL truncation and FAISS HNSW graph overhead).  
  * Link directly to the live demo, GitHub repo, Hugging Face models, and technical writeup.  
  * Trim lower-signal sections (such as the Roblox section) to keep the resume tightly focused on AI/ML and systems engineering.

