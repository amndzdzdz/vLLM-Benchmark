# AAML course project: vLLM Benchmark on the following workloads:

### 1. Workload: Scalability

Research Question: How does inference throughput and latency scale with increasing
compute resources (multi-GPU Tensor Parallelism in vLLM) ?

- Model: Llama 3.2 3B (FP16)
- Dataset: ShareGPT (conversational prompts of varying length)
- Parameter varied: Number of GPUs N ∈ {1, 2, 4} using Tensor Parallelism in vLLM;
- Metrics: Throughput (tokens/s), latency p50/p95/p99, GPU/RAM memory utilization
per worker
- Scaling: Strong scaling: S(n) = T(1)/T(n), efficiency E(n) = S(n)/n
- Rigor: ≥3 GPU/worker configurations; ≥3 runs per config; error bars (95% CI) on all
plots

### 2. Workload: Quality/Performance Tradeoff

Research Question: How do different quantization levels affect model accuracy vs.
inference speed and memory cost? What is the Pareto frontier?

- Model: Llama 3.2 3B across quantization levels
- Dataset: MMLU (for accuracy evaluation)
- Parameter varied: vLLM: FP16, INT8, AWQ 4-bit | llama.cpp: F16, Q8_0, Q4_K_M
- Metrics: MMLU accuracy (quality), throughput (tokens/s), memory footprint (compute
cost)
- Analysis: Pareto frontier plot: accuracy vs. throughput, accuracy vs. memory
- Rigor: ≥3 quantization configurations per system; ≥3 runs per config; error bars

### 3. Workload: Scheduling & Batching Strategy

Research Question: How does request batching and concurrency affect throughput, latency, and fairness under realistic load patterns?

- Model: Llama 3.2 3B (FP16)
- Dataset: ShareGPT
- Parameters varied: Max batch size ∈ {4, 16, 64, 256} — vLLM --max-num-seqs
Concurrency / request rate ∈ {4, 16, 64, 128} simultaneous clients
Scheduler: vLLM continuous batching vs. static batching baseline
- Metrics: Throughput (tokens/s & requests/s), latency p50/p95/p99
Time-to-first-token (TTFT) — measures scheduling lag
Per-request tail latency by prompt-length bucket (fairness)
KV cache utilization & preemption rate
- Analysis: Throughput–latency tradeoff curve across batch sizes
TTFT vs. concurrency: saturation point identification
Latency distribution by request-length bucket (stacked box plots)
- Rigor: ≥4 batch-size configs; ≥3 runs per config; error bars (95% CI); separate results per prompt-length bucket