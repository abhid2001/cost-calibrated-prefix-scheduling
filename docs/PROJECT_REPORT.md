# Project Report

## Methodology and technical approach

This project studies how a live LLM server should order requests when their prompts share cached prefixes. It uses the pretrained Qwen2.5-7B-Instruct transformer through pinned SGLang, rather than training a new model. Each question is run in one of four reasoning modes: Direct, chain-of-thought, three-sample self-consistency, or a bounded seven-call Tree of Thoughts graph. The server logs actual cache matches, admission order, first-token timing, and CUDA-event prefill time.

The comparison includes FCFS, k-LPM prefix matching, a calibrated policy that estimates prefill time saved by reuse, and an optional dependency-aware extension. All policies use the same oldest-first fairness cycle; only their cache-ranked choices differ. The predictor is fitted only on development prompts and accepted only after held-out checks. This avoids using evaluation questions to tune scheduling.

## Experiments and evaluation

The final comparison used one H200 `3g.71gb` MIG slice, three frozen trace seeds, 100 GSM8K questions per seed, a fixed 512-token budget, cold-cache reset before every policy, and complete live admission/cache/GPU-prefill telemetry. All 12 policy-by-seed workloads completed 100 questions and 300 requests with zero validation errors.

| Policy | Mean p95 question latency, 95% interval (s) | Mean throughput (questions/min) |
| --- | --- | ---: |
| FCFS | 37.07 [32.94, 41.19] | 12.09 |
| k-LPM | 29.99 [23.32, 36.67] | 12.08 |
| Calibrated | 28.06 [24.36, 31.76] | 12.09 |
| Dependency-aware | 30.01 [23.88, 36.13] | 12.12 |

The broader held-out calibration covered 1,164 of 1,200 measurements (97.0%), with 0.579 ms MAE and 5.48% pairwise ranking error. In the live matrices, the calibrated and dependency-aware policies covered about 83–84% of candidates and used explicit baseline fallback for about 78–79 admissions per seed. Calibrated scheduling had the lowest mean p95 latency in this small comparison. The intervals overlap, so this is evidence for further study, not proof of a universal advantage. Dependency-aware scheduling made about 147 dependency-score decisions per seed but did not beat calibrated latency.

The experiment remains limited to three seeds, one model, one hardware slice, one moderate arrival-rate selection, and a deliberately constrained single-request, unchunked-prefill server. It should not be generalized to unconstrained production serving. Accuracy is reported as a quality guardrail, not as a scheduler metric.

## Ethical considerations and AI-use disclosure

The scheduler can change whose requests wait longer. Prefix-oriented policies may systematically favor users whose prompts resemble cached work, so fairness-cycle logs and queue-wait distributions are retained and should be reviewed before deployment. The project uses public GSM8K questions; a production version must avoid retaining sensitive prompts or cache-derived identifiers in logs. Reduced prefill work can lower compute use, but repeated evaluation and cache retention also consume energy and memory. The live admission patch is experimental and should not be used for safety-critical or multi-tenant production scheduling without isolation, privacy review, and broader load testing.

OpenAI Codex was used for implementation assistance, debugging, documentation drafting, and experiment orchestration. All reported claims were checked against repository tests, recorded provenance, and completed live H200 validation artifacts; AI-generated text was reviewed and edited for this report.
