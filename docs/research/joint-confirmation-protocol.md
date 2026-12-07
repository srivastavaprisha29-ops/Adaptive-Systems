# Joint inference confirmation protocol (proposed, not executed)

## Hypothesis
A frozen resource-aware policy combining conditional depth and feature representation improves p95 response latency by at least 5% over the strongest eligible fixed comparator, with a simultaneous lower confidence bound on all-request accuracy difference of at least -1 percentage point.

## Separation
Development factorial and FIFO panels are not confirmatory. Freeze model checkpoints, thresholds, action eligibility, policy, workload definitions, comparator set and analysis code before acquiring or inspecting independent labels. Use a provenance-verified external CIFAR-10-compatible panel (candidate: CIFAR-10.1); audit overlap and licensing, and assess power before committing to a sample size. No tuning on confirmation data. If insufficient power, report inconclusive.

## Comparators and endpoints
Include full FP32, fixed grid, compact encoder, all eligible fixed factorial pathways, and fixed policies with equivalent admission control. Select strongest comparator using development evidence only, and retain all eligible comparators in simultaneous confirmation. Compare matched arrival schedules, same images, same deadlines and equivalent resource limits. Count abstentions and errors as incorrect; report coverage, correct-on-time fraction and deadline misses. Do not infer improvement from latency among completed requests alone. Require full coverage for the primary latency endpoint; separately report overload behavior.

## Replication
At least six paired sessions per prespecified workload; randomized balanced execution order; separate runner instances with recorded environment. Treat sessions, not individual requests, as latency replication units. Repeated images are not independent quality samples. Report simultaneous one-sided confidence bounds with familywise alpha 0.05 across comparisons and workload levels. Require lower latency improvement bound >=5% and accuracy difference lower bound >=-1pp. Report uncertainty and failures, not only successful conditions.

## Resource measurements
Record process peak RSS using isolated subprocesses, sampling resolution and shared model residency. Feature payload is not peak memory. INT8 storage is not INT8 arithmetic. Measure energy only with a supported calibrated counter, including idle/background methodology; otherwise mark unavailable.

## Decision
No automatic promotion. Require raw evidence integrity, independent panel provenance, complete matched sessions, all primary gates, and manual scientific review. Freeze this protocol's final dataset, sample size, workload and comparator manifest before confirmation; this document alone does not establish preregistration or eligibility.
