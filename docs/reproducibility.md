# Reproducibility

## Scope

This guide covers recommendation training, evaluation and serving.
[Download the model weights](checkpoints.md), [prepare user histories](data.md)
and [generate teacher scores](training.md) separately.

## Evaluation protocol

Training uses mixed sets of eight candidates. Evaluation uses one observed
target and 99 fixed, randomly sampled unobserved candidates. Negative sampling,
candidate order, item content, visible feedback, and split membership are
bound to preparation manifests and checkpoint identities. Use the same candidates
for every method.

Both domains use 2,000 development users for checkpoint selection. The main
recommendation table reports the following development cohorts.

| Domain | Users | Relation to checkpoint selection |
| --- | ---: | --- |
| Books | 5,000 | All development users, including the 2,000 selection users |
| Video Games | 3,000 | Development users outside the selection subset |

Users without a scorable query contribute zero to the cohort average.

The main Books results and the [matched ablations](ablations.md) come from
separate runs. Use the batched LastToken baseline for the readout and
distillation comparisons.

## Serving measurements

The recommendation serving comparison uses a frozen model and trace on one
H100, 100 candidates per request, and request concurrencies 1, 8, 32, and 64.
Throughput is measured in candidate scores per second. End-to-end timing
includes request preparation, process communication, queueing, model
execution and score delivery.

| Concurrency | Independent scoring | Shared history | Shared history + CUDA Graph |
| ---: | ---: | ---: | ---: |
| 1 | 520.53 | 2,503.55 | 8,870.36 |
| 8 | 921.45 | 9,480.19 | 20,740.56 |
| 32 | 881.61 | 19,883.01 | 25,506.11 |
| 64 | 851.48 | 24,953.95 | 26,403.98 |

The paper's execution ablation holds the trained model and item vectors
fixed, with cross-request prefix caching disabled. The independent and
shared modes also differ in scheduling and input preparation. Compare
the two shared-history columns to measure the effect of CUDA Graphs.

Use the pinned environment and source-checked overlay in [serving.md](serving.md).
Run numerical checks before measuring speed and retain the actual software
versions, weights, precision, candidate sets, concurrency, timing scope,
latency distribution, and warmup policy with new measurements.

## Checkpoint compatibility

Checkpoints save tensor state dictionaries. Exact training resume binds the
source, configuration, data, teacher cache, optimizer state, and random state.
Source changes can invalidate an old resume identity even when model weights
have the same shapes. Protocol identifiers preserve file compatibility.
