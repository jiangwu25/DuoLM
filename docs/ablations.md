# Small, controlled ablations

Keep the same prepared candidate groups, candidate seed, public model revisions,
teacher cache, effective query batch and fixed checkpoint selector within each
comparison. Each JSON configuration runs directly with the training
command. Use a new output directory for each run.

## Main recipe and matched fast recipes

The main Books run (`configs/books/student.json`) uses V3 LastToken,
microbatch 1 and legacy input assembly. For readout and distillation
comparisons, use `configs/ablations/default.json`. It keeps the same objective
and readout with microbatch 8, batched input assembly, a fused optimizer and
pretokenized items.

| Config under `configs/ablations/` | Change from its reference | Comparison scope |
| --- | --- | --- |
| `default.json` | Fast V3 LastToken reference | Matched readout reference |
| `mem1.json` | A learned memory-token readout, one vector | Compare with `default.json` |
| `perceiver1.json` | One-query Perceiver readout | Compare with `default.json` |
| `ce-only.json` | CE without teacher KL | Compare with `default.json` |
| `beta09.json` | Final KD interpolation weight 0.9 instead of 0.5 | Compare with `default.json` |
| `tau2.json` | KD temperature 2 instead of 1 | Compare with `default.json` |
| `v1.json` | Feedback-conditioned item encoding (V1/FIE) | Compare with `configs/books/student.json` |

V1 encodes ratings with each history item. V3 passes ratings directly to
the ranker, so it can precompute item tokens once per title. Compare V1
with the main V3 recipe at microbatch 1.

For a KD experiment:

```bash
python -m duolm.train_next_item \
  --config configs/ablations/mem1.json --teacher-cache runs/books-cache \
  --data-dir data/books/candidates --output runs/books-mem1 --device cuda
```

For CE-only, omit the teacher cache:

```bash
python -m duolm.train_next_item \
  --config configs/ablations/ce-only.json \
  --data-dir data/books/candidates --output runs/books-ce-only --device cuda
```

Select checkpoints on the fixed `selector` subset and evaluate them on the
same disjoint `report` users. Keep `resolved-config.json`, the run and checkpoint
manifests, and the predictions for each experiment.
