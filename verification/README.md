# Release verification

- Initial checkpoint tensors and forward outputs matched the preserved complete implementation exactly for all six node counts, using 128 channels, batch 1, on CPU.
- Two training updates with 8 channels matched predictions, gradients and Ranger-updated tensors exactly.
- All six dataset-specific preprocessing paths matched the prior input/target windows, calendar channels and offsets on 64-row fixtures. Historical prepared PEMS08 samples also matched.
- Six separate 2-epoch CPU pipelines passed preparation, gradient/missing-target preflight, training, validation, test and cache export. Metrics were independently recomputed from the exported caches.
- A one-epoch interruption followed by epoch 2 exactly matched uninterrupted model tensors, optimizer state, random states and batch order. Re-running a completed suite skipped training and inference.
- Source syntax, public module exports, source locks, archive CRC and all six bundled raw-file checksums were checked.

These checks validate this code delivery. They are not full-dataset GPU experiments or paper performance results.
