# SignalCare Prune Track Benchmark

| Variant | Params | Size (KB) | Load Time (ms) | Inference Mean (ms) | Inference P95 (ms) | Unseen-Signer Top-1 | Unseen-Signer Top-3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline_fp32 | 350,138 | 1364.37 | 3.792 | 0.385 | 0.426 | 29.17% | 59.17% |
| pruned_fp32 | 98,282 | 384.03 | 2.929 | 0.154 | 0.170 | 16.67% | 35.83% |
| pruned_int8 | 98,282 | 112.64 | 9.656 | 0.243 | 0.357 | 16.67% | 35.83% |
