# SignalCare Metrics Sheet

**Status:** Prototype (unvalidated by ISL experts or clinicians)  
**Last Updated:** 2026-12-13  
**Rule (H5 / H10):** Record measured values only. PRD targets are goals, never results. Write `NOT MEASURED` where no real run exists.

| Metric | How Measured | Set | PRD Target | Measured |
|---|---|---|---|---|
| Unseen-signer top-1 accuracy | Test signer `S05` only (`120` takes, `12` Wave 1 classes; trained on `S01` `136`, val `S03` `128`) | Sign test set (`S05`) | 85% | **29.17% (`35/120`, baseline FP32)** / **16.67% (`20/120`, pruned INT8)** |
| Unseen-signer top-3 accuracy | Test signer `S05` only (`120` takes) | Sign test set (`S05`) | — | **59.17% (baseline FP32)** / **35.83% (pruned INT8)** |
| Per-class accuracy and confusion matrix | Test signer `S05` only | Sign test set (`S05`) | Report all | Reported in [`artifacts/reports/train_metrics.json`](../artifacts/reports/train_metrics.json) & [`preds_baseline_fp32.csv`](../artifacts/reports/preds_baseline_fp32.csv) |
| Confident-wrong rate | Accepted as single candidate (`>= 0.85`, margin `>= 0.20`) but wrong | Sign test set (`S05`) | Report | **0.0% (`0/9` FP32; `0/3` pruned INT8)** |
| Candidate shown, retry and top-2 rates | Gating counts | Sign test set (`S05`) | Report | FP32: `single 7.5% / top2 17.5% / retry 75.0%`; INT8: `single 2.5% / top2 28.3% / retry 69.2%` |
| Sign end to candidate shown | Hardware spikes (`spike1.html`, `spike2.html`) | Desktop Chrome | 1.5 s | MediaPipe CPU `25.2 fps` (`39.31 ms` mean); ONNX INT8 `0.243 ms` mean (`9.656 ms` load) |
| Parser accuracy | Cards matching expected | 30 phrases (`data/parser_test_30.json`) | 90% | `NOT MEASURED` — parser end-to-end eval pending |
| Validator rejection of bad cards | Rejected over total | Validator tests (`data/validator_tests.json`) | 100% | **12/12 (100%) on Python reference impl** (4/4 must-reject, 8/8 must-accept) |
| Emergency flags | Alerts matching expected | 17 scenarios (`data/emergency_cases_17.json`) | 100% | **17/17 (100%) on Python reference & TypeScript kiosk port** |
| Patient correction rate | Crosses over total confirmations | Test sessions | Report | `NOT MEASURED` |
| Intake completion time | Stopwatch | Test sessions | 3 min | `NOT MEASURED` |
| Slots complete in final report | Complete over total | Test sessions | 90% | `NOT MEASURED` |
| Data composition | Takes per source tag and per sign | `takes/` (`S01`, `S03`, `S05`) | Report | `400` parsed (`398` raw >=10f; `384` active >=15h kept: `136` S01 + `128` S03 + `120` S05; `100% team imitation`) |

> **Important Disclosure:** Sign vocabulary is not yet validated by ISL experts, and emergency rules R1–R7 are draft and not reviewed by clinicians. Real unseen-signer accuracy (`29.17%` FP32 / `16.67%` INT8 on `S05`) reflects training on `1` team-imitation signer (`S01`, `136` takes) and requires multi-signer data collection (`>= 3–4` training signers) before deployment.
