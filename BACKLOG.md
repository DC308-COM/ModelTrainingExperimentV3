# BACKLOG

Second view of the [GitHub Issues tab](https://github.com/DC308-COM/ModelTrainingExperimentV2/issues) — every backlog item has a matching issue and vice versa, linked both ways.

## Open

### Epic: Flash-Next abliterated QLoRA on Prod (CJ go 2026-11-21) ([#1](https://github.com/DC308-COM/ModelTrainingExperimentV2/issues/1))

CJ explicit go 2026-11-21: train `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated`
(512-expert MoE) with the comprehensive corpus and the v2 val-aware recipe +
three deltas (uncapped 1 epoch / eval every step / patience 3 + kill-safe best
LoRA). Prod `051146571531`, Free plan as-is ($200 credits), `ml.g6e.12xlarge`.
Infra side tracked in [ronin48llc/Aaron-AWS-Lab](https://github.com/ronin48llc/Aaron-AWS-Lab) issues #6-#10.

- [ ] Flash-Next trainer + entry point (MaterializedExperts, CJ deltas) ([#2](https://github.com/DC308-COM/ModelTrainingExperimentV2/issues/2)) — code written (`code/qlora_train_flashnext.py`, `code/sagemaker_entry_flashnext.py`), gate-validated on-instance pending
- [ ] Prod infra + ingress credential + corpus staging ([#3](https://github.com/DC308-COM/ModelTrainingExperimentV2/issues/3)) — templates in `Aaron-AWS-Lab/infrastructure/qwen-flashnext-prod/`, deploy pending
- [ ] Base staging job: HF download + fused-expert conversion + S3 ([#4](https://github.com/DC308-COM/ModelTrainingExperimentV2/issues/4)) — blocked on m5.4xlarge processing quota
- [ ] Feasibility gate + measurements + launch report ([#5](https://github.com/DC308-COM/ModelTrainingExperimentV2/issues/5)) — blocked on g6e.12xlarge training quota + staged data
- [ ] Full run + telemetry + burn warnings + best-adapter export ([#6](https://github.com/DC308-COM/ModelTrainingExperimentV2/issues/6)) — blocked on gate

## Done

- [x] v1 → V2 AWS content migration (2026-11-21, committed directly; no issue — predates epic)
- [x] 27B experiment: Run 2, Run 3, four-way benchmark, exec summary, Lab teardown (see `AWS_RUN_LOG.md`; ran under v1/Aaron-AWS-Lab tracking)

*Proudly Made in Nebraska. Go Big Red! 🌽 <https://xkcd.com/2347/>*
