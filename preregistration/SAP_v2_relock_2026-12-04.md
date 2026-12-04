# SAP v2 re-lock (SAP v2 and SAP v2-Ext), written before re-execution

- Lock written (local time): 2026-12-04 16:40:02 +08:00
- Reason: the earlier lock dates in the knowledge base (2026-12-04) carry no time of day, and the plan file was last modified after the first model outputs were produced, so the lock order cannot be verified from the records. This file re-locks the same plan before any re-execution.
- Plan text below is an unedited extract of sections 12 and 14 of 10_AI公开数据集方法研究_PTBXL.md. SHA-256 of the extract (UTF-8, LF joined): 794E8AFECF4D81C7F987F559D17294C9D593609BA6C88A53F3A4CE01FDDA5030
- Previous outputs are retained, not deleted: D:\Cby\AI_public_data\results_v2_prelock_20261204\ and the renamed caches with suffix _prelock. The re-execution writes to a fresh esults_v2\.
- Rule: the outputs of this re-execution are the primary results. The pre-lock outputs are compared as a reproducibility check, and any difference in reported numbers is stated in the manuscript.

## Scripts (SHA-256, identical in knowledge base and public repository scripts/)

| File | SHA-256 |
|---|---|
| cache_v2.py | 6B356A7AA1AE8C4CB515355826B854842B4C7EA57F835E00D4370679F2DA703D |
| train_eval_v2.py | 63067C7AE9B171303C751328FA1D8175CC6C7614BC734DE89A8232B0DEEEA04A |
| aggregate_v2.py | 62B3B7BB6269E374E7ABE39DD2624243FDDCEAF12CCC95BB9EE20F6974A489C4 |
| prep_chapman_v2.py | 873AB6307D58A5093C0C4165AE8C97E87EA845A6742194DAF8C5F8A65E0E6139 |
| eval_chapman_v2.py | 5143DFB10405951ABDB5F38FBC8E4C0B6C51FDBB654FF2016BA9FB19B33AF5D4 |
| compare_m3_vs_m2.py | D9FD2B5DA3A203985A5B35688B34BD3586CE678B734DD1314CB4C1634137DAD7 |
| audit_chapman_subcohort.py | 3F5BF0921DC71D2D1D997EE16EB29F6B420A0FCB8C3271ABB454689ACAA974B8 |
| sensitivity_af_flutter.py | CB5BFAD826F772FD895A8D6AFA494F589D58F2B57CB11DE46695162BD5364731 |
| cache_signals.py | 62350D8FADED69ECBCAFE7CAE58A28A64A629BC0B5E4A96937F9A00734BACBF9 |
| train_eval.py | F7B81267F2B89714C497F6C26EFD431AB12DABB8D61274041928E1B201B8E912 |

## Pre-lock outputs (for comparison)

| File | SHA-256 | Last write |
|---|---|---|
| summary_v2.md | 83C3EBDE46B0EA360BFDC3F548FEF2B4CE1EA3972A7F142433CF3F7D343C4198 | 2026-12-04 09:17:36 |
| summary_chapman_v2.md | B43AB0D025B75DF280BF701AB7F47FAB36A9270E485745B4CFAA3E7BC9FB017D | 2026-12-04 10:24:06 |

## Execution sequence (no edits to scripts between lock and execution)

1. python cache_v2.py
2. python train_eval_v2.py --schedule ablation12   (M1_SpecHarm_12L, M2_FineST_12L, M3_BeatODVRep_12L; seeds 0,1,2)
3. python train_eval_v2.py --schedule leads        (M3_BeatODVRep_6L, M3_BeatODVRep_3L; seeds 0,1,2)
4. python aggregate_v2.py
5. python prep_chapman_v2.py
6. python eval_chapman_v2.py                       (24 weights: SAP v1 M0 12/6/3L unchanged; SAP v2 M1, M2, M3 re-trained in steps 2-3)
7. python compare_m3_vs_m2.py; python audit_chapman_subcohort.py; python sensitivity_af_flutter.py (post hoc, no training)

## Plan text (verbatim extract)

## 十二、SAP v2 增补方案（先定后跑；2026-12-04 锁定）

为在不修改首轮 SAP v1 基线结果（`D:\Cby\AI_public_data\results\` 完整保留）的前提下，严格验证上述方法改进对 PTB-XL 第 10 折与 CPSC2018 外部零样本迁移（及 12→6→3 导联缩减）的真实增益，预先锁定本增补方案后再执行第 10 折与外部集评估：

1. **输出隔离**：全部 SAP v2 结果存入 `D:\Cby\AI_public_data\results_v2\`，脚本 `scripts\ptbxl_cpsc\cache_v2.py`、`train_eval_v2.py`、`aggregate_v2.py`。
2. **数据与划分不变**：PTB-XL folds 1–8 训练、fold 9 早停与选阈值、fold 10 仅测一次、CPSC2018（`n=6,877`）仅零样本评估一次；3 个固定随机种子 `{0, 1, 2}`；统计为 PTB-XL 患者聚类 2,000 次 bootstrap、CPSC 记录级 2,000 次 bootstrap 及与 `M0 (SAP v1)` 的配对 bootstrap 差值 95% CI。
3. **固定超参（仅由第 9 折确定）**：AdamW（`lr=1e-3, weight_decay=1e-2`），OneCycleLR，最多 30 轮（patience=7，监控 fold 9 共同 4 类 `macro4`），batch=128；增强为记录内增益 ×[0.8, 1.2] + 高斯噪声（strip σ=0.01，beat/vent σ=0.005）；`λ_ortho=0.1, λ_caf=1.0, detach_phys=True`。每导联归一化尺度仅由 PTB-XL folds 1–8 计算。
4. **消融与导联实验矩阵（共 15 次新训练，对照首轮 `M0`）**：
   - `M0_RawBase`：SAP v1 已有结果（12L / 6L / 3L × 3 种子）。
   - `M1_SpecHarm_12L`：0.5–45 Hz 滤波 + `ResNet1D` 6 头（495,110 参数），12L × 3 种子（检验单纯滤波的作用）。
   - `M2_FineST_12L`：0.5–45 Hz 滤波 + `ResNet1D` 10 头（含 `STD_, STE_INJ, ST_dev, STTC_form`，495,626 参数），12L × 3 种子（检验单纯细粒度标签对齐、无心室复极分离流的作用）。
   - `M3_BeatODVRep_{12,6,3}L`：完整 `BeatOD-VRep`（约 68.2 万参数），12L / 6L（I, II, V1, V2, V4, V5）/ 3L（I, II, V2）× 3 种子。
5. **预设评估口径（运行前写死）**：
   - **SAP v2 主终点（外部对齐口径）**：CPSC2018（`n=6,877`）共同 4 类 macro AUROC，其中 `M2`、`M3` 对外部 `STD ∪ STE` 评估预先指定的物理对齐输出 `ST_union = 1 − (1 − p_STD)(1 − p_STE_INJ)`（`M0`、`M1` 无细粒度头，沿用 `STTC` 头；同时亦报告 `M2/M3` 的原生 `STTC` 头与 `ST_dev` 头结果以保完全透明）。
   - **预设 STTC 亚组与混杂审计**：报告 CPSC 上 `STD vs non-STTC`、`STE vs non-STTC`、`NORM vs STD`、`NORM vs STE`、`no-AF` 子集、`{NORM, STTC, CD}` 三类子集 AUROC；报告 CPSC 上 `AF=1 & STTC=0` 相对 `NORM=1` 的 ST 假阳性概率差；报告沿用 PTB-XL 第 9 折 Youden 阈值的 CPSC 灵敏度/特异度，以及 CPSC 未补零（`n=6,867`）与至少含 1 个共同标签（`n=5,734`）敏感性分析。

---

## 十四、SAP v2-Ext：第二独立外部多标签队列（`ecg-arrhythmia 1.0.0`）零样本验证方案（先定后跑，2026-12-04 锁定）

在 **尚未对 `ecg-arrhythmia 1.0.0` 运行任何模型预测之前**，仅基于头文件元数据、官方 Challenge 2021 SNOMED 字典与信号完整性核验锁定本方案：

1. **数据与质控**：PhysioNet `ecg-arrhythmia 1.0.0`（Chapman-Shaoxing + Ningbo，CC BY 4.0，共 45,152 条）。核验发现 2 条上游损坏头文件（`JS01052.hea`、`JS23074.hea`），预先剔除；其余 **`n = 45,150` 条** 全部为 12 导联、500 Hz、5,000 点（10 秒）、增益 `1000/mV`、标准导联序 `I..V6`（且与 `wfdb.rdrecord` 差值 0.0）。另记录含零方差导联与起搏器（`10370003`）子集作敏感性分析。
2. **先定标签映射（对照 SNOMED-CT）**：
   - `NORM`（`n = 16,624`）：`#Dx` 仅包含 `{426783006 SR, 426177001 SB, 427393009 SA}`（经 PTB-XL 实测验证，仅含同类纯窦律/窦缓/窦不齐者 `NORM = 99.94%`）；另报仅 `{426783006 SR}`（`n = 5,908`）敏感性口径。
   - `AF`（`n = 1,780`）：`164889003`（Atrial Fibrillation，严格排除心房扑动 `164890007`）。
   - `CD`（`n = 5,000`）：全传导阻滞集合（`1AVB, LBBB/CLBBB, RBBB/CRBBB, IRBBB, LAnFB, LPFB, NSIVCB, ILBBB, BBB, AVB, 2AVB, 3AVB, MoI`）；另报 CPSC 等价窄口径（`1AVB/LBBB/CLBBB/RBBB/CRBBB`，`n = 3,183`）作敏感性分析。
   - **双层 ST-T 评估口径**（充分利用本库兼有严格偏移与宽泛 T 波穷尽标注的特点）：
     - **口径 A（严格物理 ST 偏移 `ST_strict`, `n = 1,809`）**：`{429622005 STD (1,668), 164931005 STE (176)}`，与 CPSC2018 同口径，`P(ST_strict | AF) = 11.4%`；`M2/M3` 使用预先指定的 `ST_union` 输出（`M0/M1` 用 `STTC` 头）。
     - **口径 B（宽泛穷尽 ST-T `ST_broad_all`, `n = 13,218`）**：`ST_strict ∪ {428750005 NSSTTA, 55930002 STC, 164930006 STIAb, 164934002 TAb, 59931005 TInv}`，与 PTB-XL 穷尽 STTC 接近，`P(ST_broad_all | AF) = 53.3%`；评估模型各自 `STTC` 头（并附 `STTC_form` 与 `ST_union` 对比）。
3. **评估对象与零迁移纪律**：直接加载已训练完成的 24 个权重（SAP v1 `M0` 12/6/3L + SAP v2 `M1` 12L、`M2` 12L、`M3_BeatODVRep` 12/6/3L × 3 种子），**不重训、不微调、不重选阈值**（仍沿用 PTB-XL 第 9 折指标阈值）；预处理沿用 `0.5–45 Hz` 零相带通 + `(I, II, V2)` 中位心搏提取。统计采用 2,000 次记录级（配对）Bootstrap 95% CI。

---

