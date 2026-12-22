# Battery SOH estimation from charging signals

This project estimates the state of health (SOH) of a lithium-ion cell from its charging curve. It uses **621 cycles from four NASA cells**. Each test fold holds out one entire cell, so the model never trains on other cycles from the test cell.

**Main finding.** For linear regression, adding six charging features to constant-current duration reduced the mean absolute error (MAE) from 2.230 to **0.857 percentage points**. That is a 61.6% reduction on these four cells. A separate experiment that chose both the model and the features using training cells alone gave **1.160 percentage points**.

[Review the calculations](Review.ipynb) · [Dataset](data/processed/features.csv) · [All 15 configurations](results/macro_scores.csv) · [Predictions](results/predictions.csv) · [中文说明](#中文说明)

![Observed and predicted SOH for each held-out cell](figures/06_loco_curves.png)

## What the test measures

SOH is the measured discharge capacity divided by the rated capacity of 2.0 Ah, multiplied by 100. The discharge provides the label. The predictors come from the preceding charge. Cell ID and cycle number serve only as identifiers. This is a capacity estimate after charging, not a forecast of remaining cycle life.

Of 636 discharges, 621 had a usable charge record. Eight had multiple candidate charges, three had none and four did not cover the voltage window. The [cycle audit](data/processed/cycle_audit.csv) records each decision. B0005, B0006 and B0007 contribute 164 samples each, and B0018 contributes 129.

| Input set | Measurements |
| --- | --- |
| CC | Time on the constant-current plateau, using a 1.425 A threshold |
| Window | Time from 3.90 to 4.10 V during constant-current charging |
| All7 | Both durations above, time to 0.1 A after the plateau, mean voltage rise rate, temperature change on the plateau, peak charging temperature through 0.1 A and the log-current decay rate |

## Cross-cell results

Each row reports MAE in SOH percentage points. We compute MAE within each test cell and average the four values with equal weight. Hyperparameter tuning uses leave-one-cell-out splits within the three training cells.

| Regressor | CC | Window | All7 |
| --- | ---: | ---: | ---: |
| Linear regression | 2.230 | 3.231 | **0.857** |
| Gaussian process (GPR) | 1.840 | 2.737 | 0.951 |
| Support vector regression | 1.717 | 2.686 | 1.859 |
| Random forest | 2.158 | 2.665 | 2.793 |
| XGBoost | 2.094 | 2.612 | 3.021 |

The lowest error in this table describes a **fixed configuration** compared across all four test folds. For a new cell, the best configuration is unknown. The [nested selection experiment](results/nested_scores.csv) selected All7 linear regression in three folds and All7 GPR when B0018 was held out. On B0018, GPR scored 1.911 points versus 0.700 for linear regression. This difference accounts for the gap between 1.160 and 0.857.

### Voltage noise

The [noise test](voltage_test.py) adds Gaussian noise to the held-out voltage trace before extracting features. Models stay fixed. Each nonzero level has ten trials.

| Standard deviation | 0 mV | 2 mV | 5 mV | 10 mV |
| --- | ---: | ---: | ---: | ---: |
| Linear, All7 MAE | 0.857 | 0.863 | 0.877 | 0.911 |

At 10 mV, one of 6,210 perturbed traces failed the voltage-window check ([B0006, cycle 151](results/noise_failures.csv)). The reported MAE covers successful extractions. Four cells and simulated voltage noise give limited evidence about performance under different charging protocols, temperatures or sensor drift.

## Reproduce the experiment

The reference run used Python 3.14.6 and seed 2026. Run the commands from the repository root in a fresh virtual environment.

```bash
git clone https://github.com/zoueric833-maker/Battery-SOH-Estimation.git
cd Battery-SOH-Estimation
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS/Linux. Install the dependencies and choose one run mode.

```bash
python -m pip install -r requirements.txt
python run.py
```

- **Full run** — `python run.py` downloads missing MAT files from the pinned mirror, verifies their Git blob IDs, rebuilds features, trains models, simulates voltage noise, checks predictions and generates seven figures. For Chinese plot labels, install a font such as Noto Sans CJK SC or Microsoft YaHei. Use `python run.py --no-plots` to skip plotting.
- **Offline training** — `python run.py --offline` retrains all 15 configurations and the nested selection procedure using the included table. Once dependencies are installed, no network or MAT files are needed. This mode leaves the archived noise results and figures unchanged.
- **Review only** — open [Review.ipynb](Review.ipynb) in VS Code or Jupyter with a Python kernel and pandas. The notebook recalculates the main scores from the saved predictions without training.

Rerunning replaces the corresponding output tables. Training creates 60 fold estimators and a final refit in `models/`. Only held-out predictions enter the reported scores. The all-cell refit has no independent test set.

| Files | Purpose |
| --- | --- |
| [prepare.py](prepare.py) · [schema](data/processed/schema.json) | Align records, calculate features and define folds |
| [train.py](train.py) · [inner search](results/inner_search.csv) | Tune and fit the five regressors |
| [check_models.py](check_models.py) · [run metadata](results/run.json) | Check sample lineage, fold separation, 9,315 predictions and 15 aggregate scores |
| [Noise results](results/noise_macro.csv) · [per-cell trials](results/noise_by_cell.csv) | Inspect sensitivity to simulated voltage noise |
| [charts.py](charts.py) · [model_charts.py](model_charts.py) | Regenerate the [figures](figures) |

## Data provenance

B. Saha and K. Goebel (2007), *Battery Data Set*, [NASA Ames Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/). The repository includes the derived tables. The four raw MAT files come from a [pinned public mirror](https://github.com/psanabriaUC/BatteryDatasetImplementation/tree/0007aead10cb85aafdd11fb3de1d64186c7c6c05/battery_data). If the automatic download is unavailable, place the four files listed in [sources.csv](data/processed/sources.csv) in `data/raw/` and run the full command again.

## 中文说明

本项目用充电过程中的电压、电流和温度估计锂电池健康状态。每轮用三节电池训练，留出一整节电池测试，四节电池轮流作为测试对象。七特征线性回归的平均绝对误差为 0.857 个百分点。仅凭训练电池选择特征和模型时，误差为 1.160 个百分点。

在 VS Code 中打开仓库根目录。安装依赖后，运行 `python run.py --offline` 即可用仓库中的 621 条样本重新训练。运行 `python run.py` 会自动下载并核对原始文件，完成预处理、训练、噪声实验、结果复核和绘图。若只想核对报告数字，可直接打开 [Review.ipynb](Review.ipynb)。
