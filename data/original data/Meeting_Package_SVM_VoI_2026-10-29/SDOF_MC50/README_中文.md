# SDOF_MC50 数据说明

## 数据规模

- 50 条随机响应实现（`realization_id = 1,...,50`）
- 每条实现包含 200 个覆盖 D1/D31/D33 公共18个月区间的时间状态
- 每个时间状态包含 D1、D31、D33 三条配对观测
- 总计 10,000 个配对状态、30,000 行特征
- 每行包含与现有 VoI-SVM 程序一致的13个特征，其中主模型使用6个频域特征

## 正确的数据解释

这50条数据是：

> 在原始基准温度历程和D1/D31/D33损伤演化规律给定的条件下，由50组独立随机荷载、环境激励和过程噪声产生的随机响应实现。

每条实现都重新生成：

- 长期持续活荷载；
- 短期/间歇活荷载；
- 人群频带随机激励；
- 交通频带随机激励；
- 过程噪声。

同一个 `realization_id + state_index` 下的D1、D31和D33使用相同外部激励，实现受控配对比较；三行必须始终保留在同一个数据分区。

## 不能做的表述

这50条实现不能称为：

- 50座独立的真实结构；
- 50次独立的实测腐蚀试验；
- 50条完全独立的温度历程；
- 50种不同的损伤发展规律。

温度历程和D31/D33损伤比例来自同一个原始SDOF基准。因而，这个测试评估的是：

> 在相同物理演化规律下，模型对未见随机荷载、激励和噪声实现的泛化能力。

它不单独证明模型可以推广到全新的气候、结构参数或损伤规律。

## 固定的数据划分

| split | realization_id | 实现数 | 行数 |
|---|---:|---:|---:|
| TRAIN | 1–28 | 28 | 16,800 |
| VALIDATION | 29–40 | 12 | 7,200 |
| TEST | 41–50 | 10 | 6,000 |

应直接使用CSV中的 `split` 字段。禁止把30,000行随机打散后重新划分，因为那会破坏轨迹级独立性和三类配对关系。

## 主要文件

- `SDOF_MC50_features.csv`：完整特征表，适用于MATLAB、Python和R。
- `SDOF_MC50_features.mat`：MATLAB表格变量 `Tall` 和生成配置 `config`。
- `generation_config.json` / `generation_config.mat`：参数、时间索引和随机种子配置。
- `SDOF_MC50_validation.txt`：数据完整性与频率选择验证报告。
- `trajectories/trajectory_001.csv` 至 `trajectory_050.csv`：可断点续跑的单条实现文件。

## MATLAB读取示例

```matlab
load(fullfile('SDOF_MC50','SDOF_MC50_features.mat'),'Tall','config');

featureNames = { ...
    'f_peak','spectral_centroid','spectral_bandwidth', ...
    'e_low','e_mid','e_high'};

idxTrain = Tall.split == "TRAIN";
idxVal   = Tall.split == "VALIDATION";
idxTest  = Tall.split == "TEST";

XTrain = Tall{idxTrain,featureNames};
yTrain = categorical(Tall.label(idxTrain));
XVal   = Tall{idxVal,featureNames};
yVal   = categorical(Tall.label(idxVal));
XTest  = Tall{idxTest,featureNames};
yTest  = categorical(Tall.label(idxTest));
```

## 重新生成或续跑

在项目目录运行：

```matlab
Generate_SDOF_MC50
```

程序默认启用 `Resume=true`。已经完整写出的单条实现会被跳过，只生成缺失或无效的轨迹文件。

## 已完成的完整性检查

- 50个 `load_seed` 均唯一；
- 10,000个 `response_seed` 均唯一；
- 30,000行特征均唯一；
- 每个 `time_index` 恰好包含D1、D31、D33三行；
- 每个 `realization_id` 只属于一个TRAIN/VALIDATION/TEST分区；
- 特征中无NaN或Inf；
- 频率选择峰值相对解析频率的平均绝对误差约为0.0484 Hz。
