# 三状态SVM–VoI会议交接包

这个文件夹用于会议交流和代码交接。当前推荐主线是：将结构状态定义为瞬时刚度损失区间，用混淆矩阵构造离散观测似然，并用后验期望成本而不是分类准确率选择SVM。

## 建议阅读顺序

1. `01_当前情况说明.md`：研究问题、数据、决策模型、结果与解释。
2. `02_会议交流提纲.md`：5–8分钟口头说明顺序。
3. `VOI_results_SDOF_MC50_IMPROVED/method_level_summary.csv`：当前主要数值结果。
4. `CURRENT_RESULT_COMPARISON.png`：会议用核心对比图。
5. `Build_Improved_SDOF_Candidate_Bank.m`：当前核心计算程序。

## 当前推荐运行方式

数据已经包含在`SDOF_MC50/SDOF_MC50_features.csv`，通常不需要重新生成。

```matlab
RUN_CURRENT_PIPELINE
```

该脚本依次执行：

1. 特征与标签检查；
2. 48个候选SVM的训练、验证与VoI选择；
3. 当前结果图生成。

如果验证候选缓存已经存在，只需重新拟合入选模型并审计TEST，可运行：

```matlab
Finalize_Improved_SDOF_Candidate_Bank
Plot_Current_Results
```

## 文件夹边界

- 根目录：当前推荐的改进主线代码。
- `SDOF_MC50/`：30,000行完整特征数据和数据说明。
- `VOI_results_SDOF_MC50_IMPROVED/`：当前主结果、混淆矩阵和候选库。
- `reference_three_method/`：此前Baseline/Approach A/Approach B轨迹标签版本，只用于方法演进与成本敏感性参考，不与当前刚度损失标签结果混合比较。
- `supporting_report/`：已有英文完整案例报告（DOCX和PDF）。
- `source_reference/`与`input/`：原始SDOF物理模型和生成50组数据所需的源轨迹。

## 软件要求

- MATLAB；
- Statistics and Machine Learning Toolbox；
- Parallel Computing Toolbox可选，没有并行工具箱时程序仍可串行运行。

