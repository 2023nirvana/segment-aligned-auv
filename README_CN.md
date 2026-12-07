# Segment-Aligned AUV：论文配套精简代码

这是论文配套代码与实验记录，原始实验快照对应 2026-09-15。
英文首页见 [README.md](README.md)。

## 补充材料（2026-12-07）

**[英文补充材料](rebuttal/supplementary.pdf)** ·
**[完整中文译稿](rebuttal/supplementary_CN.pdf)** ·
[结果、图表、推导与复算方法](rebuttal/README.md)

正式新增评估已全部完成，共 120 项作业、2,400 个回合，包含完成服务与载荷、缓存核算、海流扰动和对齐消融。其中，新训练的分段/上传后续接比较已完成 10 次各 500 个 episode 的训练，以及 30 项作业、600 个回合的评估。S6.3保留名义环境20.46对0.12次完成服务的原始结果，将其解释为继承运动奖励下的诊断，不能据此证明分段方法优于有竞争力的任务级SMDP。S6.4的受控策略和实际学习策略检查均发现：延续奖励可以更高，完成采集却更少。归档SA-LAC的22.70次对Entry-LAC/Entry-SAC的19.31/18.44次完成收益继续保留。

证据见[奖励适配性审计](rebuttal/audit/FAIRNESS_OBJECTIVE_20261207.md)（[JSON](rebuttal/audit/objective_sanity_20261207.json)）及[学习状态审计](rebuttal/audit/FAIRNESS_LEARNING_20261207.md)（[JSON](rebuttal/audit/FAIRNESS_LEARNING_20261207.json)）。训练已经完成；单纯延长同一奖励下的训练不能解决奖励与完成指标不一致的问题。[补充材料说明](rebuttal/README.md)列明了已回答的审稿关切及仍未确立的结论。

## 最快的使用方式

```bash
# 不需要安装 PyTorch：从完整小型记录复算论文数字
python scripts/verify_artifact.py
python -m unittest discover -s tests -v

# 重新生成 Fig. 2、Fig. 3、Fig. 4，以及单独的配对增益/半径预览
python -m pip install -r requirements.txt
python scripts/reproduce_figures.py
```

原始数据在 `artifacts/`，新图和复核结果在 `outputs/`，重新训练结果在 `runs/`，三者分开。
包内保留两张结果表的完整五种子测试数据、全部学习曲线所需原始轮次、漂移/事件诊断记录及固定轨迹，不筛选有利结果。

## 从头训练

```bash
python -m pip install -r requirements-train.txt
python scripts/run.py train --method SA-LAC --seed 101
python scripts/run.py eval --method SA-LAC --seed 101
```

默认单任务 CPU；每次训练 500 轮，每轮 500 步。完整矩阵、消融和多艇运行方法见 [REPRODUCING.md](REPRODUCING.md)。
这份包的独立测试不会修改原工程或正在运行的实验。

## 特意没有放进去的东西

- 大体积模型权重、经验回放、优化器检查点、缓存及运行日志。
- 历史论文版本、会议/参考论文 PDF、内部审阅笔记与服务器重启脚本。
- 尚未完成的三艇/四艇结果。多艇代码保留，但不把未完成结果写成论文证据。
- 尚待作者重画的头图。

## 发布前需要作者确认

1. 继承代码和数据的发布权限，以及拟采用的许可证。本包没有擅自替作者添加 MIT 等授权。
2. 是公开具名仓库还是匿名审稿附件；当前采用论文作者署名，不能直接当作匿名包。
3. 多艇正式实验完成后，再加入完整结果并更新 `MANIFEST.json` 与论文映射。

论文证据与代码入口见 [EVIDENCE_MAP.md](EVIDENCE_MAP.md)，实际测试范围见 [VALIDATION.md](VALIDATION.md)。
