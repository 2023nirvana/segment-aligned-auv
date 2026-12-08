# Segment-Aligned AUV：论文配套精简代码

这是论文配套代码与实验记录，原始实验快照对应 2026-09-15。
英文首页见 [README.md](README.md)。

## ICASSP 2027 Rebuttal 与 Supplementary Materials

**更新：2026-12-08。**

> **[英文补充材料完整版PDF](rebuttal/supplementary.pdf)** · **[中文补充材料PDF](rebuttal/supplementary_CN.pdf)**
>
> **[英文回复在线阅读](rebuttal/RESPONSE.md)** · **[中文回复在线阅读](rebuttal/RESPONSE_CN.md)**

| 入口 | 文件 |
|---|---|
| 网站提交用英文回复 | [纯文本TXT](rebuttal/rebuttal_submission.txt)（含标题、链接共368空格词／395连字符拆分词） |
| 回复展示版 | [英文PDF](rebuttal/rebuttal.pdf) · [中文PDF](rebuttal/rebuttal_CN.pdf) |
| 审稿关切定位 | [Reviewer对应章节与页码](rebuttal/README.md#reviewer-guide) |
| 图表与原始记录 | [直接预览图表](rebuttal/README.md#figure-gallery) · [完整正式评估记录](rebuttal/raw_results.zip) |

正式评估共120项、2400回合，另有单独报告的CPU诊断。S6.3–S6.4保留续接结果并解释奖励与完成量的排序反转；该结果不作为竞争性SMDP基线优势证据，Lyapunov独立增益仍未确立。相对Entry-LAC和Entry-SAC的完成量及载荷收益在补充材料中给出配对区间。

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
