# CS224W Final Project 交付包

本目录是 Final Project 的独立工作副本。内容只覆盖仓库首页第 1–3 节已经完成并核验的实验：动作条件状态预测、四种行为克隆策略，以及基于监督预测器的候选动作重排。

## 官方提交要求（Fall 2026, Project 1）

截止时间为 **2026-12-10 11:59 PM PT**。Gradescope 需要提交：

1. Medium Blog 的 **private draft link**；
2. Medium account name；
3. Google Colab 链接。

不要在课程方 review 前发布 Medium 文章。Blog 计 50 分（动机与任务、模型、分析结果、图、代码片段各 10 分），Colab 计 25 分（代码 15 分、文档 10 分），Medium account name 计 5 分。

官方资料：

- [Fall 2026 Project 页面](https://web.stanford.edu/class/cs224w/projects.html)
- [Project Instructions](https://docs.google.com/document/d/1DTp6Zek4YX3sIp-Sn6Xnoiexp0fNFYXZ/edit?usp=sharing)
- [Project Rubric](https://docs.google.com/document/d/1ge_KFb3BxPFRYFKUy5WrUjRLrgOHEGQxzMYxts_mpS0/edit?usp=sharing)

## Rubric 对照

| 评分项 | 本交付包中的对应内容 |
| --- | --- |
| Motivation, data, and task | Blog 的 “Square assembly as graph learning” 介绍公开 MimicGen Square 数据、任务和三个研究问题。 |
| Model suitability and explanation | Blog 的 “Spatial messages first, temporal memory second” 分别解释 4-node forecast graph、16-node BC graph、消息传递、GRU 和 GMM action head。 |
| Insights and results | Blog 的三个结果小节报告五个 seed 的均值/标准差、paired interval、rescue/regression，并单列限制与可得结论。 |
| Figures | Blog 使用 Notebook 在 Colab 中生成的 4 张图；没有引用服务器上预先保存的旧图。 |
| PyG code snippets | Blog 含 PyG graph batching 与消息聚合代码，并用另外 2 个精简片段展示空间-时间编码和候选动作重排。 |
| Colab code and design | Notebook 含数据打包、两种图、基线与 GNN、loss、训练检查、评估、绘图和 artifact 导出。 |
| Colab documentation | Notebook 以 0–11 节组织，说明输入/输出、模型结构、协议、限制和完整实验入口。 |

Blog 已使用课程要求的完整 byline，正文约为 10 分钟阅读量，并提供编号参考文献。内容严格限定为仓库首页第 1–3 节。

## 文件

- `blog/index.html`：面向 Medium 的英文 Blog 草稿。
- `blog/square.css`：本地预览样式；复制到 Medium 时以正文和图片为准。
- `colab/Robot_Scene_Graphs_for_Assembly.ipynb`：可上传到 Google Colab 的 Notebook。
- `artifacts/`：由 Notebook 在 Colab 中实际运行后导出的 CSV、PNG 和 manifest。Blog 直接引用这里的 PNG。
- `build_notebook.py`：根据当前正式结果文件重建 Notebook；仅用于维护，不是提交物。

## 本地重建和验证

在仓库根目录运行：

```powershell
python publication\final_project\build_notebook.py
```

该命令只重建 Notebook 源文件，不执行单元格。当前仓库中的 `.ipynb` 是从已执行的云端版本下载的；如再次运行构建器，必须随后在 Colab 中 **Run all**，并重新同步 Notebook 与 artifacts，避免混用不同运行轮次。

Notebook 的快速模式会运行模型前向、一次小型训练流程、统计汇总和全部绘图。正式的 60 个预测模型、20 个策略模型及 3,500 次仿真 rollout 不会在打开 Notebook 时自动重跑；Notebook 保留了模型、训练、评估和完整实验入口，并从已完成正式运行的逐 seed 记录重新计算文章表格和图。

已于 2026-12-09 使用 `wujinxuan504@gmail.com` 在 Google Colab 中完成一次 **Run all**：15/15 个代码单元成功且无错误。仓库中的 Notebook、CSV、PNG、manifest 和 zip 均已从这次云端运行下载并同步。首次验证时 Colab 按上传元数据分配了 T4；验证后已将同一云端 Notebook 的默认硬件改回 CPU，并删除临时运行时。云端 Notebook 为：

2026-12-10 的文档同步仅更新 Markdown 说明、模型公式和红色待修标记；代码单元、执行计数与上述 Run all 的输出均保持不变。

- [Robot Scene Graphs for Assembly — Colab](https://colab.research.google.com/drive/1L3rfiooZS2T7ME0MJKFtKCsKrN9vlzhd)

运行结束后应生成：

- `forecast_by_seed.csv`
- `forecast_results.csv`
- `bc_success_by_seed.csv`
- `reranking_by_seed.csv`
- `reranking_summary.csv`
- `scene_graphs.png`
- `forecast_data_efficiency.png`
- `bc_policy_success.png`
- `reranking_effect.png`
- `artifact_manifest.json`
- `cs224w_final_artifacts.zip`

## 提交前仍需人工填写

- [ ] Medium account name：`TODO`
- [x] Google Colab link：`https://colab.research.google.com/drive/1L3rfiooZS2T7ME0MJKFtKCsKrN9vlzhd`
- [ ] Medium private draft link：`TODO`
- [ ] 确认 Colab sharing 为课程方可访问
- [ ] 确认 Medium 仍为 draft，未提前 publish
- [ ] 在 Gradescope 中同时提交上述三项
