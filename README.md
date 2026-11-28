# NetKB（知更鸟）— 网络设备文档知识引擎

面向网络工程师的垂直领域 RAG 问答：知识库全部来自**真实公开文档**（华为官方 EKB/配置指南、TP-LINK Omada 官方排障指南、CSDN 网工案例、锐捷/思科官方文档），测试集为真实社区提问。

## 技术架构

```
提问 → [query改写(多轮)] → 向量检索(text-embedding-v4/Chroma) ┐
                → BM25关键词检索(rank_bm25/jieba)            ┘→ RRF融合 → gte-rerank-v2精排top3
→ 父子分块回填(子块命中→父块入prompt) → qwen-plus生成(仅依据资料+可拒答) → 答案+来源
```

- **父子分块**：章节为父块（保上下文完整），段落为子块（保检索精度）
- **混合检索**：向量+BM25 用 RRF 融合，解决专有名词（如 `dhcp snooping trusted`）向量召回弱的问题
- **重排序**：DashScope gte-rerank-v2 对融合候选精排
- **评测**：28 条真实社区提问（含 2 条超纲题），指标 Recall@3 / MRR / 答案正确率 / 幻觉率 / 拒答正确率，四组对比实验（A纯向量 / B混合 / C混合+重排 / D全量+改写）
- **服务化**：FastAPI + 每IP限流 + TTL缓存 + X-Request-Id幂等 + SSE流式

## 运行

```bash
# 环境：conda env langgraph（D:\minicanda\envs\langgraph）
# 依赖：langchain-chroma rank_bm25 jieba dashscope fastapi uvicorn
set DASHSCOPE_API_KEY=sk-xxx
python ingest.py        # 重建向量库
python eval.py          # 对比实验，结果写入 eval_result.txt
uvicorn api:app --port 8001   # 对外服务（供NetOps项目调用）
```

## 实测对比实验结果（2026-11-28，qwen-plus + text-embedding-v4 + gte-rerank-v2）

检索层（26条真实提问）：

| 方案 | Recall@3 | MRR |
|---|---|---|
| A 纯向量 top5 | 84.6% | 0.846 |
| B 混合检索 RRF | 88.5% | 0.596 |
| C 混合+重排 top3 | **88.5%** | **0.859** |

> 真实结论：混合检索提升召回但打乱头部排序（MRR 反降），重排序同时修复排序并保住召回——这就是"为什么三个优化要组合使用"的实验证据。

生成层（full 模式，LLM-as-judge）：答案正确率 100%、幻觉率 3.8%、超纲题拒答正确率 100%、平均端到端 6.21s。

## 知识库与测试集来源（全部真实）

| 文件 | 来源 |
|---|---|
| 01 华为DHCP中继EKB | info.support.huawei.com EKB1100152701 |
| 02 DHCP Snooping案例 | CSDN blog.csdn.net/qq_58755304/article/details/168521965 |
| 03 同VLAN跨交换机排障 | TP-LINK Omada support.omadanetworks.com/ca/document/13174 |
| 04 VLAN配置命令 | 华为EDOC1100410518/EDOC1100411515 |
| 05 获取不到IP原因 | 锐捷RAL-0040 + Cisco 3750排错文档77805 |
| 07 堆叠VLAN僵尸故障 | HPE Aruba社区论坛案例 |
| 08 STP延迟吞DHCP | atlascommtech.com/notes/dhcp-address-assignment-failure |

测试集：data/testset/real_questions.tsv（28条，source_note列标注每题真实出处）

## 选型说明（Chroma vs Milvus）

单机全量语料 <1万块，Chroma 零运维、本地持久化即可满足；当语料上千万级或需多副本高可用时，retrieval.py 的 `get_store()` 是唯一需要替换的接缝，可平滑迁移 Milvus/PGVector（接口已按此假设隔离）。
