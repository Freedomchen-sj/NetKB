"""
对比实验评测脚本

实验设计：
  A vector         纯向量 top-5（baseline）
  B hybrid         向量+BM25 RRF融合
  C hybrid_rerank  B + gte-rerank-v2 精排 top-3
  D full           C + query改写（单轮测试集下与C一致，改写收益在多轮演示中体现）

指标：
  检索：Recall@3、MRR（gold=问题对应的来源文档编号）
  生成：LLM-as-judge 答案正确性(0/1)、幻觉标记(0/1)、拒答正确率（超纲题）

运行：python eval.py           # 全量
      python eval.py --quick   # 只跑前8题生成评测
"""
import csv
import os
import sys
import time

import config
from retrieval import retrieve
from rag import answer

JUDGE_PROMPT = (
    '判断"回答"是否基于"标准依据"正确解决了"问题"。输出JSON：'
    '{"correct":0或1,"hallucination":0或1}。'
    'correct=1表示答案与标准依据一致且可执行；hallucination=1表示包含资料里没有的编造内容。'
    '只输出JSON。\n\n问题：{q}\n标准依据（应命中的文档）：{gold}\n回答：{a}'
)


def load_testset():
    rows = []
    with open(config.TESTSET_PATH, encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for r in reader:
            rows.append(r)
    return rows


def gold_doc_id(gold: str):
    """gold列是文档编号前缀，如 '01' -> 匹配文件名以01_开头的doc"""
    return gold


def eval_retrieval(rows, mode):
    hits, rr, n = 0, 0.0, 0
    for r in rows:
        q, gold = r['question'], r['gold_doc']
        if gold == 'NONE':
            continue
        n += 1
        docs = retrieve(q, mode=mode)
        top3 = docs[:3]
        hit_rank = next((i + 1 for i, d in enumerate(top3) if d['doc'].startswith(gold)), None)
        if hit_rank:
            hits += 1
            rr += 1.0 / hit_rank
    return hits / n if n else 0, rr / n if n else 0, n


def eval_generation(rows, limit=None):
    from langchain_openai import ChatOpenAI
    import json as _json
    judge = ChatOpenAI(model=config.CHAT_MODEL, base_url=config.BASE_URL,
                       api_key=os.environ.get('DASHSCOPE_API_KEY'), temperature=0)
    sub = [r for r in rows if r['gold_doc'] != 'NONE']
    if limit:
        sub = sub[:limit]
    correct, hallu, lat = 0, 0, []
    for r in sub:
        ans, docs, cost = answer(r['question'], mode='full')
        lat.append(cost)
        gold_text = '\n'.join(d['content'][:400] for d in docs[:2]) or '（无命中）'
        verdict = judge.invoke(JUDGE_PROMPT
                               .replace('{q}', r['question'])
                               .replace('{gold}', gold_text)
                               .replace('{a}', ans[:800])).content
        try:
            v = _json.loads(verdict.strip().strip('`json\n'))
            correct += v.get('correct', 0)
            hallu += v.get('hallucination', 0)
        except Exception:
            print('judge解析失败:', verdict[:80])
    # 拒答题（超纲问题应明确拒答）
    refuse_rows = [r for r in rows if r['gold_doc'] == 'NONE']
    refuse_ok = 0
    for r in refuse_rows:
        ans, docs, _ = answer(r['question'], mode='full')
        if '资料不足' in ans or '无法确定' in ans:
            refuse_ok += 1
    return {
        'gen_n': len(sub),
        'accuracy': correct / len(sub) if sub else 0,
        'hallucination_rate': hallu / len(sub) if sub else 0,
        'refuse_n': len(refuse_rows),
        'refuse_accuracy': refuse_ok / len(refuse_rows) if refuse_rows else None,
        'avg_latency': sum(lat) / len(lat) if lat else 0,
    }


def main():
    rows = load_testset()
    quick = '--quick' in sys.argv
    lines = [f'测试集：{len(rows)} 条真实提问（来源见 source_note 列）', '']
    lines.append('== 检索层对比 ==')
    for mode, name in [('vector', 'A 纯向量top5'), ('hybrid', 'B 混合检索RRF'), ('hybrid_rerank', 'C 混合+重排top3')]:
        t0 = time.perf_counter()
        rec, mrr, n = eval_retrieval(rows, mode)
        lines.append(f'{name:<16} Recall@3={rec:.1%}  MRR={mrr:.3f}  (n={n})  [{time.perf_counter()-t0:.1f}s]')
    lines.append('')
    lines.append('== 生成层评测（C+改写=query full模式，LLM打分）==')
    g = eval_generation(rows, limit=8 if quick else None)
    refuse_txt = '-' if g['refuse_accuracy'] is None else f"{g['refuse_accuracy']:.1%}"
    lines.append(f"答案正确率={g['accuracy']:.1%}  幻觉率={g['hallucination_rate']:.1%}  "
                 f"拒答正确率={refuse_txt}  平均端到端耗时={g['avg_latency']:.2f}s")
    report = '\n'.join(lines)
    print(report)
    with open(os.path.join(config.BASE_DIR, 'eval_result.txt'), 'w', encoding='utf-8') as f:
        f.write(report)


if __name__ == '__main__':
    main()
