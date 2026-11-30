"""
检索层：向量检索 / BM25关键词检索 / RRF混合检索 / gte-rerank重排序 / 多轮query改写

四种可组合策略，供 eval.py 做对比实验：
  A baseline : 纯向量 top-k
  B hybrid   : 向量+BM25 RRF融合
  C hybrid+rerank : B 再过 gte-rerank-v2 精排取 top-N
  D full     : C + 多轮query改写（把上下文补全成独立问题再检索）
"""
import json
import os
import re
from collections import defaultdict

# API Key 仅从环境变量读取，不落盘、不打日志
_API_KEY = os.environ.get('DASHSCOPE_API_KEY')

import dashscope
import jieba
import numpy as np
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_openai import ChatOpenAI
from rank_bm25 import BM25Okapi

import config

_store = None
_bm25_cache = None
_parents_cache = None


def get_store():
    global _store
    if _store is None:
        _store = Chroma(
            collection_name=config.COLLECTION_NAME,
            embedding_function=DashScopeEmbeddings(model=config.EMBED_MODEL),
            persist_directory=config.CHROMA_DIR,
        )
    return _store


def load_parents():
    global _parents_cache
    if _parents_cache is None:
        with open(config.PARENT_STORE, encoding='utf-8') as f:
            _parents_cache = json.load(f)
    return _parents_cache


def _bm25():
    """惰性构建BM25索引（语料=全部子块，jieba分词）"""
    global _bm25_cache
    if _bm25_cache is None:
        docs = get_store()._collection.get(include=['documents', 'metadatas'])
        corpus = [d for d in docs['documents']]
        tokenized = [list(jieba.cut(d)) for d in corpus]
        _bm25_cache = {
            'bm25': BM25Okapi(tokenized),
            'ids': docs['ids'],
            'metadatas': docs['metadatas'],
            'docs': corpus,
        }
    return _bm25_cache


def vector_search(query: str, k: int):
    """返回 [(child_id, score, metadata)]，score越大越相关"""
    res = get_store().similarity_search_with_relevance_scores(query, k=k)
    return [(doc.metadata.get('id') or doc.metadata.get('_id', ''), score, doc.metadata)
            for doc, score in res]


def bm25_search(query: str, k: int):
    idx = _bm25()
    scores = idx['bm25'].get_scores(list(jieba.cut(query)))
    top_no = np.argsort(scores)[::-1][:k]
    out = []
    for i in top_no:
        if scores[i] <= 0:
            continue
        out.append((idx['ids'][i], float(scores[i]), idx['metadatas'][i]))
    return out


def rrf_fusion(lists, k=60, top_n=8):
    """Reciprocal Rank Fusion：只依赖名次不依赖分数，天然适配异构打分"""
    agg = defaultdict(float)
    meta = {}
    for one_list in lists:
        for rank, (cid, _score, m) in enumerate(one_list):
            agg[cid] += 1.0 / (k + rank + 1)
            meta[cid] = m
    ranked = sorted(agg.items(), key=lambda x: -x[1])[:top_n]
    return [(cid, score, meta[cid]) for cid, score in ranked]


def rerank(query: str, candidates):
    """DashScope gte-rerank-v2 精排。candidates=[(child_id,score,metadata)]"""
    if not candidates:
        return []
    idx = _bm25()
    doc_map = dict(zip(idx['ids'], idx['docs']))
    documents = [doc_map.get(cid, m.get('title', '')) for cid, _s, m in candidates]
    resp = dashscope.TextReRank.call(
        api_key=_API_KEY,
        model=config.RERANK_MODEL,
        query=query,
        documents=documents,
        top_n=min(config.RERANK_TOP_N, len(candidates)),
    )
    if resp.status_code != 200:
        raise RuntimeError(f'rererank调用失败: {resp.code} {resp.message}')
    out = []
    for r in resp.output.results:
        cid = candidates[r.index][0]
        out.append((cid, r.relevance_score, candidates[r.index][2]))
    return out


_REWRITE_PROMPT = ChatOpenAI(
    model=config.CHAT_MODEL, base_url=config.BASE_URL,
    api_key=_API_KEY, temperature=0,
)


def rewrite_query(question: str, history: list[tuple[str, str]] | None = None) -> str:
    """多轮场景：把带指代的追问改写成独立检索query；单轮直接返回原query"""
    if not history:
        return question
    hist_txt = '\n'.join([f'用户：{q}\n助手：{a[:120]}' for q, a in history[-3:]])
    msg = (f'根据对话历史，把用户最新问题改写成一个不依赖上下文、可独立检索的问题。只输出改写结果。\n'
           f'对话历史：\n{hist_txt}\n最新问题：{question}')
    out = _REWRITE_PROMPT.invoke(msg).content.strip()
    return out or question


def retrieve(query: str, mode: str = 'full', history=None):
    """统一入口。mode: vector | hybrid | hybrid_rerank | full(=hybrid_rerank+改写)
    返回父块列表 [{doc,title,content}]（按父块去重，保持排序）"""
    rewrite = query
    if mode == 'full':
        rewrite = rewrite_query(query, history)

    if mode == 'vector':
        cands = vector_search(rewrite, config.VECTOR_TOP_K)
    else:
        v = vector_search(rewrite, config.VECTOR_TOP_K)
        b = bm25_search(rewrite, config.BM25_TOP_K)
        cands = rrf_fusion([v, b], k=config.RRF_K, top_n=8)
        if mode in ('hybrid_rerank', 'full'):
            cands = rerank(rewrite, cands)

    parents = load_parents()
    seen, out = set(), []
    for cid, score, m in cands:
        pid = m.get('parent_id')
        if pid in seen or pid not in parents:
            continue
        seen.add(pid)
        p = dict(parents[pid])
        p['score'] = score
        out.append(p)
    return out


if __name__ == '__main__':
    q = 'VLAN 20的终端获取不到IP地址，日志显示DHCP relay failed，怎么排查'
    for mode in ['vector', 'hybrid', 'hybrid_rerank']:
        docs = retrieve(q, mode=mode)
        print(f'--- {mode} ---')
        for d in docs:
            print(f'  [{d["score"]:.3f}] {d["doc"]} :: {d["title"]}')
