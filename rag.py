"""
生成层：RAG问答链（含幻觉控制与拒答机制）
API Key 仅从环境变量 DASHSCOPE_API_KEY 读取，不落盘、不打日志。
"""
import os
import time

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

import config
from retrieval import retrieve

_llm = ChatOpenAI(
    model=config.CHAT_MODEL,
    base_url=config.BASE_URL,
    api_key=os.environ.get('DASHSCOPE_API_KEY'),
    temperature=0.2,
)

PROMPT = ChatPromptTemplate.from_messages([
    ('system',
     '你是网络工程知识助手。规则：\n'
     '1) 只依据【参考资料】回答；资料不足时明确回答"资料不足，无法确定"，禁止编造命令或参数。\n'
     '2) 给出可执行的配置命令时，保留资料中的原始命令原文。\n'
     '3) 回答末尾用一行标注依据来源（文档名）。\n\n'
     '{context}'),
    ('system', '{history}'),
    ('human', '{question}'),
])

_chain = PROMPT | _llm | StrOutputParser()


def format_docs(docs):
    if not docs:
        return '【参考资料】\n（无）'
    parts = ['【参考资料】']
    for i, d in enumerate(docs, 1):
        parts.append(f'资料{i}｜文档：{d["doc"]}｜章节：{d["title"]}\n{d["content"]}')
    return '\n\n'.join(parts)


def format_history(history):
    if not history:
        return '（无对话历史）'
    return '【对话历史】\n' + '\n'.join([f'用户：{q}\n助手：{a}' for q, a in history[-3:]])


def answer(question: str, mode: str = 'full', history=None):
    """返回 (答案, 检索到的父块, 耗时)"""
    t0 = time.perf_counter()
    docs = retrieve(question, mode=mode, history=history)
    ans = _chain.invoke({
        'context': format_docs(docs),
        'history': format_history(history),
        'question': question,
    })
    return ans, docs, time.perf_counter() - t0


if __name__ == '__main__':
    q = '接入交换机开了DHCP Snooping之后终端全部获取不到IP，拿到169.254开头的地址，怎么办'
    ans, docs, cost = answer(q)
    print(f'耗时 {cost:.2f}s，命中 {len(docs)} 个父块')
    print(ans)
