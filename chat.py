"""
NetKB 命令行问答入口：python chat.py
- 直接输入问题回车即可提问
- /mode vector|hybrid|hybrid_rerank|full  切换检索策略（默认full）
- /clear 清空多轮历史   /quit 退出
"""
from rag import answer
from retrieval import rewrite_query

mode = 'full'
history: list[tuple[str, str]] = []

print('NetKB 网络设备文档问答（输入 /quit 退出，/mode 切换策略，/clear 清历史）')
while True:
    q = input('\n你问> ').strip()
    if not q:
        continue
    if q == '/quit':
        break
    if q.startswith('/mode '):
        mode = q.split(' ', 1)[1].strip()
        print(f'已切换检索模式: {mode}')
        continue
    if q == '/clear':
        history.clear()
        print('已清空对话历史')
        continue

    ans, docs, cost = answer(q, mode=mode, history=history or None)
    print(f'AI> {ans}')
    print(f'   [模式:{mode} | 命中{len(docs)}个章节 | 耗时{cost:.2f}s]')
    if mode == 'full' and history:
        print(f'   [本轮改写后检索query: {rewrite_query(q, history)}]')
    history.append((q, ans))
