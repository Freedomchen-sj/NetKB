# -*- coding: utf-8 -*-
"""NetKB 冒烟测试：python test_smoke.py
覆盖：入库完整性 / 三种检索 / 拒答 / 溯源 / (可选)API限流缓存幂等
API 部分需要先在另一个窗口运行: python -m uvicorn api:app --port 8001
"""
import uuid

import requests

results = []

def check(name, ok, detail=''):
    results.append(ok)
    print(('✅ PASS' if ok else '❌ FAIL'), '|', name, ('| ' + detail if detail else ''))

# ---------- 1. 入库完整性 ----------
from retrieval import retrieve, load_parents
parents = load_parents()
check('父块存储存在', len(parents) > 0, f'{len(parents)} 个父块')

# ---------- 2. 三种检索模式 ----------
q = 'DHCP中继没配server-ip导致获取不到IP怎么排查'
d1 = retrieve(q, mode='vector')
check('纯向量检索有结果', len(d1) > 0, f'命中{len(d1)}块')
d2 = retrieve(q, mode='hybrid')
check('混合检索有结果', len(d2) > 0, f'命中{len(d2)}块')
d3 = retrieve(q, mode='hybrid_rerank')
top1 = d3[0]['doc'] if d3 else ''
check('精排top1命中DHCP获取IP类案例', top1[:2] in ('01', '02'), top1[:30])

# 关键词精确检索（BM25 强项）
d4 = retrieve('dhcp snooping trusted 怎么配', mode='hybrid')
hit_snoop = any(x['doc'].startswith('02') for x in d4[:2])
check('命令词检索命中Snooping案例', hit_snoop, d4[0]['doc'][:30] if d4 else '空')

# ---------- 3. 生成：溯源 + 拒答（调用LLM） ----------
from rag import answer
ans1, docs1, t1 = answer('开了DHCP Snooping后终端拿到169.254开头的地址怎么办', mode='full')
check('答案非空且带来源', len(ans1) > 30 and ('02_' in ans1 or 'Snooping' in ans1), f'{t1:.1f}s')
ans2, docs2, t2 = answer('BGP邻居卡在Active状态起不来怎么排查', mode='full')
check('超纲题正确拒答', ('资料不足' in ans2) or ('无法确定' in ans2), ans2[:36].replace('\n', ' '))

# ---------- 4. API（可选，服务没开则跳过） ----------
BASE = 'http://127.0.0.1:8001'
try:
    h = requests.get(f'{BASE}/health', timeout=3)
    check('API健康检查', h.status_code == 200)

    # 缓存：同问题两次，第二次应命中
    body = {'question': 'VLANIF接口是干什么的', 'mode': 'vector'}
    r1 = requests.post(f'{BASE}/ask', json=body, timeout=90)
    r2 = requests.post(f'{BASE}/ask', json=body, timeout=90)
    check('TTL缓存命中', r2.json().get('cache') == 'hit')

    # 幂等：同 X-Request-Id 两次，第二次回放
    rid = str(uuid.uuid4())
    hd = {'X-Request-Id': rid}
    b2 = {'question': '堆叠VLAN不转发怎么办', 'mode': 'vector'}
    requests.post(f'{BASE}/ask', json=b2, headers=hd, timeout=90)
    r3 = requests.post(f'{BASE}/ask', json=b2, headers=hd, timeout=90)
    check('幂等回放', r3.json().get('idempotent_replay') is True)

    # 参数校验：mode 非法应被 Pydantic 拒绝(422)
    r4 = requests.post(f'{BASE}/ask', json={'question': '测试问题长度够', 'mode': 'bad_mode'}, timeout=10)
    check('非法参数被拒(422)', r4.status_code == 422)

    # 限流：连打35次 /search，窗口内应出现429
    codes = []
    for i in range(35):
        rr = requests.post(f'{BASE}/search', json={'question': f'冒烟限流探测{i}', 'mode': 'vector'}, timeout=30)
        codes.append(rr.status_code)
    check('限流触发429', (429 in codes) and (200 in codes), f'200×{codes.count(200)} 429×{codes.count(429)}')
except requests.ConnectionError:
    print('⏭️ SKIP | API 组测试跳过（8001 服务未启动：python -m uvicorn api:app --port 8001）')

print(f'\n===== NetKB 冒烟结果：{sum(results)}/{len(results)} 通过 =====')
