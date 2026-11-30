"""
NetKB Streamlit 问答前端：streamlit run app.py
侧边栏可切换四种检索策略，直观对比同一问题在不同策略下的命中与答案差异
"""
import time

import streamlit as st

from rag import answer_stream
from retrieval import rewrite_query

st.set_page_config(page_title='知更鸟·网络设备知识引擎', layout='centered')
st.title('知更鸟 · NetKB 网络设备知识引擎')
st.caption('基于华为/H3C/TP-LINK/锐捷/思科公开文档的垂直领域 RAG 问答')

MODES = {
    'full': 'D 全量（混合+重排+query改写）',
    'hybrid_rerank': 'C 混合检索+重排序',
    'hybrid': 'B 向量+BM25混合(RRF)',
    'vector': 'A 纯向量检索',
}
mode = st.sidebar.selectbox('检索策略', list(MODES), format_func=lambda m: MODES[m])
st.sidebar.markdown('---')
st.sidebar.markdown(f'当前策略：**{MODES[mode]}**')
WELCOME = ('你好，我是知更鸟，专注网络设备文档的智能问答。回答仅依据华为、H3C、TP-LINK 等厂商的公开手册与官方案例，'
           '每条答案都标注来源，可溯源核对。遇到交换机、VLAN、DHCP 相关的问题，尽管问我。')
if st.sidebar.button('清空对话'):
    st.session_state['messages'] = [{'role': 'assistant', 'content': WELCOME}]

if 'messages' not in st.session_state:
    st.session_state['messages'] = [{'role': 'assistant', 'content': WELCOME}]

for m in st.session_state['messages']:
    with st.chat_message(m['role']):
        st.markdown(m['content'])
        if m.get('meta'):
            with st.expander('查看检索详情'):
                st.markdown(m['meta'])

prompt = st.chat_input('例如：VLAN 20访客终端获取不到IP，日志报DHCP relay failed')
if prompt:
    st.chat_message('user').write(prompt)
    st.session_state['messages'].append({'role': 'user', 'content': prompt})

    history = [(m['content'], '') for m in st.session_state['messages'] if m['role'] == 'user'][:-1]
    t0 = time.perf_counter()
    with st.spinner('检索并生成中...'):
        docs, stream = answer_stream(prompt, mode=mode, history=history or None)
        cost_retrieve = time.perf_counter() - t0
        # 把首 token 也等进转圈里，避免检索完到模型吐字之间出现"思考空窗"
        it = iter(stream)
        try:
            first = next(it)
        except StopIteration:
            first = ''

    def rest():
        if first:
            yield first
        yield from it

    msg = st.chat_message('assistant')
    ans = msg.write_stream(rest())
    cost_total = time.perf_counter() - t0

    src = '、'.join(d['doc'].split('_', 1)[-1].replace('.txt', '') for d in docs[:3])
    msg.markdown(f'> 依据来源：{src}')

    meta_lines = [f'- 模式：{MODES[mode]}　检索：{cost_retrieve:.2f}s　生成：{cost_total - cost_retrieve:.2f}s']
    if mode == 'full' and history:
        meta_lines.append(f'- 本轮改写后检索query：`{rewrite_query(prompt, history)}`')
    for i, d in enumerate(docs, 1):
        meta_lines.append(f'- 资料{i}：**{d["doc"]}** :: {d["title"]}（score {d["score"]:.3f}）')
    meta = '\n'.join(meta_lines)

    show = ans + f'\n\n> 依据来源：{src}'
    with st.expander('查看检索详情'):
        st.markdown(meta)
    st.session_state['messages'].append({'role': 'assistant', 'content': show, 'meta': meta})
