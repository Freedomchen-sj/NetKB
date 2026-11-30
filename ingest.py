"""
知识库入库：父子分块（parent-child chunking）

分块策略（针对设备手册/故障案例文档的结构特点设计）：
- 父块 = 一个【章节】的完整内容（保证LLM拿到上下文完整、命令连续）
- 子块 = 章节内按空行/编号步骤切出的段落（用于向量与BM25检索，粒度小、命中准）
- 检索命中子块后，回填其父块进入prompt —— 即"父子分块"解决"小块检索准、大块生成好"的矛盾

运行：python ingest.py
"""
import json
import os
import re
import glob

import config
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings


SECTION_RE = re.compile(r'【(.+?)】')


def parse_sections(text: str):
    """把一篇文档解析成 [(章节标题, 章节正文)] 列表；开头来源行归入第一个章节"""
    parts = SECTION_RE.split(text)
    sections = []
    # parts[0] 是第一个【之前的内容（标题+来源），忽略空段
    idx = 1
    while idx < len(parts):
        title = parts[idx].strip()
        body = parts[idx + 1] if idx + 1 < len(parts) else ''
        sections.append((title, body.strip()))
        idx += 2
    return sections


def split_children(body: str):
    """章节正文 -> 子块列表。按空行分段，超长段再按行切到 CHILD_CHUNK_MAX 内"""
    paras = [p.strip() for p in re.split(r'\n\s*\n', body) if p.strip()]
    children = []
    for p in paras:
        if len(p) <= config.CHILD_CHUNK_MAX:
            children.append(p)
        else:
            buf = ''
            for line in p.split('\n'):
                if len(buf) + len(line) + 1 > config.CHILD_CHUNK_MAX and buf:
                    children.append(buf)
                    buf = line
                else:
                    buf = (buf + '\n' + line).strip()
            if buf:
                children.append(buf)
    return children


def build_documents():
    """遍历 data/kb 下所有txt，产出 (父块列表, 子块列表)"""
    parents, children = [], []
    for path in sorted(glob.glob(os.path.join(config.KB_DIR, '*.txt'))):
        doc_name = os.path.basename(path)
        with open(path, encoding='utf-8') as f:
            text = f.read()
        for sec_no, (title, body) in enumerate(parse_sections(text)):
            if not body:
                continue
            parent_id = f'{doc_name}#S{sec_no}'
            parents.append({
                'id': parent_id,
                'doc': doc_name,
                'title': title,
                'content': body,
            })
            for c_no, child in enumerate(split_children(body)):
                children.append({
                    'id': f'{parent_id}#C{c_no}',
                    'parent_id': parent_id,
                    'doc': doc_name,
                    'title': title,
                    'content': f'[{title}] {child}',
                })
    return parents, children


def main():
    parents, children = build_documents()
    print(f'父块 {len(parents)} 个，子块 {len(children)} 个')

    # 父块存JSON文件（检索命中子块后按parent_id回填）
    with open(config.PARENT_STORE, 'w', encoding='utf-8') as f:
        json.dump({p['id']: p for p in parents}, f, ensure_ascii=False, indent=1)

    # 重建向量库（入库前清掉旧collection，保证幂等）
    if os.path.exists(config.CHROMA_DIR):
        import shutil
        shutil.rmtree(config.CHROMA_DIR)
    store = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=DashScopeEmbeddings(model=config.EMBED_MODEL),
        persist_directory=config.CHROMA_DIR,
    )
    store.add_texts(
        texts=[c['content'] for c in children],
        ids=[c['id'] for c in children],
        metadatas=[{'id': c['id'], 'doc': c['doc'], 'parent_id': c['parent_id'], 'title': c['title']} for c in children],
    )
    print(f'向量库写入完成：{config.CHROMA_DIR}')


if __name__ == '__main__':
    main()
