"""
NetKB 对外服务：FastAPI RESTful + SSE流式

- 限流：每IP固定窗口 QPM，超限返回 429
- 缓存：检索结果 TTL 缓存（高频重复问题直接命中缓存）
- 幂等：客户端携带 X-Request-Id，重复请求直接回放首次结果

运行：uvicorn api:app --host 0.0.0.0 --port 8001
"""
import hashlib
import json
import time
import uuid
from collections import OrderedDict
from threading import Lock

from fastapi import FastAPI, Request, HTTPException, Header
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import config
from retrieval import retrieve
from rag import answer, format_docs, format_history, _chain

app = FastAPI(title='NetKB 网络设备文档问答服务', version='1.0.0')

# ---------------- 限流：每IP固定窗口 ----------------
_rate_lock = Lock()
_windows: dict[str, list[float]] = {}


def check_rate_limit(ip: str):
    now = time.time()
    with _rate_lock:
        arr = [t for t in _windows.get(ip, []) if now - t < 60]
        if len(arr) >= config.RATE_LIMIT_PER_MIN:
            raise HTTPException(429, detail=f'请求超过每分钟{config.RATE_LIMIT_PER_MIN}次上限，请稍后再试')
        arr.append(now)
        _windows[ip] = arr


# ---------------- 缓存：TTL + LRU ----------------
_cache: OrderedDict[str, tuple[float, object]] = OrderedDict()
_cache_lock = Lock()


def cache_get(key: str):
    with _cache_lock:
        item = _cache.get(key)
        if not item:
            return None
        ts, val = item
        if time.time() - ts > config.CACHE_TTL_SECONDS:
            _cache.pop(key, None)
            return None
        _cache.move_to_end(key)
        return val


def cache_put(key: str, val):
    with _cache_lock:
        _cache[key] = (time.time(), val)
        _cache.move_to_end(key)
        while len(_cache) > config.CACHE_MAX_ITEMS:
            _cache.popitem(last=False)


# ---------------- 幂等：X-Request-Id 回放 ----------------
_idem: OrderedDict[str, tuple[float, object]] = OrderedDict()
_idem_lock = Lock()


def idem_get(rid: str):
    with _idem_lock:
        item = _idem.get(rid)
        if item and time.time() - item[0] < config.CACHE_TTL_SECONDS:
            return item[1]
        return None


def idem_put(rid: str, val):
    with _idem_lock:
        _idem[rid] = (time.time(), val)
        while len(_idem) > config.CACHE_MAX_ITEMS:
            _idem.popitem(last=False)


# ---------------- 请求模型：pydantic参数校验 ----------------
class AskReq(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    mode: str = Field(default='full', pattern='^(vector|hybrid|hybrid_rerank|full)$')
    history: list[list[str]] = Field(default_factory=list, max_length=10)


@app.exception_handler(Exception)
async def unhandled_500(request: Request, exc: Exception):
    """未捕获异常统一记日志并返回结构化500，避免裸错误页"""
    import traceback
    traceback.print_exc()
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=500, content={'error': str(exc)[:300]})


def _cache_key(req: AskReq):
    raw = req.mode + '||' + req.question
    return hashlib.md5(raw.encode('utf-8')).hexdigest()


@app.get('/health')
def health():
    return {'status': 'ok', 'service': 'netkb'}


@app.post('/search')
def search(req: AskReq, request: Request):
    """只检索不生成：供NetOps等其他服务的Agent当工具调用"""
    check_rate_limit(request.client.host)
    docs = retrieve(req.question, mode=req.mode)
    return {'question': req.question, 'mode': req.mode,
            'docs': [{'doc': d['doc'], 'title': d['title'], 'content': d['content']} for d in docs]}


@app.post('/ask')
def ask(req: AskReq, request: Request, x_request_id: str | None = Header(default=None)):
    check_rate_limit(request.client.host)
    rid = x_request_id or str(uuid.uuid4())
    hit = idem_get(rid)
    if hit is not None:
        return {'request_id': rid, 'idempotent_replay': True, **hit}

    ck = _cache_key(req)
    cached = cache_get(ck)
    if cached is not None:
        result = {'request_id': rid, 'cache': 'hit', 'answer': cached['answer'], 'sources': cached['sources']}
        idem_put(rid, result)
        return result

    ans, docs, cost = answer(req.question, mode=req.mode,
                             history=[(h[0], h[1]) for h in req.history if len(h) == 2])
    payload = {'answer': ans, 'sources': [f'{d["doc"]}::{d["title"]}' for d in docs], 'latency': round(cost, 3)}
    cache_put(ck, payload)
    result = {'request_id': rid, 'cache': 'miss', **payload}
    idem_put(rid, result)
    return result


@app.post('/ask/stream')
def ask_stream(req: AskReq, request: Request):
    """SSE流式输出，首token延迟显著低于整段返回"""
    check_rate_limit(request.client.host)

    def gen():
        docs = retrieve(req.question, mode=req.mode)
        prompt = format_docs(docs)
        yield f'event: sources\ndata: {json.dumps([d["doc"] for d in docs], ensure_ascii=False)}\n\n'
        chain = format_docs.__self__ if False else _chain  # noqa: 保持引用清晰
        input_dict = {'context': prompt,
                      'history': format_history([(h[0], h[1]) for h in req.history if len(h) == 2]),
                      'question': req.question}
        for chunk in chain.stream(input_dict):
            yield f'event: token\ndata: {json.dumps(chunk, ensure_ascii=False)}\n\n'
        yield 'event: done\ndata: [DONE]\n\n'

    return StreamingResponse(gen(), media_type='text/event-stream')
