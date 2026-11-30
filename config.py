import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------- 模型（沿用DashScope，与已有API Key体系一致；Key只走环境变量） ----------
EMBED_MODEL = 'text-embedding-v4'
CHAT_MODEL = 'qwen-plus'
RERANK_MODEL = 'gte-rerank-v2'
BASE_URL = 'https://dashscope.aliyuncs.com/compatible-mode/v1'

# ---------- 向量库 ----------
CHROMA_DIR = os.path.join(BASE_DIR, 'chroma_db')
COLLECTION_NAME = 'netkb'

# ---------- 数据 ----------
KB_DIR = os.path.join(BASE_DIR, 'data', 'kb')
TESTSET_PATH = os.path.join(BASE_DIR, 'data', 'testset', 'real_questions.tsv')
PARENT_STORE = os.path.join(BASE_DIR, 'data', 'parents.json')

# ---------- 检索参数 ----------
VECTOR_TOP_K = 5
BM25_TOP_K = 5
RRF_K = 60
RERANK_TOP_N = 5   # 精排保留数：3对短模糊问题截断太狠，会丢掉部分相关资料（实测"vlan20找不到端口"案例）
CHILD_CHUNK_MAX = 400

# ---------- API服务 ----------
RATE_LIMIT_PER_MIN = 30
CACHE_TTL_SECONDS = 600
CACHE_MAX_ITEMS = 256
