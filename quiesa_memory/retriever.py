"""记忆检索：语义向量优先，自动降级到字符 n-gram TF-IDF。

两种模式：
1. 语义模式：若安装了 sentence-transformers，则用本地小模型编码，
   按余弦相似度召回。模型可配置（默认 paraphrase-multilingual-MiniLM-L12-v2，
   对中文友好，约 470MB；也可换成更小的）。
2. 降级模式：纯标准库，字符 2-3 gram 组成稀疏向量，TF-IDF 加权后算余弦。
   中文没有空格分词，字符 n-gram 反而比词切分更稳。
"""
import math
import re
from collections import Counter

_CJK = re.compile(r"[\u4e00-\u9fff]")
_TOKEN = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text):
    """中英混合切分：中文按字符 bigram，英文/数字按词。"""
    text = (text or "").lower()
    tokens = []
    # 英文/数字词
    tokens.extend(_TOKEN.findall(text))
    # 中文连续段做 2-gram
    cjk_chars = _CJK.findall(text)
    for i in range(len(cjk_chars) - 1):
        tokens.append(cjk_chars[i] + cjk_chars[i + 1])
    if len(cjk_chars) == 1:
        tokens.append(cjk_chars[0])
    return tokens


class _TfidfIndex:
    """轻量内存 TF-IDF，用于降级检索。"""

    def __init__(self, docs):
        # docs: list[dict] 每项需有 text 字段
        self.docs = docs
        self.doc_tokens = [Counter(tokenize(d["text"])) for d in docs]
        self.n = len(docs)
        df = Counter()
        for tc in self.doc_tokens:
            for t in tc:
                df[t] += 1
        # idf：加平滑，避免除零
        self.idf = {t: math.log((1 + self.n) / (1 + c)) + 1.0 for t, c in df.items()}

    def _vec(self, token_counter):
        vec = {}
        for t, c in token_counter.items():
            idf = self.idf.get(t, 0.0)
            if idf <= 0:
                continue
            vec[t] = (1 + math.log(c)) * idf
        return vec

    @staticmethod
    def _cos(a, b):
        if not a or not b:
            return 0.0
        common = set(a) & set(b)
        if not common:
            return 0.0
        num = sum(a[t] * b[t] for t in common)
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        if na == 0 or nb == 0:
            return 0.0
        return num / (na * nb)

    def search(self, query, top_k=5, min_score=0.05):
        qv = self._vec(Counter(tokenize(query)))
        scored = []
        for i, tc in enumerate(self.doc_tokens):
            s = self._cos(qv, self._vec(tc))
            if s >= min_score:
                scored.append((s, i))
        scored.sort(key=lambda x: -x[0])
        return [(s, self.docs[i]) for s, i in scored[:top_k]]


class _SemanticIndex:
    """sentence-transformers 语义检索。"""

    def __init__(self, docs, model_name):
        from sentence_transformers import SentenceTransformer  # 延迟导入
        self.docs = docs
        self.model = SentenceTransformer(model_name)
        texts = [d["text"] for d in docs] or [""]
        self.emb = self.model.encode(texts, normalize_embeddings=True)

    def search(self, query, top_k=5, min_score=0.1):
        if not self.docs:
            return []
        q = self.model.encode([query], normalize_embeddings=True)[0]
        scored = []
        for i, vec in enumerate(self.emb):
            s = float((q * vec).sum())
            if s >= min_score:
                scored.append((s, i))
        scored.sort(key=lambda x: -x[0])
        return [(s, self.docs[i]) for s, i in scored[:top_k]]


class Retriever:
    def __init__(self, embedding_model=None, prefer_semantic=True, verbose=False):
        self.embedding_model = embedding_model or "paraphrase-multilingual-MiniLM-L12-v2"
        self.prefer_semantic = prefer_semantic
        self.verbose = verbose
        self._semantic_ok = None  # 懒探测

    def _has_semantic(self):
        if not self.prefer_semantic:
            return False
        if self._semantic_ok is None:
            try:
                import sentence_transformers  # noqa: F401
                self._semantic_ok = True
            except Exception:
                self._semantic_ok = False
                if self.verbose:
                    print("[retriever] 未安装 sentence-transformers，降级为 TF-IDF 检索")
        return self._semantic_ok

    def build(self, items):
        """items: list[dict]，每个含 text 及任意附加字段。返回可搜索索引。"""
        docs = [dict(x) for x in items]
        if not docs:
            return None
        if self._has_semantic():
            try:
                return _SemanticIndex(docs, self.embedding_model)
            except Exception as e:
                if self.verbose:
                    print("[retriever] 语义索引失败，降级 TF-IDF:", e)
        return _TfidfIndex(docs)

    def search(self, items, query, top_k=5, min_score=None):
        """一次性构建 + 检索（数据量小，简单直接）。"""
        index = self.build(items)
        if index is None:
            return []
        if min_score is None:
            return index.search(query, top_k=top_k)
        return index.search(query, top_k=top_k, min_score=min_score)
