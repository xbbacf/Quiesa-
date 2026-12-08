"""Quiesa Memory —— 让任何 OpenAI 兼容模型具备跨会话长期记忆。

设计原则：
- 零外部依赖核心：仅用 Python 标准库 + SQLite，开箱即用。
- 向量化可选降级：装了 sentence-transformers 就走语义检索；
  没装就降级为「字符 n-gram TF-IDF + 关键词」，保证任何环境都能跑。
- 插件式：对外暴露 OpenAI 兼容 /v1/chat/completions，
  自身作为中间层转发给真正的模型，无需改模型本体。
"""

from .store import MemoryStore
from .retriever import Retriever
from .injector import MemoryInjector

__all__ = ["MemoryStore", "Retriever", "MemoryInjector"]
__version__ = "0.1.0"
