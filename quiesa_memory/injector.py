"""记忆抽取 + 注入。

抽取：从用户消息里识别「长期事实/偏好」，只抽明确自述，宁可漏抽不误抽。

注入：把「用户档案 facts + 相关历史对话 + 知识库片段」拼成 system 记忆块，
注入到请求最前面。考虑到小模型对长 system 利用弱，注入块尽量精炼、
把最关键的用户档案放最前面。
"""
import re

from .retriever import Retriever

# 名字：只取"我叫X"/"我的名字是X"，X 到 标点/虚词 为止，长度 2-12
_NAME_PATS = [
    # "我的名字/姓名/称呼是 X" 或 "我叫 X"（不允许单独"我是"，避免把职业当名字）
    re.compile(r"我(?:的名字|姓名|称呼)是\s*([\u4e00-\u9fffA-Za-z0-9_]{2,12}?)(?=[，。,.！!？?\s]|是一|在|的|$)"),
    re.compile(r"我叫\s*([\u4e00-\u9fffA-Za-z0-9_]{2,12}?)(?=[，。,.！!？?\s]|是一|在|的|$)"),
    re.compile(r"叫我\s*([\u4e00-\u9fffA-Za-z0-9_]{2,12}?)(?=[，。,.！!？?\s]|$|[是一的])"),
]
_LIKE_PAT = re.compile(r"我(?:很|最|特别)?(?:喜欢|爱)\s*([^\n，。,.！!？?]{1,20})")
_DISLIKE_PAT = re.compile(r"我(?:很|最|特别)?(?:不喜欢|讨厌)\s*([^\n，。,.！!？?]{1,20})")
_PROJECT_PAT = re.compile(r"我(?:在|正在)(?:做|开发|研究|搞)\s*([^\n，。,.！!？?]{1,20})")
_JOB_PAT = re.compile(r"我(?:是|是一名|是一名|做)\s*([^\n，。,.！!？?]{1,12}?)(?:工程师|开发|设计师|老师|医生|学生|经理|老板)")
# "我是一名前端工程师" -> job=前端工程师
_JOB_PAT2 = re.compile(r"我(?:是一名|是|做)?\s*([^\n，。,.！!？?]{1,10}?(?:工程师|设计师|老师|医生|学生|经理|程序员|产品经理))")
_NOTE_PAT = re.compile(r"记住[：:，,\s]*(.{1,60})")

_MEMORY_INTENT = re.compile(r"记住|记一下|别忘了|请记得|记着")


def _clean_name(v):
    v = v.strip()
    for suf in ("，", "。", "！", "!", "?", "？", "的"):
        if v.endswith(suf):
            v = v[:-1]
    # 过滤疑问词/代词/疑问短语
    bad = {"谁", "什么", "吗", "呢", "谁吗", "什么吗", "什么名字", "哪", "哪个",
           "什么名字", "谁啊", "叫什么", "叫什么名字"}
    if v in bad or len(v) < 2 or v.startswith("什么") or v.endswith("什么"):
        return None
    return v


def extract_facts(text):
    """返回 [(key, value), ...]。"""
    if not text or len(text) > 500:
        return []
    out = []
    seen = set()

    def add(key, value):
        value = (value or "").strip()
        if not value:
            return
        k = (key, value)
        if k not in seen:
            seen.add(k)
            out.append((key, value))

    # 名字（只在明确自述句式里抽）
    for pat in _NAME_PATS:
        for m in pat.finditer(text):
            name = _clean_name(m.group(1))
            if name:
                add("name", name)
                break

    # 职业
    for m in _JOB_PAT2.finditer(text):
        add("job", m.group(1).strip())

    # 喜好（过滤疑问残留，如"喝什么"）
    for m in _LIKE_PAT.finditer(text):
        v = m.group(1).strip()
        if v and not v.endswith("什么") and v not in ("什么", "什么？", "什么?"):
            add("like", v)
    for m in _DISLIKE_PAT.finditer(text):
        v = m.group(1).strip()
        if v and not v.endswith("什么"):
            add("dislike", v)

    # 项目
    for m in _PROJECT_PAT.finditer(text):
        add("project", m.group(1).strip())

    # 显式"记住：..."
    for m in _NOTE_PAT.finditer(text):
        add("note", m.group(1).strip())

    return out


def has_memory_intent(text):
    return bool(text) and bool(_MEMORY_INTENT.search(text))


class MemoryInjector:
    def __init__(self, store, retriever=None, max_items=8, verbose=False):
        self.store = store
        self.retriever = retriever or Retriever(verbose=verbose)
        self.max_items = max_items
        self.verbose = verbose

    def remember_user_message(self, user_id, text, session=None):
        self.store.add_message(user_id, "user", text, session=session)
        facts = extract_facts(text)
        for key, value in facts:
            self.store.add_fact(user_id, value, key=key, source="auto")
        if self.verbose and facts:
            print("[memory] 抽取事实:", facts)
        return facts

    def remember_assistant_message(self, user_id, text, session=None):
        self.store.add_message(user_id, "assistant", text, session=session)

    def _profile_line(self, facts):
        """把 facts 汇总成一句紧凑的用户画像，放最前面。"""
        picked = {}
        for f in facts:
            k = f["key"] or "note"
            if k not in picked:  # 同 key 取最新（facts 已按时间倒序）
                picked[k] = f["value"]
        parts = []
        label = {"name": "称呼", "job": "职业", "like": "喜欢", "dislike": "不喜欢",
                 "project": "在做", "note": "备注"}
        for k, v in picked.items():
            parts.append(f"{label.get(k, k)}={v}")
        if not parts:
            return None
        return "用户画像：" + "；".join(parts) + "。"

    def build_memory_context(self, user_id, query, budget_chars=1200):
        parts = []
        debug = {"facts": 0, "messages": 0, "knowledge": 0}

        facts = self.store.all_facts(user_id, limit=50)
        if facts:
            profile = self._profile_line(facts)
            if profile:
                parts.append(profile)
            # 完整列表作为补充（只列非重复的）
            lines = []
            for f in facts[:20]:
                lines.append("- " + (f"{f['key']}: " if f["key"] else "") + f["value"])
                self.store.touch_fact(f["id"])
            if lines:
                parts.append("【用户档案】\n" + "\n".join(lines))
            debug["facts"] = len(facts)

        kb = self.store.all_knowledge(user_id)
        if kb:
            items = [{"text": k["chunk"], "title": k.get("title"), "source": k.get("source")} for k in kb]
            hits = self.retriever.search(items, query, top_k=3)
            if hits:
                lines = []
                for score, d in hits:
                    title = d.get("title") or d.get("source") or "资料"
                    lines.append(f"- [{title}] {d['text'][:250]}")
                parts.append("【相关资料】\n" + "\n".join(lines))
                debug["knowledge"] = len(hits)

        msgs = self.store.recent_messages(user_id, limit=60)
        if msgs:
            items = [{"text": m["content"], "role": m["role"], "ts": m["ts"]} for m in msgs]
            hits = self.retriever.search(items, query, top_k=3)
            lines = []
            for score, d in hits:
                if d["text"].strip() == (query or "").strip():
                    continue
                role = "用户" if d["role"] == "user" else "助手"
                lines.append(f"- {role}：{d['text'][:150]}")
            if lines:
                parts.append("【过往对话】\n" + "\n".join(lines))
                debug["messages"] = len(lines)

        if not parts:
            return None, debug

        header = ("以下是你和当前用户之前的记忆。注意：这些描述的是【用户】，不是你自己。"
                  "请自然地利用这些信息回答，不要把用户的信息说成你自己的：\n")
        text = header + "\n".join(parts)
        if len(text) > budget_chars:
            text = text[:budget_chars] + "\n……（已截断）"
        return text, debug
