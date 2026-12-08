"""Quiesa Memory 代理服务（纯标准库，OpenAI 兼容）。

工作方式：
    客户端 → [本服务] → 真正的模型（OpenAI 兼容端点）
              ↓
        检索记忆、注入 system、存对话

因此它是一层"记忆中间件"：不用改模型本体，把它插在客户端和模型之间即可。
任何支持 base_url 的客户端（网页、SDK、Ollama、vLLM…）只要指向本服务就行。

接口：
    POST /v1/chat/completions   兼容 OpenAI（支持 stream）
    GET  /v1/models
    GET  /memory/stats?user_id= 记忆统计
    GET  /memory/facts?user_id= 用户档案
    POST /memory/add            手动写入事实/知识
    POST /knowledge/add         导入知识片段
    DELETE /memory/clear        清空某用户记忆
    GET  /health
"""
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from .store import MemoryStore
from .retriever import Retriever
from .injector import MemoryInjector


class Config:
    def __init__(self, d):
        d = d or {}
        self.host = d.get("host", "0.0.0.0")
        self.port = int(d.get("port", 8090))
        self.db = d.get("db", "data/memory.db")
        up = d.get("upstream", {}) or {}
        self.upstream_url = up.get("url", "http://127.0.0.1:11434/v1")
        self.upstream_key = up.get("api_key", "")
        self.upstream_model = up.get("model", "Quiesa-Q4_K_M.gguf")
        self.timeout = int(up.get("timeout", 120))
        self.embedding_model = d.get("embedding_model")
        self.prefer_semantic = bool(d.get("prefer_semantic", True))
        self.verbose = bool(d.get("verbose", True))
        self.memory_budget = int(d.get("memory_budget_chars", 1200))


class MemoryProxy:
    def __init__(self, cfg):
        self.cfg = cfg
        self.store = MemoryStore(cfg.db)
        self.retriever = Retriever(cfg.embedding_model, cfg.prefer_semantic, cfg.verbose)
        self.injector = MemoryInjector(self.store, self.retriever, verbose=cfg.verbose)

    def _endpoint(self):
        u = self.cfg.upstream_url.rstrip("/")
        return u if u.endswith("/chat/completions") else u + "/chat/completions"

    def _upstream(self, payload, stream):
        headers = {"Content-Type": "application/json"}
        if self.cfg.upstream_key:
            headers["Authorization"] = "Bearer " + self.cfg.upstream_key
        req = urllib.request.Request(
            self._endpoint(), data=json.dumps(payload, ensure_ascii=False).encode(),
            headers=headers, method="POST")
        return urllib.request.urlopen(req, timeout=self.cfg.timeout)

    def complete(self, body):
        """非流式：注入记忆 → 转发 → 存对话。"""
        user_id = body.get("user") or body.get("user_id") or "default"
        messages = list(body.get("messages") or [])
        stream = bool(body.get("stream"))
        session = body.get("session")

        # 最后一条 user 作为检索 query
        last_user = next((m.get("content", "") for m in reversed(messages)
                          if m.get("role") == "user"), "")
        mem_text, debug = self.injector.build_memory_context(
            user_id, last_user, budget_chars=self.cfg.memory_budget)

        # 注入记忆到 system
        if mem_text:
            if messages and messages[0].get("role") == "system":
                messages[0] = {"role": "system",
                               "content": messages[0]["content"] + "\n\n" + mem_text}
            else:
                messages.insert(0, {"role": "system", "content": mem_text})

        payload = {
            "model": body.get("model") or self.cfg.upstream_model,
            "messages": messages,
            "temperature": body.get("temperature", 0.7),
            "max_tokens": body.get("max_tokens", 512),
            "stream": stream,
        }

        # 写入用户消息 + 抽取事实
        if last_user:
            self.injector.remember_user_message(user_id, last_user, session=session)

        resp = self._upstream(payload, stream)

        if stream:
            return self._relay_stream(resp, user_id, session)
        else:
            data = json.load(resp)
            try:
                answer = data["choices"][0]["message"]["content"]
                self.injector.remember_assistant_message(user_id, answer, session=session)
            except Exception:
                pass
            return "application/json", json.dumps(
                data, ensure_ascii=False).encode()

    def _relay_stream(self, resp, user_id, session):
        """流式转发，同时累积 assistant 内容用于存储。"""
        def gen():
            buf = []
            for raw in resp:
                line = raw.decode("utf-8", "replace")
                yield raw
                s = line.strip()
                if s.startswith("data:"):
                    d = s[5:].strip()
                    if d and d != "[DONE]":
                        try:
                            chunk = json.loads(d)
                            piece = chunk["choices"][0].get("delta", {}).get("content")
                            if piece:
                                buf.append(piece)
                        except Exception:
                            pass
            if buf:
                self.injector.remember_assistant_message(
                    user_id, "".join(buf), session=session)
        return "text/event-stream", gen()


class Handler(BaseHTTPRequestHandler):
    proxy = None  # 由 main 注入

    def log_message(self, fmt, *args):
        if self.proxy and self.proxy.cfg.verbose:
            sys.stderr.write("[mem] %s\n" % (fmt % args))

    def _send_json(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,DELETE,OPTIONS")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def _body(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        if not n:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8", "replace"))

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        uid = (q.get("user_id") or ["default"])[0]
        p = self.proxy
        if u.path == "/health":
            return self._send_json(200, {"status": "ok", "version": "0.1.0",
                                         "upstream": p.cfg.upstream_model})
        if u.path == "/v1/models":
            return self._send_json(200, {"object": "list", "data": [
                {"id": "quiesa-memory", "object": "model", "owned_by": "Quiesa"}]})
        if u.path == "/memory/stats":
            return self._send_json(200, p.store.stats(uid))
        if u.path == "/memory/facts":
            return self._send_json(200, {"facts": p.store.all_facts(uid)})
        if u.path == "/knowledge":
            return self._send_json(200, {"items": p.store.all_knowledge(uid)})
        return self._send_json(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        p = self.proxy
        try:
            body = self._body()
        except Exception as e:
            return self._send_json(400, {"error": f"bad json: {e}"})

        if u.path in ("/v1/chat/completions", "/chat/completions"):
            try:
                ctype, data = p.complete(body)
                if ctype == "text/event-stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self._cors()
                    self.end_headers()
                    for chunk in data:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self._cors()
                    self.end_headers()
                    self.wfile.write(data)
            except urllib.error.HTTPError as e:
                return self._send_json(502, {"error": f"upstream {e.code}"})
            except Exception as e:
                return self._send_json(502, {"error": f"proxy error: {type(e).__name__}: {e}"})
            return

        if u.path in ("/memory/add", "/knowledge/add"):
            uid = body.get("user_id", "default")
            if u.path == "/memory/add":
                fid = p.store.add_fact(uid, body.get("value", ""),
                                       key=body.get("key"), source="manual")
                return self._send_json(200, {"ok": True, "id": fid})
            else:
                # 支持直接传 chunk 或传 text（自动切块）
                chunks = body.get("chunks")
                if not chunks:
                    text = body.get("text", "")
                    size = int(body.get("chunk_size", 400))
                    chunks = [text[i:i + size] for i in range(0, len(text), size)] if text else []
                ids = [p.store.add_knowledge(uid, c, title=body.get("title"),
                                             source=body.get("source")) for c in chunks]
                return self._send_json(200, {"ok": True, "count": len(ids)})

        return self._send_json(404, {"error": "not found"})

    def do_DELETE(self):
        u = urlparse(self.path)
        if u.path == "/memory/clear":
            q = parse_qs(u.query)
            uid = (q.get("user_id") or ["default"])[0]
            with self.proxy.store._lock, self.proxy.store._conn() as c:
                c.execute("DELETE FROM messages WHERE user_id=?", (uid,))
                c.execute("DELETE FROM facts WHERE user_id=?", (uid,))
                c.execute("DELETE FROM knowledge WHERE user_id=?", (uid,))
            return self._send_json(200, {"ok": True})
        return self._send_json(404, {"error": "not found"})


def make_server(cfg):
    proxy = MemoryProxy(cfg)
    Handler.proxy = proxy
    httpd = ThreadingHTTPServer((cfg.host, cfg.port), Handler)
    return httpd, proxy


def load_config(path=None):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Quiesa Memory 记忆代理")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--upstream", help="上游 OpenAI 兼容端点，如 http://127.0.0.1:11434/v1")
    ap.add_argument("--model", help="上游模型名")
    ap.add_argument("--db", help="SQLite 路径")
    a = ap.parse_args()

    d = load_config(a.config)
    if a.host: d["host"] = a.host
    if a.port: d["port"] = a.port
    if a.db: d["db"] = a.db
    if a.upstream or a.model:
        up = d.setdefault("upstream", {})
        if a.upstream: up["url"] = a.upstream
        if a.model: up["model"] = a.model
    cfg = Config(d)
    httpd, proxy = make_server(cfg)
    print(f"Quiesa Memory 启动: http://{cfg.host}:{cfg.port}  "
          f"(upstream={cfg.upstream_model})", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
