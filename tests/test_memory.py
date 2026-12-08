"""端到端测试：不依赖真实模型，用桩上游验证记忆链路。"""
import json
import os
import sys
import tempfile
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quiesa_memory.store import MemoryStore
from quiesa_memory.injector import MemoryInjector, extract_facts, has_memory_intent
from quiesa_memory.server import Config, make_server


def test_extract():
    assert ("name", "小明") in extract_facts("我叫小明")
    assert any(k == "like" for k, _ in extract_facts("我喜欢喝茶"))
    assert has_memory_intent("请记住：我的项目叫 Quiesa")
    facts = dict(extract_facts("记住：我的项目是 Quiesa，我喜欢 Python"))
    assert facts.get("project") == "Quiesa" or any("Quiesa" in v for v in facts.values())
    print("✓ 事实抽取")


def test_store():
    tmp = tempfile.mktemp(suffix=".db")
    s = MemoryStore(tmp)
    s.add_message("u1", "user", "你好")
    s.add_message("u1", "assistant", "你好呀")
    assert s.count_messages("u1") == 2
    s.add_fact("u1", "小明", key="name")
    assert any(f["value"] == "小明" for f in s.all_facts("u1"))
    s.add_knowledge("u1", "Quiesa 是一个本地 AI 助手")
    st = s.stats("u1")
    assert st == {"messages": 2, "facts": 1, "knowledge": 1}
    os.remove(tmp)
    print("✓ 存储层")


def test_inject_context():
    tmp = tempfile.mktemp(suffix=".db")
    s = MemoryStore(tmp)
    inj = MemoryInjector(s, verbose=False)
    inj.remember_user_message("u1", "我叫小红，我喜欢摄影")
    inj.remember_assistant_message("u1", "好的小红，记下了")
    ctx, dbg = inj.build_memory_context("u1", "我喜欢什么？")
    assert ctx and "小红" in ctx
    assert dbg["facts"] >= 1
    os.remove(tmp)
    print("✓ 记忆注入（含偏好召回）")


def test_proxy_e2e():
    """起一个桩上游，验证：记忆注入到 system + 对话被存储。"""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    captured = {}

    class Stub(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n))
            captured["body"] = body
            resp = {
                "id": "x", "object": "chat.completion",
                "choices": [{"index": 0, "message": {
                    "role": "assistant", "content": "我记得你，小红。"},
                    "finish_reason": "stop"}],
            }
            data = json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    stub = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    stub_port = stub.server_address[1]
    threading.Thread(target=stub.serve_forever, daemon=True).start()

    tmp = tempfile.mktemp(suffix=".db")
    cfg = Config({"host": "127.0.0.1", "port": 0, "db": tmp,
                  "upstream": {"url": f"http://127.0.0.1:{stub_port}/v1",
                               "model": "stub"}, "verbose": False})
    httpd, proxy = make_server(cfg)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    time.sleep(0.5)

    # 第一轮：自我介绍
    def post(payload):
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        return json.load(urllib.request.urlopen(req, timeout=10))

    post({"user": "u1", "messages": [{"role": "user", "content": "我叫小红，我喜欢摄影"}]})
    # 第二轮：问它记不记得
    post({"user": "u1", "messages": [{"role": "user", "content": "我喜欢什么？"}]})

    # 第二轮发给上游的 system 里应含"小红"
    msgs = captured["body"]["messages"]
    sys_text = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "system")
    assert "小红" in sys_text, "记忆未注入 system: " + sys_text[:200]

    # 对话应被存储
    assert proxy.store.count_messages("u1") == 4  # 2 轮 × (user+assistant)
    print("✓ 代理端到端（记忆注入 + 对话存储）")

    httpd.shutdown(); stub.shutdown()
    os.remove(tmp)


if __name__ == "__main__":
    test_extract()
    test_store()
    test_inject_context()
    test_proxy_e2e()
    print("\n全部测试通过 ✅")
