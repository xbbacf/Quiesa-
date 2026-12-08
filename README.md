# Quiesa Memory · 给任何 AI 装上"长期记忆"

> 一个独立、零侵入的**记忆插件**。不用改模型本体，把它插在客户端和模型之间，
> 任何 OpenAI 兼容模型（本地 Quiesa、Ollama、vLLM、云端 API…）立刻具备跨会话记忆。

## 为什么需要它

模型的"记忆"只存在于上下文窗口里，关掉就忘。想让它记住你是谁、偏好什么、
聊过什么、你的资料——靠训练是做不出来的（那是架构决定的），只能靠工程：

    [你的客户端] → [Quiesa Memory 插件] → [真正的模型]
                          ↓
                  检索记忆 + 注入 + 存对话

本插件就是这一层。它对外是 OpenAI 兼容接口，对内自动：
1. 把用户消息、偏好、知识存进 SQLite（重启不丢）
2. 每次请求检索相关记忆，拼进 system prompt
3. 转发给真正的模型，再把回答存回库

## 能力

| 能力 | 说明 |
|---|---|
| 🧠 记住对话历史 | 每次往返自动入库，跨会话可检索 |
| 👤 记住用户偏好 | 自动抽取"我叫X/我喜欢X/我做X/记住：X" |
| 📚 知识库问答 | 导入文档/资料，提问时检索相关片段注入 |
| 🔍 语义检索 | 装了 sentence-transformers 走向量召回；没装自动降级字符 n-gram TF-IDF |
| 🔌 零侵入 | 标准 OpenAI 接口，改个 base_url 就能用 |

## 快速开始

```bash
# 1. 无需安装依赖即可运行（纯标准库 + SQLite）
cp config.example.json config.json
# 编辑 config.json：把 upstream.url 指向你的模型端点

# 2. 启动
python3 -m quiesa_memory.server --config config.json --port 8090
```

然后把你的客户端 `base_url` 指向 `http://127.0.0.1:8090/v1` 即可：

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8090/v1", api_key="任意")
# 只需在请求里带上 user 字段区分用户
client.chat.completions.create(
    model="Quiesa-Q4_K_M.gguf",
    messages=[{"role": "user", "content": "我叫阿伟，我喜欢喝咖啡"}],
    extra_body={"user": "alice"},
)
# 下次（哪怕新会话）问"我喜欢什么"，它会记得
```

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/v1/chat/completions` | OpenAI 兼容（支持 stream），自动记忆 |
| GET | `/v1/models` | 模型列表 |
| GET | `/memory/stats?user_id=` | 记忆统计（对话数/事实数/知识数） |
| GET | `/memory/facts?user_id=` | 用户档案 |
| GET | `/knowledge?user_id=` | 知识库条目 |
| POST | `/memory/add` | 手动写入事实 `{user_id, value, key?}` |
| POST | `/knowledge/add` | 导入知识 `{user_id, text/chunks, title?, chunk_size?}` |
| DELETE | `/memory/clear?user_id=` | 清空某用户全部记忆 |
| GET | `/health` | 健康检查 |

## 语义检索（可选增强）

默认降级用 TF-IDF，中文用字符 n-gram，无需任何依赖。
想开启真正的语义召回：

```bash
pip install sentence-transformers
```
然后在 `config.json` 设 `"prefer_semantic": true`。首次会下载多语言小模型（约 470MB）。

## 设计取舍

- **零依赖核心**：SQLite + 标准库，任何环境开箱即用，不因装不上向量库而跑不起来。
- **保守抽取**：只抽明确自述（"我叫X"），宁可漏抽不误抽；"我是谁"这类疑问不抽。
- **小模型友好**：记忆块精炼，用户画像放最前，照顾 0.5B 这类小模型的理解力。

## 实测效果（本地 Quiesa 7B · Q3_K_M 量化 · 纯 CPU 5 核）

**第 1 轮**（新会话，只说了自己是谁）：

> 用户：你好，我叫沈岸，我是一名算法工程师，业余喜欢爬山。
> 助手：你好，沈岸！我是 Quiesa，很高兴认识你。作为一名算法工程师，你在技术领域一定有很多独到的见解……

自动抽取入库：`name=沈岸`、`job=算法工程师`

**第 2 轮**（全新会话，只问身份，不给任何上下文）：

> 用户：你还记得我是谁吗？我是做什么工作的？
> 助手：当然记得，沈岸！你是一名算法工程师，业余时间喜欢爬山。

身份、职业、偏好全部召回，且主谓分明——"你是沈岸"，"我是 Quiesa"，不再混淆。

**多用户隔离**：换一个访客 ID 问同一问题，回答"我不知道你的名字"，不会串味。

**性能参考**：7B Q3 在 5 核 CPU 上约 4–5 tokens/s；0.5B 可达 15+ tokens/s，但表达质量和
主谓区分明显不如 7B（0.5B 偶尔会把"用户的身份"说成"自己的"）。

## 测试

```bash
python3 tests/test_memory.py
```
含事实抽取、存储、注入、代理端到端（桩上游）四个用例。

## 许可

MIT。
