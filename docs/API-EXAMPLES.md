# API 调用示例（curl）

本文档给出可直接复制运行的大模型调用示例。所有示例都从 swaybot 的 `.env`
读取密钥与端点，**不硬编码任何密钥**。

## 环境准备

```bash
# 从 swaybot .env 读取配置（API_KEY / API_BASE / MODEL）
source <(grep -E '^SWAYBOT_(API_KEY|API_BASE|MODEL)=' /Users/askender/aix1/swaybot/.env | sed 's/^/export /')
```

- `SWAYBOT_API_BASE`：编程套餐端点 `https://open.bigmodel.cn/api/coding/paas/v4`
  （注意多一段 `/coding/`——标准端点 `/api/paas/v4` 与套餐端点是两套计费，
  套餐 key 必须走套餐端点，见 BENCHES.md 2026-10-25 条目）
- `SWAYBOT_MODEL`：默认 `glm-5.3-flash`

## 1. 最简调用（hello world）

```bash
source <(grep -E '^SWAYBOT_(API_KEY|API_BASE|MODEL)=' /Users/askender/aix1/swaybot/.env | sed 's/^/export /')

curl -sS "$SWAYBOT_API_BASE/chat/completions" \
  -H "Authorization: Bearer $SWAYBOT_API_KEY" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"$SWAYBOT_MODEL\",
    \"messages\": [{\"role\": \"user\", \"content\": \"用一句话回答：什么是 tau3-bench？\"}],
    \"max_tokens\": 512,
    \"temperature\": 0.0
  }"
```

返回里 `choices[0].message.content` 即为答案。

## 2. 直接指定 glm-5.3-flash（不读 env 变量版本）

```bash
# 替换 <YOUR_API_KEY> 为你的编程套餐 key
export GLM_API_KEY="<YOUR_API_KEY>"
export GLM_BASE="https://open.bigmodel.cn/api/coding/paas/v4"

curl -sS "$GLM_BASE/chat/completions" \
  -H "Authorization: Bearer $GLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "glm-5.3-flash",
    "messages": [
      {"role": "user", "content": "A train leaves at 3:45pm, travels 210 miles at 60mph with a 15-min stop halfway. What time does it arrive? Answer briefly."}
    ],
    "max_tokens": 2048,
    "temperature": 0.0
  }'
```

## 3. 工具调用（function calling）

```bash
source <(grep -E '^SWAYBOT_(API_KEY|API_BASE|MODEL)=' /Users/askender/aix1/swaybot/.env | sed 's/^/export /')

curl -sS "$SWAYBOT_API_BASE/chat/completions" \
  -H "Authorization: Bearer $SWAYBOT_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "glm-5.3-flash",
    "messages": [
      {"role": "system", "content": "You are a NetHack assistant. Use tools."},
      {"role": "user", "content": "What is 17*23 + 8?"}
    ],
    "tools": [{
      "type": "function",
      "function": {
        "name": "calculate",
        "description": "Evaluate an arithmetic expression",
        "parameters": {
          "type": "object",
          "properties": {"expression": {"type": "string"}},
          "required": ["expression"]
        }
      }
    }],
    "tool_choice": "auto",
    "max_tokens": 512,
    "temperature": 0.0
  }'
```

返回里 `choices[0].message.tool_calls` 含模型决定调用的函数名与参数。

## 4. 开启 thinking（推理预算）

在 JSON body 里加 `"thinking": {"type": "enabled"}`：

```bash
curl -sS "$SWAYBOT_API_BASE/chat/completions" \
  -H "Authorization: Bearer $SWAYBOT_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "glm-5.3-flash",
    "messages": [{"role": "user", "content": "Solve step by step: 17*23 + 8"}],
    "max_tokens": 2048,
    "temperature": 0.0,
    "thinking": {"type": "enabled"}
  }'
```

返回里 `choices[0].message.reasoning_content` 是推理过程，`usage.completion_tokens_details.reasoning_tokens` 是推理 token 数。

**背景**（BENCHES.md v10 节）：不显式开启时端点默认约 17 个 reasoning tokens
（近零思考）；显式开启后产出 700-1100 字符推理。thinking 与工具调用可共存。

## 5. 查看可用模型列表

```bash
curl -sS "$SWAYBOT_API_BASE/models" \
  -H "Authorization: Bearer $SWAYBOT_API_KEY"
```

当前套餐端点可用：`glm-4.5 / 4.5-air / 4.6 / 4.7 / glm-5 / 5-turbo / 5.1 / 5.2 /
5.3 / 5.3-flash / 5.3-flashx`。换模型只需改 `model` 字段。

## 6. 完全独立调用（不经过 swaybot 任何代码）

以下示例**只依赖 curl 与 bigmodel API**，与 swaybot 项目完全解耦——把
`你的key` 换成你的 bigmodel API key 即可直接运行：

```bash
# 替换为你的 bigmodel API key（编程套餐 key 用 /coding/ 端点）
export GLM_API_KEY="你的key"
```

**最简调用：**

```bash
curl -sS "https://open.bigmodel.cn/api/coding/paas/v4/chat/completions" \
  -H "Authorization: Bearer $GLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "glm-5.3-flash",
    "messages": [
      {"role": "user", "content": "用一句话介绍 NetHack"}
    ],
    "max_tokens": 512,
    "temperature": 0.0
  }'
```

**带工具调用（function calling）：**

```bash
curl -sS "https://open.bigmodel.cn/api/coding/paas/v4/chat/completions" \
  -H "Authorization: Bearer $GLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "glm-5.3-flash",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "计算 17*23+8"}
    ],
    "tools": [{
      "type": "function",
      "function": {
        "name": "calculate",
        "description": "Evaluate arithmetic expression",
        "parameters": {
          "type": "object",
          "properties": {"expression": {"type": "string"}},
          "required": ["expression"]
        }
      }
    }],
    "tool_choice": "auto",
    "max_tokens": 512,
    "temperature": 0.0
  }'
```

**开启 thinking（推理模式）：**

```bash
curl -sS "https://open.bigmodel.cn/api/coding/paas/v4/chat/completions" \
  -H "Authorization: Bearer $GLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "glm-5.3-flash",
    "messages": [{"role": "user", "content": "分步计算：17*23+8"}],
    "max_tokens": 2048,
    "temperature": 0.0,
    "thinking": {"type": "enabled"}
  }'
```

**实测注意事项（2026-11-03 真实调用验证）**：该端点上 glm-5.3-flash 默认会
产出很长的推理——`max_tokens=1024` 的调用中 1022 tokens 全在思考，`content`
为空、`finish_reason=length`。要拿到直接答案，必须显式控制 thinking：
`"thinking": {"type": "disabled"}`（关闭推理直接回答）或给 thinking 留足预算
（`max_tokens=4096+`）。这是真实调用踩过的坑，不是文档理论。

**模型列表：**

```bash
curl -sS "https://open.bigmodel.cn/api/coding/paas/v4/models" \
  -H "Authorization: Bearer $GLM_API_KEY"
```

要点：
- 端点是 `https://open.bigmodel.cn/api/coding/paas/v4`（编程套餐 key 必须走这个
  带 `/coding/` 的路径；标准端点 `/api/paas/v4` 会报余额不足）
- 返回里 `choices[0].message.content` 是文本答案，`tool_calls` 是函数调用
