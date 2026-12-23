# 限流 1302 探测（2026-12-23）

目的：为大模型调用在供应商限流下的韧性改造（分支 `agent/ratelimit`）钉死事实——
1302 错误到底骑在什么 HTTP 状态码上、openai SDK 抛什么异常、失败是否间歇。

方法：`probe.py`，极小请求（`max_tokens=32, temperature=0,
thinking={"type":"disabled"}`，prompt "Reply with exactly: OK"），key 只从
worktree `.env` 读、只进 Authorization 头，不落盘。每行调用记录
`probe_results.jsonl`。共发出 5+5（run1）+ 6（run2）= 16 个真实请求。

## 结论（run2 有效数据 + run1 原始 HTTP 数据）

1. **HTTP 状态码 = 429**。run1 的 5 次裸 httpx 调用全部 `http_status=429`、
   体码 `"1302"`、间隔 5 秒无一成功（当时并发代理多）。
2. **openai SDK 异常 = `openai.RateLimitError`**（`APIStatusError` 子类），
   `status_code=429`；SDK 把 `{"error": {...}}` 信封拆开，`exc.body` 直接是
   `{"code": "1302", "message": "您的账户已达到速率限制，请您控制请求频率"}`。
   `rate_headers` 为空——**没有 Retry-After / X-RateLimit-\* 可用**。
3. **限流是间歇的**：run2 的 6 个 SDK 请求（间隔 5-6 秒）4 成功 2 被拒；
   成功请求 content="OK"、finish_reason=stop、延迟 0.8-1.1 秒。
4. 由此推论：现有 `_is_retryable`（429/5xx → 可重试）**本来就会重试 1302**，
   缺口不在判定而在预算——旧默认 3 次重试、退避 1/2/4 秒共约 7 秒，对持续
   数分钟的账户级限流几乎必然耗尽，且耗尽后静默返回 None。

## 数据有效性声明（重要）

`probe_results.jsonl` 里 **run1 的 5 行 `sdk_exc` 无效**：run1 的 probe.py 有
bug，把 `thinking` 当成 `chat.completions.create()` 的顶层 kwarg 传入，SDK 以
`TypeError: Completions.create() got an unexpected keyword argument 'thinking'`
拒绝——这是探测脚本自身的错误，不是供应商行为。run1 的 5 行 `raw_http` 有效。
run2 的 6 行（`"run": "run2"`）全部有效。上表结论 1 来自 run1 raw_http，
结论 2/3 来自 run2，不依赖任何无效行。

## 修复落点

- `swaybot/models.py`：限流专用重试预算（默认 5 次、2/4/8/16/30 秒、单次封顶
  30 秒；`SWAYBOT_RATE_LIMIT_RETRIES/BACKOFF/MAX_WAIT` 可调）、体码 1302 兜底
  判定、`model.rate_limited` / `model.rate_limit_exhausted` 事件。
- `docs/API-EXAMPLES.md`：新增"限流（错误码 1302）的表现与应对"小节。
- 回归测试：`tests/test_models.py` 新增 8 项（mock 客户端，不联网）。
