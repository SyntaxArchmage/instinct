# rsi/trajectory/

**P1（与 `rsi/llm-finetune/` 同期），接口先定，代码后写。**

## Decision

**trajectory 的定义与存储使用 [Langfuse](https://langfuse.com)，不自研 store、不自研格式。**

- 自托管 Langfuse（Docker Compose / Helm），OSS 部分为 MIT；不使用 `/ee` 企业功能。
- 版本固定，升级前先跑 contract test。
- 我们拥有：**映射、导出、版本、以及 sidecar logprob 文件的保留**。
- Langfuse 拥有：trace 存储、UI、检索、**trace 保留策略**、评估界面。
- 删除 trace 不会删除 sidecar；必须有一个按 trace id 清理 sidecar 的 retention job。

## 数据模型映射

| instinct 概念 | Langfuse 对象 | 说明 |
|---|---|---|
| 一次 rollout | `trace` | metadata 记 model、adapter version、seed、sampling params、kernel tier、git commit |
| 一次模型调用 | `generation` observation | input/output、token usage、latency |
| per-token logprob | `trace` 的 metadata 指针 + 侧车文件 | 体积大，不塞进 Langfuse payload；侧车按 trace id 命名 |
| verifier / reward | `score` | 一条 rollout 可有多个 score（pass@k、partial credit、格式检查） |
| 训练集 | Langfuse `dataset` | 带版本；导出后交给 `finetune` |
| RSI run | `session` | 一轮 RSI 产生的全部 trace |

## 边界

```
inference frontend API ──► rsi/trajectory ──► Langfuse (external)
                                   │
                                   └──► dataset export ──► finetune
```

- 只读 frontend API 与 `contract/` 的 rollout record，不链接 `inference`。
- `finetune` 只消费导出的 dataset 文件，不直接读 Langfuse。

## 为什么不用自研

Langfuse 已提供 OTel tracing、sessions、scores、datasets、评估与 UI；自研等价物是纯负担。
与 [01](../../docs/design/01-inference-finetune-boundary.md) 的「不重复造轮子」一致。

## 状态

- [ ] Langfuse 自托管 + 版本固定
- [ ] rollout record → trace / generation / score 的映射
- [ ] 侧车 logprob 文件命名与保留策略
- [ ] dataset 导出格式与 finetune 的接口
