# harness/

Agent harness 适配器。每个子目录一个 harness，通过统一插件接口接入 instinct serving。

**MVP 只实现 `pi`。** `dsh` / `claude` / `opencode` 是 placeholder；选择它们必须显式报错，
不得静默回退到 `pi`。

## 插件接口

| 入口 | 作用 |
|---|---|
| `describe()` | 名称、可执行文件解析、所需环境变量 |
| `env(base_url, api_key, model)` | 生成 harness 所需环境 |
| `launch(args)` | 启动，并保持 session / settings 隔离 |
| `exec(args)` | 在隔离环境里执行子命令 |

所有 adapter 共用的约束：

- 不链接 `inference`；只经 HTTP（OpenAI / Anthropic 兼容）或 CLI 调用。
- 每个 harness 使用独立 settings / session 目录，不污染用户配置。
- 不支持时显式失败，不允许回退到其它 harness。

## 目录

| 目录 | 状态 | 备注 |
|---|---|---|
| `pi/` | **实现（MVP 默认且唯一）** | |
| `dsh/` | placeholder | |
| `claude/` | placeholder | Anthropic 兼容端点 |
| `opencode/` | placeholder | OpenAI 兼容端点 |
