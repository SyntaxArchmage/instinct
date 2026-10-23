# harness/pi/

**MVP 默认且唯一的 harness 适配器。** 接口与共用约束见 [`../README.md`](../README.md)。

pi 特有行为：

1. 指向 instinct server：`base_url`、model id、API key。
2. 生成隔离的 settings / session 目录，不碰用户的 `~/.pi`。
3. 提供 `launch` 与 `exec`。
4. 运行默认值：显式 max tokens 与 stop 规则，防止 thinking 模式循环。
5. 不修改 harness 本身，不做 patch。
