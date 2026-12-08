# 管理页面

助手启动时会自动开启本地控制台，默认端口 8765：

```
http://127.0.0.1:8765
```

页面只监听 `127.0.0.1`，不引入外部前端依赖，离线可用。

## 页面结构

### 对话

- **延迟**：最近若干轮的平均 ASR / LLM 首字 / 首块音频 / 总耗时；
- **最近对话**：用户问题、助手回复、每轮耗时、是否被打断；
- **系统事件**：唤醒、超时、ASR 空结果、错误、进程启动/退出。

数据来自 `vas.state.RuntimeState`，并持久化到
`~/.cache/vas/history.jsonl`。可点「清空记录」删除。

### 接入 Agent

- 从 OpenCode 读取当前目录的 agent 列表（build / plan 等 primary agent）；
- 读取会话列表，显示标题、当前 agent、模型、最后活动时间；
- 选择会话后会自动带出该会话的 agent；
- 「绑定并应用」会保存会话/agent 到配置，并调用 OpenCode API 切换该会话的 agent；
- 「新建并绑定会话」会用当前选择的 agent 创建一个语音会话。

该页主要用于旧 `auto` 模式和调试；MCP 主动模式下由外部 Agent 自己管理会话。

### 音色

- 列出内置音色与自定义克隆音色；
- 试听（走 TTS HTTP 服务，不会在助手进程里重复加载模型）；
- 上传参考音频（5–20 秒清晰人声）并保存；
- 可填写参考音频对应的文字，显著提升 Qwen3 克隆效果；
- 设为默认、删除；
- 设为默认后会在后台用新音色重录唤醒应答。

### 设置

- LLM 系统提示词、超时；
- 唤醒词、打断词、活跃窗口；
- ASR 后端/设备、静音切句；
- TTS 后端（优先级、服务地址走配置文件/环境变量，不在页面上改）；
- 开机自启开关、一键重启服务。
- TTS 后端/设备改动会在下方列出差异与模型下载需求，并显示橙色
  「需重启生效」预警（带重启按钮），改动即自动保存；缺模型时提供
  「下载模型」按钮，后台经 ModelScope 下载到服务实际加载路径，
  带进度显示，下完重启即用。

保存写入 `~/.config/vas/config.json`。唤醒词、ASR/TTS 后端等需要重启助手
才会完全生效，页面会提示。

### 系统

- **模型预加载**：TTS/ASR/唤醒/打断/LLM 会话的加载状态和耗时；
- **服务与硬件**：TTS 后端健康、GPU/CPU/内存、自动调参原因、TTS 顺序；
- **日志尾部**：最近 160 行，方便排障。

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/healthz` | 存活检查 |
| GET | `/api/state` | 状态 + 硬件 + 对话 + 指标 |
| GET | `/api/config` | 当前配置 |
| POST | `/api/config` | `{patch:{section:{...}}}` 保存配置 |
| GET | `/api/agent/state` | Agent 列表、会话列表、当前绑定 |
| POST | `/api/agent/select` | `{session,agent,apply_agent}` 绑定会话/Agent |
| POST | `/api/agent/new` | `{agent,title}` 新建语音会话 |
| GET | `/api/transcript` | 最近对话 |
| GET | `/api/events` | 最近事件 |
| GET | `/api/tts/spks` | 音色列表（不加载模型） |
| GET | `/api/tts/synthesize?text=…&voice=…` | 试听 |
| POST | `/api/tts/upload` | JSON base64 上传音频 |
| POST | `/api/tts/save_voice` | `{name,path}` 保存音色 |
| POST | `/api/tts/set_default` | `{name}` 设默认 |
| POST | `/api/tts/delete_voice` | `{name}` 删除 |
| POST | `/api/history/clear` | 清空对话记录 |
| GET | `/api/logs?lines=120` | 日志尾部 |

## 修改端口

```bash
VAS_WEBUI_PORT=9000 vas auto
```

或写入 `~/.config/vas/vas.env`。
