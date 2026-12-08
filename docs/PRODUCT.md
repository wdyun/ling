# 语音助手 · 产品文档

> 版本：代码 0.2.0（MCP 服务自报 0.3.0）  
> 更新：2026-12-07  
> 文档视角：产品 / 用户旅程 / 风险自检，不替代 README 的安装说明和 docs/ 下的专题文档。

---

## 1. 一页纸

**一句话定位**

把本机的麦克风、语音识别、大模型和语音合成串成一条低延迟对话链路，让 OpenCode 里的 Agent 能“听得见、说得出”，并且数据尽量不出本机。

**它是什么**

- 一个面向 Linux + NVIDIA 工作站的本地语音外设层；
- 一个可被 OpenCode、脚本、WebUI、MCP 客户端复用的语音能力；
- 一个可换 ASR / TTS 后端、可克隆音色、可打断、可观测的工程化项目。

**它不是什么**

- 不是开箱即用的消费级智能音箱；
- 不是云端多租户 SaaS；
- 不是通用会议转写工具；
- 当前也不适合完全不懂命令行的普通用户直接安装。

**核心价值**

| 价值 | 说明 |
| --- | --- |
| 隐私 | ASR、TTS、LLM 默认都在本机/本机服务；WebUI 只监听 127.0.0.1 |
| 低延迟 | 流式切段 + 多线程合成/播放，边生成边出声 |
| 可定制 | 唤醒词、打断词、音色、TTS 后端、提示词都可改 |
| 可组合 | 自动模式、WebUI、MCP 三种入口共用同一套语音能力 |
| 可运维 | 单实例锁、轮转日志、健康检查、延迟指标、systemd 部署 |

**当前形态**

```
麦克风 → 唤醒词 → VAD 切句 → ASR → OpenCode Agent
                                      ├─ 自动模式：文字回复流式送入 TTS，全部朗读
                                      └─ MCP 模式：Agent 自己调 tts_speak，选择性朗读
                                                        ↓
                                              Qwen3 / CosyVoice / EdgeTTS
                                                        ↓
                                                     扬声器
```

---

## 2. 用户与场景

### 2.1 目标用户

- 有 Linux 桌面/工作站，装有 NVIDIA 显卡；
- 本地跑 OpenCode / 本地大模型，习惯用命令行和配置文件；
- 希望“动嘴不动手”地询问、查阅、让 Agent 干活；
- 对隐私敏感，不希望语音和文本默认上云。

### 2.2 典型场景

| 场景 | 用户动作 | 产品回应 |
| --- | --- | --- |
| 写代码时提问 | 说唤醒词，直接问 | 唤醒应答 → 识别 → Agent 回答 → 语音播报 |
| 长回答只想听结论 | 开启 MCP 模式 | Agent 只把结论用 `tts_speak` 读出来，细节留在屏幕 |
| 听到一半想插话 | 说“停止/别说了” | 自动模式打断播报，回到聆听 |
| 想换自己的声音 | WebUI 上传参考音频、设默认 | 克隆音色用于后续播报和唤醒应答 |
| 没有显示器 | 语音问状态 | `vas doctor` / WebUI 系统页 / 语音回答 |
| 多个 Agent 会话 | WebUI 选择会话和 Agent | 语音提问进入指定会话 |

### 2.3 非目标

- 多人同时说话、会议级分离；
- 手机 App、公网访问、多租户鉴权；
- 消费级“插电即用”的硬件产品；
- 专业级录音/转写精度。

---

## 3. 能力地图

| 能力 | 入口 | 状态 | 说明 |
| --- | --- | --- | --- |
| 唤醒词 | `vas auto` | 可用 | sherpa-onnx KWS，默认含贾维斯、小迪等 7 个词 |
| VAD 切句 | `vas auto` | 可用 | webrtcvad + 静音时长/起音帧 |
| 语音识别 | `vas auto` | 可用 | SenseVoice 默认，可选 Whisper 回退 |
| 打断 | `vas auto` | 可用（仅本地播报） | 打断词 KWS；MCP 播报暂不支持 |
| 流式播报 | `vas auto` | 可用 | 按标点切段，多线程合成 + 播放 |
| 多 TTS 后端 | 自动/手动 | 可用 | Qwen3 多卡池、CosyVoice HTTP、EdgeTTS 回退 |
| 音色克隆 | WebUI | 可用 | 参考音频 + 可选参考文本 |
| 管理台 | WebUI | 可用 | 对话、接入 Agent、音色、设置、系统 |
| 延迟指标 | WebUI / state | 可用 | ASR、LLM 首字、首块音频、总耗时 |
| 日志与事件 | WebUI / 日志文件 | 可用 | 轮转日志 + 运行事件 |
| 硬件自动调参 | 启动时 | 可用 | 按显存/内存调整 ASR 设备、分段、预取 |
| MCP 语音输出 | `vas mcp` | 可用 | 只暴露 `tts_speak(text, tone='')`，内部自动切分/流式播放 |
| 选择性朗读 | `VAS_SPEAK_VIA_MCP=1` | 实验 | 文字不自动读，Agent 决定读什么 |
| 语音输入 MCP | — | 已移除 | 麦克风/ASR 归自动模式，不再通过 MCP 暴露 |
| 打断 MCP 播报 | — | 缺失 | 见问题清单 P0-1 |
| 云端 TTS 开关 | — | 缺失 | 本地后端都失败时会回退 EdgeTTS |

---

## 4. 核心用户旅程

### 4.1 首次安装

1. `./scripts/bootstrap.sh` 创建独立 `.venv`，安装 `asr,tts,mcp,dev,cross`；
2. 准备模型（SenseVoice、KWS、Qwen3-TTS worker / CosyVoice）；
3. 复制 `deploy/vas.env.example` 到 `~/.config/vas/vas.env`；
4. `vas doctor` 检查硬件、路径、服务；
5. `./scripts/install-systemd.sh --now` 启动 `vas.service`；
6. 浏览器打开 `http://127.0.0.1:8765` 查看状态。

**当前痛点**：模型路径和依赖较重，缺少一键安装/模型下载向导；对非开发者不友好。

### 4.2 一次对话（自动模式）

```
用户说“小迪” → 唤醒应答 → 活跃窗口 10s
用户说问题 → VAD 判断句末 → ASR → 送入 OpenCode 会话
Agent 流式输出 → 自动模式逐段切分 → TTS 合成 → 播放
播完 → 回到待机（或被打断后继续聆听）
```

**关键体验**

- 首段目标约 10 字，让第一块音频尽快出来；
- 后续段约 15 字，保持语气连贯；
- 预取深度由硬件决定，显存紧张时自动缩小；
- 播报期间持续检测打断词。

### 4.3 打断与退出

- 说“停止 / 别说了 / 闭嘴”等打断词：停止当前播报，留在活跃窗口继续听；
- 说“退出 / 再见 / 结束”：播报“好的，再见”，结束进程；
- 唤醒窗口超时：回到待机，等待下一次唤醒。

**注意**：自动模式和 MCP 模式对“打断”的支持不一致，见 P0-1 / P1-7。

### 4.4 选择性朗读（MCP 模式，实验）

在 `~/.config/vas/vas.env` 中设置：

```bash
VAS_SPEAK_VIA_MCP=1
```

重启 `vas.service` 后：

- `vas auto` 不再自动朗读 LLM 的文字回复；
- 提示词告诉 Agent：需要让用户听到时，调用 MCP 的 `tts_speak`，只传要朗读的中文；
- 代码、路径、日志、长列表留在文字回复里，不进入 TTS。

**适用**：长回答、技术排查、需要边看屏幕边听结论的场景。  
**代价**：Agent 忘记调用 `tts_speak` 时用户听不到任何声音；MCP 播报无法用打断词停止。

### 4.5 管理台

| 页面 | 能做什么 |
| --- | --- |
| 对话 | 看最近对话、延迟、事件 |
| 接入 Agent | 选 OpenCode 会话/Agent，绑定到语音 |
| 音色 | 试听、上传、保存、设默认、删除 |
| 设置 | 提示词、唤醒词、打断词、ASR/TTS、切句参数 |
| 系统 | 预加载、服务健康、硬件、自动调参、日志尾部 |

**当前缺口**：`VAS_SPEAK_VIA_MCP` 和 `mcp_prompt_prefix` 没有 UI 开关，只能改环境变量。

### 4.6 音色克隆

1. WebUI → 音色 → 上传 5–20 秒清晰人声；
2. 填写参考音频对应的文字（可选，但能显著提升克隆效果）；
3. 保存并设为默认；
4. 后台会用新音色重录唤醒应答；
5. 后续 TTS 使用该音色。

**注意**：音色库目前保存在项目目录 `assets/`，升级/重装仓库有覆盖风险，见 P1-10。

---

## 5. 架构与数据流

### 5.1 进程与模块

```
systemd --user
├── vas.service                 # vas auto：麦克风/ASR/KWS/LLM 会话/流式 TTS/WebUI
├── qwen3-tts-worker@0..N       # Qwen3-TTS HTTP worker（每卡一个）
├── cosyvoice-tts.service       # 可选 CosyVoice HTTP
└── OpenCode 服务
    └── MCP voice-assistant     # stdio 或 HTTP，只暴露 tts_speak
```

主要模块：

| 模块 | 职责 |
| --- | --- |
| `vas/cli.py` | 自动模式主循环、命令入口 |
| `vas/pipeline.py` | 流式切段、合成线程、播放线程、打断 |
| `vas/audio/` | 麦克风流、VAD、播放器 |
| `vas/wake/` | sherpa-onnx 唤醒/打断 KWS |
| `vas/asr/` | SenseVoice / Whisper |
| `vas/tts/` | Qwen3 池、CosyVoice、EdgeTTS、回退与熔断 |
| `vas/llm/opencode.py` | OpenCode CLI/API 适配、会话解析、流式取回复 |
| `vas/webui.py` | 管理台与 HTTP API |
| `vas/mcp_server.py` | 最小 MCP 服务（`tts_speak`） |
| `vas/state.py` | 对话记录、指标、事件 |
| `vas/hardware.py` | 硬件探测与自动调参 |
| `vas/runtime.py` | 单实例锁、日志、预加载 |

### 5.2 线程模型

- 主线程：读麦克风、VAD 切句、ASR、发送 LLM、协调播报；
- 合成线程池：按段并行合成，按段号保序；
- 播放线程：逐块起 `pw-play`，块间无缝；
- 打断线程（自动模式）：播放期间持续读麦克风检测打断词；
- MCP 进程：独立进程，`tts_speak` 阻塞播放，不占麦克风。

### 5.3 配置优先级

代码默认值 → `~/.config/vas/vas.env` → 硬件自动调参（只覆盖未显式设置的项）→ `~/.config/vas/config.json`（WebUI 保存）。

### 5.4 观测

- 日志：`vas-auto.log`，默认 5MB × 3 份；
- 对话：`~/.cache/vas/history.jsonl`；
- 指标：ASR / LLM 首字 / 首块音频 / 总耗时，含均值与 P95；
- 健康：`vas health`、`vas doctor`、WebUI 系统页。

---

## 6. 关键设计决策

| 决策 | 理由 | 代价 |
| --- | --- | --- |
| 流式切段 + 多线程 | 不等整段合成，首块音频更快，播放更连续 | 实现复杂，打断/队列需要小心 |
| 多 TTS 后端 + 熔断 | 本地服务挂了还能回退，避免每段都等超时 | 回退到 EdgeTTS 会把文本发到云端 |
| 自动模式默认全读 | 实现简单，用户不用教 Agent 怎么说话 | 长回答、代码、过程文本都会被读 |
| MCP 只留 `tts_speak` | 职责单一，不抢麦克风，不和自动模式冲突 | 失去打断/停止、音色管理等 MCP 能力 |
| 选择性朗读（实验） | 让 Agent 决定什么值得听 | 依赖提示词，Agent 忘记调用就静默 |
| WebUI 只监听 127.0.0.1 | 本地隐私优先 | 不能远程访问，需要 SSH 隧道 |
| 单实例锁 | 避免两个进程抢麦克风 | 需要手动停旧实例，MCP 旧进程也可能残留 |

---

## 7. 当前质量状态

- 测试：`pytest tests/` 共 **103 项通过**（配置、硬件调参、管道、熔断、状态、WebUI、MCP、部署）。
- 当前机器实测（`vas doctor`）：
  - CPU 12 核，内存 59GB（可用 24GB）；
  - 2 × RTX 2080 Ti，自动调参判断“显存偏紧：ASR 留 CPU，缩短分段”；
  - Qwen3-TTS 双 worker 在线，CosyVoice 未启动；EdgeTTS 的 `shutil` 导入已补，回退路径可用（是否允许上云仍需显式配置）；
  - SenseVoice 模型存在，CPU 模式。
- 版本统一：`pyproject.toml`、`vas/__init__.py`、`mcp_server.py` 均为 0.4.0。
- 近期变更：MCP 从 11 个工具缩减为 1 个 `tts_speak`；新增 `VAS_SPEAK_VIA_MCP` 实验模式。最新一轮把 `wait` / `stop` 从工具参数移除，改由 `TtsService` + `StreamingSpeaker` 内部处理切分、并行合成、流式播放和打断；`tone` 为语气预留位。
- 实测补充：新管道按标点自动切段并多 worker 并行合成；94 字实测 26.6 秒连续播完（含首次预热），不再需要 LLM 自己拆段。MCP 配置需把 `timeout` 调到 600000ms（默认 5 秒会误杀长播报）。
- 代码审计补充：打断后 `stop()→finish()` 会让 `wait()` 卡满 120 秒（`vas/pipeline.py:242-259`、`265-294`），这解释了之前“像死了一样”的体感；唤醒回退 `vad_asr` 也没有实现（`vas/cli.py:284-300`）。

---

## 8. 问题与 Bug 自检

> 说明：以下是代码审阅 + 实际运行观察到的问题，按严重度排序。  
> “证据”列给出文件与行号，便于直接定位；“影响”从用户/产品角度描述。

### 8.1 P0：会直接破坏核心体验

| 编号 | 问题 | 证据 | 影响 | 建议 |
| --- | --- | --- | --- | --- |
| P0-1 | MCP 播报无法被语音打断 | `vas/cli.py` 在 `speak_via_mcp` 时跳过打断监控；`vas/mcp_server.py` 的 `TtsService.stop()` 已内部可用，但 `vas auto` 的打断词还接不到 MCP 进程 | 开启选择性朗读后，用户说“停止”不能直接停掉 MCP 播放 | 让应用侧拥有播放权：MCP 调应用 `/api/tts/play` 和 `/api/tts/stop`；或给 MCP 加本地控制端口，由 `vas auto` 的打断线程调用 |
| P0-2 | MCP 模式下基础设施错误静默 | 已修：错误块现在无论是否 MCP 模式都会用本地 `speak()` 播一句提示（`vas/cli.py:413-424`） | OpenCode 超时/报错时，用户能听到“这轮出错了” | 保持；后续可区分“可重试/不可重试” |
| P0-3 | `tts_speak` 播放失败仍返回成功 | 已修：`StreamingSpeaker.wait()` 在本轮没有任何音频块且合成报错时返回 False，`TtsService.speak()` 据此返回 `ok:false`；等待超时会主动 stop 清残留（`vas/mcp_server.py`） | 播放器/声卡异常时，Agent 能知道没播出去，用户也有机会得到重试 | 保持；可再加 `pw-play`/`aplay` 自动回退 |
| P0-4 | MCP 代码更新后旧进程仍生效 | 实际观察到旧 MCP 进程（12:28 启动）仍提供 7 个工具；OpenCode 不会因源文件变化自动重启 stdio MCP | 改完 MCP 以为生效，实际还是旧逻辑；旧进程还可能占资源 | 文档明确“改 MCP 后重启客户端”；增加版本/健康检查；HTTP 模式用服务重启保证确定性 |

### 8.2 P1：高概率影响体验或数据

| 编号 | 问题 | 证据 | 影响 | 建议 |
| --- | --- | --- | --- | --- |
| P1-1 | 长文本单次 `tts_speak` 仍会阻塞 | 已按新设计处理：LLM 只传整段文字，`StreamingSpeaker` 自动按标点切段、多 worker 并行合成；工具阻塞到本轮播完是刻意的（避免边播边录回声） | 长回答不再要求 LLM 手动拆段；若客户端超时太短会误杀长播报 | 保持内部切分；文档明确 MCP `timeout` 配置 |
| P1-2 | MCP 首次合成冷启动 | `vas/mcp_server.py` 不再预加载模型；Qwen3/CosyVoice HTTP 首次请求会等 worker 就绪，Edge 首次调用才加载 CLI | 助手离线时，第一次 `tts_speak` 可能加载模型很久，用户以为没反应 | 提供 `VAS_MCP_WARMUP=1`；或健康检查提前暴露 |
| P1-3 | 选择性朗读提示词只发一次 | `vas/llm/opencode.py:199-207`：`prompt_prefix` 只在进程首条消息发送 | 长会话/换话题后 Agent 可能忘记调 `tts_speak`，导致静默 | 每隔 N 轮补一句提醒，或写进 OpenCode 的 Agent 系统提示词（AGENTS.md） |
| P1-4 | WebUI 无法管理选择性朗读 | `vas/webui.py:381-390` 未暴露 `speak_via_mcp` / `mcp_prompt_prefix` | 用户只能手改 env，改错难发现 | 设置页加开关和提示词编辑；系统页显示当前模式 |
| P1-5 | 打断模型在 MCP 模式仍加载 | `vas/cli.py:201-211` 始终加载 barge KWS；`vas/cli.py:369` 却不使用 | 占内存/启动时间，且让用户误以为可以打断 | MCP 模式下跳过加载，或把它接到真正的停止通道 |
| P1-6 | `max_read` 配置无效 | `vas/pipeline.py:330` 调 `clean_for_speech(seg)` 未传 `cfg.seg.max_read`；默认固定 600 | 用户在 WebUI 改上限不生效；长文本截断行为不可控 | 把 `max_read` 传进 `StreamingSpeaker` 或在 cli 侧清理 |
| P1-7 | “结束”语义冲突 | `vas/cli.py:356` 把“结束”当退出；`vas/config.py:142-143` 又把“结束”当打断词 | 同一句话在不同状态下含义不同；MCP 模式下可能既不停止也不退出 | 明确区分“停止播报”和“结束会话”；停止用“停止/别说了”，退出用“退出/再见” |
| P1-8 | 只显示前 3 个唤醒词 | `vas/cli.py:244` 使用 `wake_words[:3]`；默认有 7 个（`vas/config.py:140-141`） | 用户不知道“小迪”也能唤醒（日志里只显示贾维斯） | 打印全部，或显示“共 N 个，含小迪” |
| P1-9 | 非 MCP 模式会读中间过程文本 | `vas/llm/opencode.py:412-448` 汇总所有 assistant 文本；`vas/cli.py` 逐段 push | Agent 的“让我看一下…”等过程话也会被读，长任务尤其吵 | 只读最终消息，或过滤工具调用前后的进度文本；这也是 MCP 模式要解决的问题 |
| P1-10 | 音色库放在项目目录 | `vas/webui.py:61-62`、`vas/tts/factory.py:23-24`、`vas/mcp_server.py` 都指向 `assets/voices.json` | 升级/重装/`git clean` 可能丢失用户克隆音色 | 迁移到 `~/.config/vas/voices.json` + `~/.local/share/vas/voices/`，启动时兼容迁移旧路径 |
| P1-11 | 云端 TTS 回退无显式同意 | `vas/tts/factory.py:50-52` 自动追加 EdgeTTS；`vas/tts/factory.py:85-87` 无后端时也用 EdgeTTS | 本地 TTS 全挂时，文本会被送到微软云，和“本地优先”承诺冲突 | 增加 `VAS_ALLOW_CLOUD_TTS=0` 默认关闭，或首次回退时明确提示 |
| P1-12 | `StreamingSpeaker.push` 在队列满时阻塞主循环 | `vas/pipeline.py:218` 使用无超时 `put` | 合成后端卡住时，主循环无法读麦克风，打断和唤醒变迟钝 | 用 `put(timeout=...)` 并在超时丢弃/降级，保证主循环不被拖死 |

### 8.3 P2：工程/一致性问题

| 编号 | 问题 | 证据 | 影响 |
| --- | --- | --- | --- |
| P2-1 | 版本号不一致 | 已修：`pyproject.toml`、`vas/__init__.py`、`mcp_server.py` 统一为 0.4.0 | 排障/发布时可直接对齐版本 |
| P2-2 | `vas-mcp.service` 仍带 `--webui` | `deploy/vas-mcp.service:11` 使用 8765，与 `vas.service` 冲突 | 两个服务同时跑时 MCP 的页面起不来，只留一条警告 |
| P2-3 | `AudioPlayer.play_async` 泄漏临时文件 | `vas/audio/player.py:77-94` 注释承认未清理 | 长期运行可能堆积 `/tmp/play-*.wav`（当前主链路未使用） |
| P2-4 | 仅支持 Linux 的假设 | `fcntl`、`/proc/meminfo`、`nvidia-smi`、`pw-play`、`os.uname` | 跨平台不可用；README 未明确系统要求 |
| P2-5 | 缺少 CI / LICENSE / 锁文件 | 仓库根目录 | 回归依赖本地测试；分发和协作成本高 |
| P2-6 | MCP 依赖版本过宽 | `pyproject.toml:26-28` 写 `mcp>=2.0` | `mcp.server.mcpserver` 后续版本可能不兼容 |
| P2-7 | 唤醒词拼音表手工维护 | `vas/wake/kws.py:80-106` 词表外字符只打 stderr | 新唤醒词可能静默失效，用户在 UI 看不到原因 |
| P2-8 | 测试未覆盖新 MCP 模式端到端 | `tests/` 有 MCP 单元测试，但没有 `cmd_auto + speak_via_mcp + tts_speak` 的集成测试 | 回归风险；本次改动靠手工验证 |
| P2-9 | WebUI 无鉴权 | `vas/webui.py:529` 只绑 127.0.0.1 | 本机任意进程可改配置/调用 TTS；本地单用户场景可接受，但需明确边界 |
| P2-10 | 文档与行为细节不一致 | `docs/MCP.md` 说“可与 vas auto 同时运行”，但 `--webui` 端口会冲突；`docs/DEPLOY.md` 未提 MCP 模式 | 新用户按文档操作会踩坑 |

### 8.4 本次修复记录（2026-12-07）

| 问题 | 状态 | 改动 |
| --- | --- | --- |
| EdgeTTS 回退因缺 `shutil` 导入而永久失败 | 已修 | `vas/tts/edge.py` 补 `import shutil`；回退路径可正常合成 |
| 打断后 `stop()→finish()` 让 `wait()` 卡满 120 秒 | 已修 | `vas/pipeline.py` 的 `finish()` 在 `_stop` 置位时直接返回；`vas/cli.py` 被打断时不再调用 `finish()/wait()` |
| 打断后 LLM 轮询可能长时间不返回 | 已修 | `wait_reply_deltas` 增加 `cancel` 回调和 15 秒轮询超时；`_api` 支持按调用设置超时 |
| 唤醒回退 `vad_asr` 只有配置没有实现 | 已修 | `vas/cli.py` 在 KWS 不可用时用 VAD 切句 + ASR + `WakeMatcher` 匹配唤醒词 |
| WebUI 改唤醒词不生效 | 已修 | 启动时对唤醒 KWS 调用 `set_custom_keywords()` |
| 所有 TTS 后端都失败时被记成成功 | 已修 | `StreamingSpeaker` 统计每轮合成错误/播放块数；全失败时 `wait()` 返回 False，`cmd_auto` 记录错误，`vas say` 返回非 0 |
| MCP 模式下错误完全静默 | 已修 | 错误块无论模式都用本地 `speak()` 播提示 |
| `tts_speak` 播放失败仍返回成功 | 已修 | 播放器返回码非 0 时抛错，工具返回 `ok:false` |
| MCP 连续调用之间空等 | 已修（新设计） | `tts_speak` 移除 `wait`/`stop` 参数；`TtsService` 内部用 `StreamingSpeaker` 自动切段、并行合成、连续播放 |
| MCP 旧进程不会自动刷新 | 未修（运维） | 需要重启 OpenCode 客户端或 `opencode reload`；本次改动已验证 reload 后工具签名热更新 |
| 用户语音“停止”无法打断 MCP 播放 | 未修（待设计） | `TtsService.stop()` 已内部可用，但还接不到 `vas auto` 的打断词；需要应用侧控制 MCP 播放 |
| `max_read` 配置无效、分段参数硬编码 | 未修 | 见 P1-6；建议把 `cfg.seg.*` 接进 `StreamingSpeaker` |
| 音色库在项目目录、升级可能丢 | 未修 | 见 P1-10；建议迁移到 `~/.config/vas` 与 `~/.local/share/vas` |
| 云端 EdgeTTS 回退无显式同意 | 未修 | 见 P1-11；建议加 `VAS_ALLOW_CLOUD_TTS` 并默认关闭 |

---

## 9. 产品风险与优先级

### 9.1 现在最该做的（P0）

1. **恢复“可停止”**：无论自动模式还是 MCP 模式，用户说“停止”都应该立刻停；这是语音产品的基本安全感。
2. **错误必须出声**：网络/模型/会话失败时，至少播一句可理解的提示。
3. **播放失败要可见**：`tts_speak` 不能“假成功”。
4. **MCP 生命周期可预期**：改代码/重启后有明确的状态和版本提示。

### 9.2 下一阶段（P1）

- 把选择性朗读做成 WebUI 开关，并显示当前模式；
- 把音色库迁出项目目录，避免升级丢数据；
- 长文本改 POST、分段、超时可配；
- 明确云端 TTS 回退策略（默认关闭或显式提示）；
- 补 MCP 模式集成测试和端到端音频冒烟测试。

### 9.3 长期（P2）

- 一键安装/模型下载向导；
- 更细的“朗读策略”（按段落、按重要度、按长度）；
- 多用户/远程访问的鉴权方案（如果要做）；
- 跨平台音频后端；
- 版本号、CI、发布流程规范化。

---

## 10. 发布验收清单

- [ ] `pytest tests/` 全绿；
- [ ] `vas doctor` 能看清硬件、模型路径、TTS/ASR 服务状态；
- [ ] 自动模式：唤醒 → 提问 → 播报 → 打断 → 回待机；
- [ ] 选择性朗读：开启后文字不自动读，`tts_speak` 能正常出声；
- [ ] 播放失败、会话失败、ASR 空结果都有可感知的反馈；
- [ ] 重启 `vas.service` 后配置和会话仍正确；
- [ ] WebUI 能打开、能保存配置、能试听音色；
- [ ] 日志无持续报错，临时文件无堆积；
- [ ] 文档中的命令和端口与实际一致。

---

## 11. 附：关键文件索引

| 想改什么 | 看哪里 |
| --- | --- |
| 自动模式主循环 | `vas/cli.py` `cmd_auto()` |
| 流式播报/打断 | `vas/pipeline.py` |
| 唤醒/打断词 | `vas/config.py` `WakeConfig`、`vas/wake/kws.py` |
| TTS 后端选择 | `vas/tts/factory.py` |
| OpenCode 会话/提示词 | `vas/llm/opencode.py`、`vas/config.py` `LLMConfig` |
| 管理台/API | `vas/webui.py` |
| MCP 输出 | `vas/mcp_server.py` |
| 状态/指标 | `vas/state.py` |
| 部署 | `deploy/`、`scripts/install-systemd.sh` |
| 专题文档 | `docs/DEPLOY.md`、`docs/MCP.md`、`docs/WEBUI.md`、`docs/PERFORMANCE.md` |
