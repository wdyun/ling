# 更新日志

## 2026-12-08（晚上）

### 一键启动准备（面向普通机器）
- **新增 `vas setup`**：模型检查 → 自动下载 → 依赖/麦克风/TTS 自检 →
  通话链路逐项报告（`--check` 只检查、`--yes` 免询问、`--smoke` 追加
  TTS 冒烟合成）；新增 `vas/setup.py`（模型清单检查、ModelScope/GitHub
  双源下载、gh-proxy 镜像回落、tar.bz2 解压对齐目录名）
- **OpenCode MCP 自动注册进启动流程**：`vas auto`/`vas setup` 启动时
  检测 OpenCode 配置并幂等注册 voice-assistant 条目（LLM 靠 tts_speak
  出声，没注册就听不到回复）；注册逻辑移入 `vas/mcp_register.py`，
  `scripts/register-opencode-mcp.py` 改为薄封装；配置探测同时认
  `opencode.jsonc` 与 `opencode.json`（此前只认 jsonc，用 json 的
  桌面版机器会被跳过），`vas doctor` 增加 MCP 注册状态
- **`vas auto` 启动自检**：启动时自动补齐缺失的 SenseVoice/KWS 模型
  （交互终端询问、无人值守直接下载，`VAS_SETUP_AUTO=0/1` 可覆盖）；
  麦克风打不开时明确报错退出；通话链路逐项汇报，识别链路不可用
  （无法通话）时报错退出而不是带病运行
- **`vas doctor` 增加模型文件检查**：✓ 就绪 / ✗ 缺失（vas setup 可自动
  下载）/ － 可选未启用
- 下载期间每 15 秒按目标目录体积汇报进度，避免大模型下载「假死」观感

### 测试
- 新增 `tests/test_setup.py`（模型检查/下载编排/GitHub 回落/依赖检查/
  链路自检，全部无真实网络请求）；全量 222 个测试通过

## 2026-12-08（下午）

### 部署与配置
- **开机自启默认关闭**：`install-systemd.sh` 不再 `enable`；控制台设置页
  提供开关（`/api/autostart`，中英双语）
- TTS 后端默认值 `auto` → **`edge`**（任何机器装完即用，不依赖本地模型）；
  用户显式选择优先，auto 仍可通过环境变量使用
- 设置页瘦身：移除 Qwen3 worker 地址/单地址、CosyVoice 地址输入框与
  「TTS 优先级」下拉（改走配置文件/环境变量）
- **OpenCode MCP 自动注册**：`install-systemd.sh` 初始化时自动跑
  `scripts/register-opencode-mcp.py`，把 voice-assistant 条目幂等写入
  `~/.config/opencode/opencode.jsonc`——已存在则跳过；纯文本插入保留注释、
  改前备份、改后校验失败自动还原；`--skip-opencode` 可跳过

### TTS 后端与设备
- 后端下拉去掉「自动」，只剩 Qwen3 / CosyVoice / EdgeTTS，选项动态标注
  **已就绪 / 需下载 xxG**（`/api/tts/models` 实查模型目录）
- **TTS 设备多选**（青色主题卡片，含显卡型号与空闲显存）：勾选 cuda:i
  即使用第 i 个 worker（端口 5289+i），多卡勾选=多卡并行，只勾 CPU
  则跳过本地合成回退 Edge（`vas/tts/factory.py` 过滤，`tts.devices` 配置）
- **傻瓜式模型下载**：变更面板缺模型时给「下载模型」按钮，后台
  ModelScope 下载到服务实际加载路径，带进度（`/api/tts/download`）
- 后端/设备改动即自动保存，下方列出差异 + 下载需求 + **橙色「需重启
  生效」预警**（带重启按钮）；替代此前的居中弹窗方案

### 控制台其他
- 设置页新增**一键重启服务**（`/api/restart`，延迟执行保响应，前端
  轮询 `/healthz` 恢复后自动刷新页面）
- 顶栏运行时长自动进位：s → m → h → d
- 音量门限线换色：讲话门限橙→**绿**、打断门限粉→**橙**（含文案同步）
- 音色页签显隐改为跟随下拉框实时值，修复 3 秒轮询把页签刷回去的问题

### 可观测性
- 唤醒应答播放加日志（`vas/pipeline.py`）：之前 `play_wake_reply`
  失败零痕迹（stderr 丢弃、返回值被忽略），现在记录文件名/耗时/
  退出码/超时/异常，便于排查"唤醒没声"类问题

### 音频资产
- 12 条预录唤醒应答重录并**响度归一**（峰值 -1.3~-1.5 dBFS）；
  新增 `_verify_wav_loudness` 自动增益校验（纯标准库），防止应答太小声

### 测试
- 全量 175 个测试通过

## 2026-12-08

### 品牌
- 项目定名「**灵**」（英文 Ling），控制台标题、品牌区同步更新
- 全新 logo：开口圆环（余韵）+ 内部波浪线（声源，实色）+ 缺口处四角星（灵感），
  teal 青绿色系（浅色 `#14b8a6` / 深色 `#2dd4bf`），35px，深浅色主题自适应

### 唤醒 / 打断
- 唤醒词：贾维斯/小迪 → **小灵 / 灵犀 /灵儿**（配置含拼音备份条目）
- 打断词：小灵 / 灵儿 / 停下
- 修复：KWS 词表为拼音 token，`灵/犀/儿` 不在手写 `pinyin_map` 中导致关键词被跳过，
  已按模型 tokens.txt 校验后补入（`vas/wake/kws.py`）
- 修复：**打断监听改为常驻线程**——旧实现绑定 LLM 轮次生命周期，轮次结束后
  后台朗读期间无人监听打断词；现在只要 MCP 在朗读就持续检测（`vas/cli.py`）
- 新增：**唤醒即停播**——KWS / ASR 回退唤醒命中时先 `request_interrupt()`
  停掉正在播放的语音，再播唤醒应答

### Web 控制台（`vas/webui.py`，单文件、无外部依赖、可离线）
- 全文案中英双语（zh/en），顶栏一键切换，偏好存 `localStorage`（默认中文）
- 「接入 Agent」页签更名「**接入 OpenCode**」（页面仅适配 OpenCode）
- 模型清单从网页移除，落到 `docs/MODELS.md`（中英对照、含国内下载源）
- 监控页：删除「每轮延迟趋势」图；「系统实时」改为 Strata 风格指标卡
  （标签 + 大数字 + 单位 + 副文本 + SVG 迷你曲线）
- 音色页签仅在 TTS 后端为 qwen3（或 auto 且运行时顺序首位为 qwen3）时显示；
  正停在音色页时切走会自动退回监控页
- 默认代码值同步：`WakeConfig` 默认唤醒/打断词更新

### 测试
- 全量 175 个测试通过；`test_all_barge_words_encodable` 随 pinyin_map 修复转绿

## 更早（截至 2026-12-07）

见 README「第一阶段改造已完成」清单：异步播报管道、启动预加载、双卡并行 TTS、
服务熔断、硬件自适应、systemd 部署、管理页面等。