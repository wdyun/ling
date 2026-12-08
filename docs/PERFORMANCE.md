# TTS 推理性能笔记

## 参考机器配置

（性能数据来源，非最低要求；下列数据在 2×RTX 2080 Ti 机器上测得）

- Qwen3-TTS 0.6B，bf16
- 2 × RTX 2080 Ti
- 每个 GPU 一个 worker：
  - `cuda:0` → 5289
  - `cuda:1` → 5290
- 助手侧 `Qwen3Pool` 按段轮询；`StreamingSpeaker` 用 2 个合成线程并发、按段号保序播放
- CosyVoice 服务已停止（当前 dtype 错误，且占约 2.7GB 显存）

## 已做的推理侧优化

1. **缓存 voice clone prompt**
   - 之前每次 `generate_voice_clone(ref_audio=...)` 都重新读音频、重采样、跑说话人/语义编码器；
   - 现在 worker 启动时预编码默认参考音色，并在请求中复用 `voice_clone_prompt`；
   - 参考音频变化时按 `path + mtime + size + ref_text` 失效。

2. **音频缓存**
   - 相同 `text + 音色 + 生成参数` 命中缓存，直接返回 WAV；
   - 实测第二次相同文本约 **1ms**（`X-TTS-Cache: hit`）。
   - 适合问候、确认、报错、常用命令。

3. **双卡并行**
   - 2 个独立 worker 进程，避免单进程串行；
   - 实测两段并发合成墙钟接近单卡的 1.8 倍。

4. **启动预热**
   - worker 启动时加载模型并编码参考音色；
   - 助手启动时调用一次短合成，避免首次请求冷启动。

5. **单 worker 串行锁**
   - 每个 worker 内部 `ThreadingHTTPServer + 模型锁`，健康检查不被合成阻塞；
   - 跨卡并行由多个进程完成，避免同一模型被多线程并发调用。

## 实测数据（2080Ti / bf16）

| 文本 | 合成耗时 | 音频 | 备注 |
|---|---:|---:|---|
| 你好。 | 1.3–3.5s | 0.6–2.3s | 采样长度有波动 |
| 今天天气不错。 | 2.2–3.7s | 1.4–2.3s | |
| 你好，我是语音助手。 | 5–7s | 3–5s | |

RTF 仍大于 1，说明单卡单请求无法稳定追上播放速度；双卡提升的是吞吐，不是单句延迟。

## 已排除的方案

- **fp16**：2080Ti 上加载成功，但合成触发 `CUDA_ERROR_ASSERT`，不可用。
- **`do_sample=False`（贪心）**：会出现异常长音频/重复，实测 17s+，不采用。
- **`non_streaming_mode=True`**：长句音频长度不稳定，默认保持模型原始 `False`。

## 下一步可尝试

1. **`torch.compile` / CUDA Graphs**
   - 包住 `model.generate` 或解码子模块；
   - 需要单独 worker 验证动态 shape、编译时间和显存。
2. **量化**
   - int8/int4 线性层（bitsandbytes / torchao）；
   - 需要确认 Qwen3-TTS 自定义 codec 的兼容性。
3. **批量合成**
   - 把接下来 2 段文本一次送 `generate_voice_clone(text=[t1,t2])`；
   - 提升吞吐，但会增加第二段的等待，需要和双卡调度一起设计。
4. **真正的流式 TTS**
   - Qwen3 库当前不输出流式音频；
   - CosyVoice2/3 `stream=True` 或 FishSpeech 等模型更适合首块低延迟。
5. **硬件**
   - 30/40 系或 A10/A100 具备原生 BF16/FP16 tensor core；
   - 对 AR decode 的延迟改善通常比调参明显。

## 观测方法

```bash
# worker 日志
journalctl --user -u qwen3-tts-worker@0 -f
journalctl --user -u qwen3-tts-worker@1 -f

# 单次请求耗时（含 X-TTS-Cache 头）
curl -s -D - -o /tmp/tts.wav \
  -H 'Content-Type: application/json' \
  -d '{"text":"你好。"}' \
  http://127.0.0.1:5289/tts | grep -i x-tts-cache
```
