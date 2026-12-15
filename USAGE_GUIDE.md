# Colab Studio 详细使用与调优指南

本文档面向 **Colab 综合控制台（Web 版）** 与 **Colab Studio MCP** 用户，涵盖环境准备、三大模块实操建议及常见报错排查。

---

## 一、首次使用准备

1. **安装 `google-colab-cli`**：
   ```bash
   uv tool install git+https://github.com/googlecolab/google-colab-cli
   ```
2. **完成 Google Colab 登录授权**：
   - 在终端执行 `colab --auth=oauth2 login`，或在 Web 控制台顶部点击 **「登录 Colab 账号」**，打开授权链接登录 Google 账号后粘贴授权码。
   - 若长期未用导致 Token 过期（日志出现 `To authorize colab-cli, visit this URL...`），重新登录一次即可。

---

## 二、模块使用与出片技巧

### 1. 视频生成（Video Studio）
- **GPU 选择**：开源视频模型（`LTX-Video`、`CogVideoX`）需要加载 T5 文本编码器，Colab **T4 仅 12.7 GB 系统内存会触发内核崩溃（Kernel restarting）**，请务必选择 **L4**（53 GB 系统内存）；`Wan2.1-14B` 需 **A100**。
- **单段时长与画质**：单段建议控制在 **3~5 秒**，先用 `480p` 验证动作与运镜，满意后再切 `720p`。
- **提示词写法**：使用**精简纯英文**，把运镜和主体动作放在最前面（如 `LTX-Video` 超过 128 tokens 会截断末尾）。示例见仓库内置蓝图 [demo_cinema_8s_Colab.ipynb](./demo_cinema_8s_Colab.ipynb)。
- **图生视频（I2V）串联**：支持 Step 0 上传首帧/角色图，并可在多段蓝图间自动传递上一段尾帧。若跨场景或切换景别，建议重新指定清晰首帧，避免伪影累积。

### 2. 音频、配音与自动字幕（Audio Studio）
- **声音克隆推荐 `F5-TTS`**：对中英文支持最稳定，参考音频建议 **3~12 秒干净干声**（无 BGM、无混响）。
- **使用 `CosyVoice2-0.5B` 的注意事项**：
  - 必须保证参考文本（`ref_prompt_text`）与参考音频里说的话**逐字一致**；若留空，脚本会自动裁掉前导静音并用 Whisper 中文模式自动转写。
  - 脚本会自动将 Colab 环境的 `transformers` 锁定为 `4.51.3`，避免高版本导致 Qwen2 推理输出乱码。
- **GPU 选择**：音频任务用 **T4** 即可流畅运行，且高峰期比 L4 更容易分配到算力。

### 3. 3D 资产生成（3D Asset Studio）
- **多视角融合（`Hunyuan3D-2mv`）**：至少上传 **正面图 (`front`)**，搭配左/右/背面图可显著减少背面结构畸变。
- **贴图生成（`enable_texture=True`）**：
  - Stage 1 生成几何白模后会主动释放显存，再在 Stage 2 加载 `Hunyuan3DPaintPipeline` 烘焙高清贴图并导出内嵌贴图的 `.glb`。
  - 首次运行会自动编译 `custom_rasterizer` 和 `differentiable_renderer` 并下载约 15 GB 贴图权重，耗时较长属正常现象。
  - 若只需快速预览几何造型，可取消勾选 **「生成高清贴图」**，仅输出白模。

---

## 三、常见报错与自动处理机制

| 现象 / 报错信息 | 原因说明 | 处理方式 |
| :--- | :--- | :--- |
| `HTTP 503` / `Allocation refused` | Colab 当前时段该型号 GPU 暂时无余量 | 控制台已内置**自动排队**：每 `30s` 自动重试一次（最多 20 次），可随时点「停止并释放 VM」取消 |
| `Kernel restarting before the code finished` | 系统内存 OOM（常见于用 T4 跑 `LTX-Video`） | 切换为 **L4** 或 **A100** 后重试 |
| `RuntimeError: Connection was lost.` | Colab WebSocket 长连接瞬断 | 控制台会自动在同一台 VM 上重试执行（最多 3 次） |
| `Session '...' appears to be lost (404/401)` | 刚创建的 VM 代理尚未就绪或网络握手被重置 | 检查当前网络/代理稳定性，重新点击开始即可 |
| `To authorize colab-cli, visit this URL...` | OAuth2 授权过期 | 重新执行 `colab --auth=oauth2 login` 或在 Web 面板顶部重新登录 |
