# WebCall 中文语音 Agent

在 Mac 上用浏览器和语音助手连续对话。浏览器负责采集麦克风、播放回复，Python 服务负责流式识别、判断用户何时说完、生成回复和合成语音。可以先用本机复述模式检查音频，再接入本地 Ollama 或阿里云百炼。

本仓库按单个代码快照整理。模型权重、密钥、真实通话数据和历史评估报告需在本地单独管理。当前试用路径支持口令打断和可选的主讲人分句。多人重叠时仍可能把背景播报认作用户，也可能漏掉自然改口。SoulX 与 MLX 用于离线评测，默认通话路径未启用。

| 版本信息 | 当前快照 |
| --- | --- |
| 来源 | 原项目提交 `d3caaa7a0fea875428c5c4d3aefaccfec159e440`。仓库只导入该次提交的源码、配置、测试及其引用的工具。 |
| 通话版本 | 录音元数据标记为 `v0.3.0-alpha.34`。 |
| Python 包 | `pyproject.toml` 仍标记为 `0.2.1`。反馈问题时请一并提供当前仓库的 `git rev-parse --short HEAD`、运行模式和系统版本。 |

## 先跑通本机复述

建议使用 Apple Silicon Mac、Chrome、Python 3.11、uv 和 macOS 普通话系统音色。项目声明支持 Python 3.11 和 3.12。首次安装需要联网。已经下载仓库的用户可以直接进入项目根目录，从 `uv sync` 开始。

```sh
git clone https://github.com/Rox-Chen/voice-agent-demo.git
cd voice-agent-demo
uv sync --locked --python 3.11
sh scripts/download-models.sh
uv run --locked python -m voice_demo serve --echo-reply --tts-engine say
```

> 试用前请留意，服务默认在 `runs/calls/` 下保存通话记录。请先使用自己的测试语音，取得其他参与者同意后再录制多人对话。请勿将原始录音、转写或带密钥的日志贴到公开 Issue 中。

在 Chrome 打开 [本机通话页](http://127.0.0.1:8765/)，允许麦克风，点击开始通话。说“明天下午三点开会”，停顿并等候复述，然后再说一句。能连续听到两次复述，说明采集、识别、判停和系统语音合成都已连通。复述模式无需启动 Ollama。按 Ctrl+C 停止服务后再切换模式。

基础模型包括 Silero VAD、Smart Turn v3.2 和中文 Zipformer 流式识别模型。默认从 `models/` 加载。使用现有模型目录时，将 `--models /path/to/models` 放在 `serve` 或 `replay` 前面。

## 接入对话模型

### 本地 Ollama

先启动 Ollama，再下载或指定本机模型。默认使用 `qwen2.5:1.5b`。

```sh
ollama pull qwen2.5:1.5b
uv run --locked python -m voice_demo serve --provider ollama --ollama-model qwen2.5:1.5b
```

如已安装相互兼容的 Swift 编译器和 macOS SDK，可运行 `sh scripts/build-native-tts.sh` 构建常驻语音合成程序。默认的 `--tts-engine auto` 会检测它。遇到 AVFoundation 模块构建失败时，先用 `--tts-engine say` 继续测试。

### 阿里云百炼

百炼模式会把语音和对话内容发送到配置的云服务，并可能产生调用费用。请通过本机密钥管理工具在当前终端设置环境变量 `DASHSCOPE_API_KEY`，使用北京地域可用的密钥，按需设置 `DASHSCOPE_WORKSPACE_ID`。请勿把密钥写进仓库。下面的命令会下载 FireRedChat 中文语义判停模型并启动服务。

```sh
sh scripts/download-models.sh --fusion
DASHSCOPE_API_KEY="${DASHSCOPE_API_KEY:?请先配置百炼密钥}" \
  uv run --locked --extra fusion python -m voice_demo serve --provider bailian --bailian-chat-model qwen-flash
```

停止服务后可执行 `unset DASHSCOPE_API_KEY`。云端模型以当前账号开通的服务为准，可通过 `--bailian-chat-model`、`--bailian-asr-model`、`--bailian-tts-model` 和 `--bailian-tts-voice` 调整。

## 判停和打断

| 入口 | 适用场景与前提 |
| --- | --- |
| 默认通话页 `/` | 基础模式使用声学判停。FireRedChat 成功加载后默认使用融合判停。用 `--profile audio-turn` 可明确指定声学路径。 |
| 主讲人分句 `/?segments=1` | 实验入口。需要百炼 Fun-ASR、FireRedChat、本地 Nemotron 说话人模型和兼容的 PyTorch、Transformers 环境。启动时另加 `--speaker-segments-model /path/to/nemotron`。当前锁文件未包含这套实验环境。 |
| 播放中打断 | 浏览器启用回声消除、服务端打断检测有效时，在助手播报中说“等一下”再接着纠正。持续播报、助手回声和未使用口令的改口需要单独测试。 |

主动分句默认寻找持续背景中新增的主讲人。安静的单人对话请使用普通通话页。需要在分句页面手动发言时，依次点击“开始手动说话”“检查转写”和“确认发送”，单次发言控制在 12 秒内。

每个麦克风包为 16 kHz 单声道 PCM16、512 个采样点，即 32 ms。声学分段、整轮提交、浏览器收到首段音频是三个不同事件。排查抢话时先核对用户尾音和提交时刻，排查回复慢时再核对识别收尾、模型生成、合成和下行。

## 回放与测试

准备一段 16 kHz、单声道、16 位 PCM WAV。以下例子用自备录音做本地判停回放，输出包括动作、采样点和转写。

```sh
uv run --locked python -m voice_demo replay /path/to/sample.wav --profile audio-turn
uv run --locked python -m voice_demo serve --help
```

用基础环境运行 Python 回归。前端测试另需支持 `node --test` 的 Node.js。未安装 PyTorch 时，SoulX 的 LoRA 权重合并测试会跳过。完整的离线实验还需要自备模型、数据和实验脚本。

```sh
uv run --locked python -m unittest discover -s tests
node --test tests/*.test.cjs
```

| 目录 | 用途 |
| --- | --- |
| `src/voice_demo/web/` | 浏览器收音、通话控制与播放 |
| `src/voice_demo/__main__.py`、`server.py` | 启动参数、模型装配、WebSocket 会话与回复生命周期 |
| `src/voice_demo/turn.py`、`speaker_segments.py` | 声学与语义判停、口令打断、主讲人分句 |
| `src/voice_demo/bailian.py`、`reply.py` | 云端识别与生成、本地回复和语音合成 |
| `scripts/`、`tests/` | 模型准备、离线回放、计分及回归用例 |
| `docs/test-reports/tools/` | 回放与人工标注工具，部分自动化用例会加载这里的代码 |

## 录音与故障排查

默认通话记录保存在 `runs/calls/`，可用 `--recordings-dir` 更换目录。录音、转写、事件日志、模型和本机密钥应留在本地。结束一通后可用 `uv run --locked python -m voice_demo analyze-call /path/to/call-directory` 查看统计。

- **启动报模型文件缺失**　检查当前目录、基础模型下载结果和 `--models` 路径。即使选用百炼，也需要本地基础模型。
- **依赖检查提示缺少 `sherpa-onnx-core`**　当前 macOS ARM64 的 `sherpa-onnx==1.12.40` 安装包声明了同版本的 core 依赖，原锁文件未列入它。当前代码在 macOS 上会预加载指定版本的 ONNX Runtime。可先通过上面的 WAV 回放验证能否实际识别。
- **浏览器听不到声音**　先检查 Chrome 的麦克风授权、输入输出设备和 macOS 普通话音色，然后用复述模式重试。
- **普通通话正常但分句不可用**　检查 Fun-ASR、FireRedChat 和 Nemotron 是否全部加载。可用 `--speaker-segments-device cpu` 排查 Metal 设备兼容问题。
- **多人场景误触发**　保留同一通的原始采样时间、主讲人标注和提交事件，单独统计背景误提交、抢话、漏答与打断，避免仅凭成功轮的速度判断效果。

## 第三方代码

`src/voice_demo/vendor/` 保留了 Whisper 特征提取代码的来源说明、[Pipecat 许可](src/voice_demo/vendor/pipecat-LICENSE)及 [Apache 2.0 许可](src/voice_demo/vendor/Apache-2.0.txt)。本快照未附项目级许可证。
