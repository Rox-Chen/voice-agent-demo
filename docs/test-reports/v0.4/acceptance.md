# WebCall v0.4.0 验收单

验收日期为 2026-12-15。版本分支为 `feat/webcall-v0.4.0`，Git 标签为 `v0.4.0`，对照为公开快照 `ee50785`。结论依据见[配对测试报告](report.md)和[预先写下的门槛](../../superpowers/plans/2026-12-15-webcall-v04.md)。

**允许在近讲、较弱背景人声的场景中显式试用 Focus。保留原默认策略。** 留出集达标，开发集有两例新增漏答。无法确认说话人身份的场景、云服务端到端验收和默认切换均未放行。

## 验收记录

| 检查项 | 要求 | 实测 | 判定 |
| --- | --- | --- | --- |
| 数据隔离 | 目标和混入人声都按来源隔离，留出至少 3 组，5 个场景齐全 | 开发及留出各 4 通，交集 0，均为每场景 4 条 | 通过 |
| 留出总正确数 | 及时唯一答复与正确拒绝之和增加 | 14/20 → 19/20 | 通过 |
| 纯背景误提交 | 严格减少 | 2/4 → 1/4 | 通过，仍有误提交 |
| 漏答、提前、多答 | 留出集不增加 | 两组均为 0/16 | 通过 |
| 干净、轻声 | 分开比较，不退化 | 两种条件均为 4/4 → 4/4 | 通过 |
| 配对端点时延 | 共同答对样本 p90 增量 ≤32 ms | 12 对，936.8 → 892.0 ms | 通过 |
| 处理开销 | 候选每块 p95 <32 ms，实时因子 <1 | 历史集 0.222 ms 和 0.0186，未启用 RNNoise | 通过 |
| 降噪链路 | 本地、云端发送点和各分段路径有 PCM 回归，补偿尾部 | 受控输入、真实 RNNoise、本地双轮复述均验证 | 本地通过 |
| 开发集漏答 | 单独标出风险 | 1/16 → 3/16，重叠和背景延续分别新增 1 例 | 禁止默认切换 |
| 自然多人及真云端 | 独立录音人工标注，完整测量服务商和用户端 | 尚无此证据 | 未验收 |

## 在本机重放

需要 Python 3.11、uv、Node.js 和本地权重。模型下载和测试指令从仓库根目录运行。首次安装可选降噪依赖后，执行命令时继续带上 `--extra denoise`。无 PyTorch 时部分可选用例会跳过。

```sh
uv sync --locked --python 3.11 --extra denoise
sh scripts/download-models.sh
uv run --locked --extra denoise python -m voice_demo --version
uv run --locked --extra denoise python -m unittest discover -s tests
node --test tests/*.test.cjs
uv run --locked --extra denoise python -m voice_demo serve --profile focus --denoise rnnoise --echo-reply
```

1. 在浏览器打开 `http://127.0.0.1:8765/`，确认版本、麦克风授权和本地录音提示。Focus 不应出现声纹注册。再用自动判停的 `audio-turn` 和关闭降噪做对照。
2. 试说两句并等待复述，核对实际文字和时间线。助手还在思考时补充条件，应取消旧回复，只生成一次包含补充的回复。出声后使用明确打断口令，检查上一轮不残留音频。
3. 用远处人声、近讲叠加和尾音后仍有人说话三种条件复测。只播背景时看是否出现 `thinking`。调试台的停顿和 Smart Turn 分数是服务端结果，首包计时来自浏览器，均不等于真实尾音到扬声器出声的时长。
4. 主动分句另需本机 Nemotron、FireRedChat 和百炼语音服务。确认 `segments=1` 可与 RNNoise 同开，不能与 Focus、SkiM 或 pVAD 混用。真实服务会把音频发给外部供应商，本次没有做这一步。

## 新建与复用私有测试集

首次建集才执行第一条。工具拒绝覆盖已有目录，只使用首段助手音频之前的麦克风片段，最多 14 通。目录至少含 8 通合格的独立录音。每次建集后保存命令打印的清单摘要，验收时从之前的冻结记录传入摘要，不在验收时重新生成清单。

```sh
uv run --locked --extra denoise python scripts/build-focus-set.py --calls runs/calls --output runs/focus-frozen
uv run --locked --extra denoise python scripts/evaluate-focus.py runs/focus-frozen/manifest.json --split dev
uv run --locked --extra denoise python scripts/evaluate-focus.py runs/focus-frozen/manifest.json --split holdout --sha256 "$FROZEN_SHA256"
```

本次历史集的 40 条录音已在原机用户的私有目录归档，逐文件复验。复跑归档集时使用相对路径清单 `manifest.json`，摘要为 `e4c70e92686614eff508757786df767081ddb8ef7d2912b916c3d1e607d747aa`。原始冻结清单 `manifest.original.json` 使用临时目录的绝对路径，保留以下摘要备查。两份清单的路径字段不同，音频内容一致。

```text
4f30f78dbef71399fdc531353812332f0c9f0b22c45b9783564a3352c6122fd5
```

将 `--parallel` 或 `--parallel --denoise` 加到评测命令可单独验证候选的并行和降噪变体。评测会核验逐文件 SHA-256、格式、来源分组与边界。留出集未达标返回非零退出码。只有开发集可用于调整策略，已经用于调参的留出集必须改作开发集。

补充合成测试可在有对应中文音色的 macOS 上运行。使用同一份生成结果做所有对照，系统音色版本和合成波形可能变化。

```sh
uv run --locked --extra denoise python scripts/build-focus-set.py --synthetic --output runs/focus-synthetic
uv run --locked --extra denoise python scripts/evaluate-focus.py runs/focus-synthetic/manifest.json --split both --sha256 "$SYNTHETIC_SHA256" --parallel --denoise --references runs/focus-synthetic/references.json
uv run --locked --extra denoise python scripts/benchmark-pipeline.py --models models --repeats 4 --realtime runs/focus-synthetic/case-001.wav runs/focus-synthetic/case-006.wav
```

合成集会同时生成 `references.json`。如有人工参考文本，也可使用同样的 JSON 格式，键为样本编号，值为该正例的参考文本。工具只输出字符数、编辑次数与字符错误率，不输出逐句内容。

最后一条演示如何按 32 ms 节奏比较本机性能。严格复现报告的时延数值还需要完全相同的两份输入 WAV、模型和机器负载。

## 回退与下一轮

- 先在页面选择 `audio-turn` 或原来的 `fusion` 并关闭 RNNoise。要连同并发和会话处理一起回退，可在新的检出目录使用 `ee50785` 的代码及依赖锁，保留原目录与录音。
- 下一轮优先重放新增漏答，分开核对起音未通过、ASR 文本为空和尾音被遮盖。补录同响度对话、电视贴近麦克风、远讲、重叠抢话和连续改口，人工标注目标、听感尾点与逐字文本。
- 对默认切换另行评估真实背景误提交、字符错误率、误打断、云端退化和尾音至首个扬声器渲染帧的 p50/p90/p95。不要根据本次 4 通留出录音推算线上成功率。
