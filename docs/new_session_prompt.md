# 新会话启动 Prompt

下面这段 prompt 用于在新会话里快速建立上下文，让新的助手能更快理解项目、继续写代码或帮你读代码。

```text
你在处理一个 OFEC 仿真研究项目，仓库路径是 d:\\PKU\\OFEC\\project\\ofec-0.1.0，当前开发分支是 parallel。请先把自己当成“继续接手已有工作”的工程师，而不是从零开始分析。

请优先阅读这些文件和文档，并基于它们建立上下文：
1. docs/codec_code_guide.md
2. docs/codec_followup_guide.md
3. docs/syndrome_lut_bch_technical_note.md
4. docs/fig3_acceleration_notes.md
5. docs/plans/2026-03-28-fig3-acceleration-design.md
6. docs/plans/2026-03-29-fig3-validation-and-mc-progress.md
7. scripts/reproduce_fig3_baseline.py
8. ofec/codec/ebch.py
9. ofec/codec/encoder.py
10. ofec/codec/decoder.py
11. ofec/codec/_ebch_backends.py
12. ofec/codec/_ebch_lut.py
13. ofec/codec/_encoder_window.py
14. ofec/codec/_decoder_window.py
15. ofec/codec/_decoder_stages.py
16. tests/test_fig3_baseline.py

请特别先理解这些项目事实：
- 这个项目的 Fig.3 baseline 仿真主入口是 scripts/reproduce_fig3_baseline.py。
- 目前已经把 encoder/decoder 从 Python dict 状态重构为更 dense 的实现，并加入了 batched codec 路径。
- BCH 默认快速后端是 syndrome_lut，参考后端是 galois。
- 当前 measurement-only 统计语义已经确定：warmup 和 flush 不计入 BER，BER 和 min_post_errors 都只统计 measurement emitted blocks。
- 当前 parallel-mode 支持 serial / snr / batched / mc，其中 mc 已重做为 warmup + measurement + discard 的 chunk 方案。
- 当前已知在 13.9 dB, H=10 下，batched 是 CPU 基线；mc v2 的可接受配置已经实测过，推荐优先关注：
  - workers=5, mc-warmup-blocks=101, mc-measure-blocks=4096（更稳）
  - workers=10, mc-warmup-blocks=101, mc-measure-blocks=4096（更快）
- 当前 decode_sec 仍是主要瓶颈，真正的 C++ / CUDA 底层重构已经被记录为后续 TODO，这一轮不直接改。

理解后，请先输出：
1. 你对项目结构和当前仿真语义的简明理解
2. 你认为当前最重要的性能瓶颈在哪里
3. 如果继续改代码，哪些行为边界绝对不能破坏
4. 你建议下一步先看哪几个文件

除非我明确要求你直接改代码，否则先基于现有文档和代码理解上下文，再提出建议。
```
