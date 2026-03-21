# Fig3 Checkpoint/Resume Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 为 `scripts/reproduce_fig3_baseline.py` 增加 checkpoint 与 resume 能力，使长时间运行可以在 SNR 点级和 batch 级中断恢复。

**Architecture:** 在现有批量扫描逻辑外增加一个持久化状态层。该状态层负责记录已完成 SNR 点结果、当前 SNR 点累计统计和恢复入口；仿真主循环在每个 batch 与每个点结束后调用持久化层刷新磁盘文件。

**Tech Stack:** Python 3, argparse, json, csv, pathlib, pytest

---

### Task 1: 为 checkpoint/resume 写失败测试

**Files:**
- Modify: `tests/test_fig3_baseline.py`
- Test: `tests/test_fig3_baseline.py`

**Step 1: Write the failing test**

新增测试覆盖：

- checkpoint 文件写出
- 已完成结果恢复
- 进行中点的累计状态恢复
- 参数不一致时报错

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_fig3_baseline.py -q`
Expected: FAIL，因为 checkpoint/resume 相关函数和 CLI 逻辑还不存在。

**Step 3: Write minimal implementation**

实现最小的数据结构与恢复入口，让测试能跑到下一步。

**Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_fig3_baseline.py -q`
Expected: 新增测试通过。

### Task 2: 为脚本增加 checkpoint 存取函数

**Files:**
- Modify: `scripts/reproduce_fig3_baseline.py`
- Test: `tests/test_fig3_baseline.py`

**Step 1: Write the failing test**

测试：

- `write_checkpoint()`
- `load_checkpoint()`
- 参数校验函数

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_fig3_baseline.py -q`
Expected: FAIL，提示函数缺失或行为不符。

**Step 3: Write minimal implementation**

新增：

- checkpoint 路径构造
- JSON 写入/读取
- metadata 校验

**Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_fig3_baseline.py -q`
Expected: PASS

### Task 3: 改造单点仿真，使其支持从累计状态继续

**Files:**
- Modify: `scripts/reproduce_fig3_baseline.py`
- Test: `tests/test_fig3_baseline.py`

**Step 1: Write the failing test**

增加测试，验证：

- `simulate_snr_point()` 可以接受初始累计状态
- 继续跑后统计量正确叠加

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_fig3_baseline.py -q`
Expected: FAIL

**Step 3: Write minimal implementation**

将单点仿真拆成：

- 初始化状态
- 追加一个 batch
- 汇总收尾

让恢复场景可复用同一套累计逻辑。

**Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_fig3_baseline.py -q`
Expected: PASS

### Task 4: 改造主扫描循环，支持增量写盘与 resume

**Files:**
- Modify: `scripts/reproduce_fig3_baseline.py`
- Test: `tests/test_fig3_baseline.py`

**Step 1: Write the failing test**

增加测试验证：

- 跳过已完成 SNR 点
- 从未完成点继续
- 每个点完成后刷新主结果文件

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_fig3_baseline.py -q`
Expected: FAIL

**Step 3: Write minimal implementation**

为 CLI 增加：

- `--resume`
- `--resume-dir`
- 可选 `--checkpoint-every-batch`

并把 `run_sweep()` 改成带持久化的版本。

**Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_fig3_baseline.py -q`
Expected: PASS

### Task 5: 回归验证与文档补充

**Files:**
- Modify: `docs/fig3_baseline_notes.md`
- Modify: `scripts/reproduce_fig3_baseline.py`
- Test: `tests/test_fig3_baseline.py`

**Step 1: Run regression verification**

Run: `python -m pytest tests/test_fig3_baseline.py -q`

Run: `python -m py_compile scripts\\reproduce_fig3_baseline.py`

**Step 2: Update docs**

补充 checkpoint/resume 的运行命令和恢复方式。

**Step 3: Re-run verification**

Run: `python -m pytest tests/test_fig3_baseline.py -q`

Run: `python -m py_compile scripts\\reproduce_fig3_baseline.py`

**Step 4: Commit**

```bash
git add docs/plans/2026-03-21-fig3-checkpoint-resume-design.md docs/plans/2026-03-21-fig3-checkpoint-resume.md docs/fig3_baseline_notes.md scripts/reproduce_fig3_baseline.py tests/test_fig3_baseline.py
git commit -m "feat: add checkpoint resume for fig3 baseline runs"
```
