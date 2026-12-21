# 预测质量判官与标注调度 Implementation Plan

> **For agentic workers:** 按任务顺序执行，每个任务先写测试再写实现。Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 量出“新模态要先标多少张才能定门槛”，把稳定性分数（B0）接进平台并落库，用一次 60 张真人计时研究量出 B0 筛选省下的时间与漏网率，写成第三份评测报告。大模型判官（实验二）不在本计划内，另起计划。

**Architecture:** 稳定性分数只能在解码时从 logits 算出，所以 B0 由推理服务在出掩膜时一并返回，worker 把它写进新表 `prediction_judgements`。门槛与模态有关，存在项目上。标注页只记录打开时间，不显示任何判官信息。离线实验读已有的 `confidence.jsonl` 和 benchmark json。

**Tech Stack:** 沿用平台：FastAPI、SQLAlchemy、Alembic、PostgreSQL 16、Redis 7、RQ、numpy、Pillow。

**Spec:** `docs/superpowers/specs/2026-12-18-prediction-quality-judge-design.md`

## Global Constraints

- 在新分支 `feat/quality-judge` 上做，起点是 `b9baf42`。同一工作区还有其他会话，开工前确认它们空闲。
- 不合格的定义统一为“预测相对金标准 Dice < 0.80”，风险上限 5%。复用 `analyze_confidence.py` 里的 `FAIL`、`TARGET_RISK`、`is_calibration`、`pick_threshold`、`route`，不另写一份。
- 定门槛半边与测试半边按 `is_calibration`（文件名 crc32 奇偶）划分。计时研究只从测试半边抽图。
- 判官名固定为 `b0-stability`，版本字符串为 `sam-stability-offset1`。
- 旧判断不覆盖：同一预测重判时新增一行。
- 判官失败或缺分数时不阻塞流程：任务照常进入 `predicted`，不写判断行。
- 标注页与项目列表之外的界面不改。标注页不显示分数、门槛、策略归属和 Dice。
- 业务测试用假的推理客户端，不加载权重。
- 所有随机种子固定为 `20261221`，写进脚本默认值。
- `platform/data/` 不提交。

## File Structure

- `platform/eval/calibration_size.py`：实验三（新）。
- `platform/infer/segment.py`：`segment_image` 改用 `decode_with_scores`，结果带 `stability`。
- `platform/infer/main.py`：`/v1/infer` 响应加 `stability`。
- `platform/worker/jobs.py`：`InferResponse` 加可空的 `stability`，`_infer` 写判断行。
- `platform/app/models.py`：新模型 `PredictionJudgement`；`Project.judge_threshold`；`Annotation.opened_at`。
- `platform/alembic/versions/002_quality_judge.py`：上述三处的迁移。
- `platform/app/schemas.py`、`routers/projects.py`、`routers/tasks.py`：项目可带门槛，任务列表带最新判断并可按分数排序，标注请求可带 `opened_at`。
- `platform/app/static/index.html`：任务列表显示低分标记与排序；标注页提交时带打开时间。
- `platform/eval/build_timing_batch.py`：计时批次抽样与上传（新）。
- `platform/eval/summarize_timing.py`：计时汇总（新）。
- `platform/tests/`：每个任务对应的测试。
- `docs/3_评测报告_质量判官与标注调度.md`：报告。

---

### Task 1：实验三，新模态的定标成本

**Files:** 新建 `platform/eval/calibration_size.py`、`platform/tests/test_calibration_size.py`

- [ ] 写测试：构造一份合成的 confidence 行（分数与 Dice 正相关、带少量噪声），断言 `sample_thresholds(rows, n=50, repeats=20, seed=...)` 返回 20 个门槛；断言同一种子两次结果相同；断言当 N 大于定门槛半边的图数时报错。
- [ ] 实现：读 `confidence.jsonl`，只用 `stability`。对每个数据集、每个框范围（全部 12 种框 / 只看紧贴框），对 N ∈ {10, 20, 50, 100, 200}，从定门槛半边按**图**随机抽 N 张（一张图的 12 种框一起进出），用 `pick_threshold` 定门槛，在完整测试半边上用 `route` 算结果。每个 N 重复 20 次。
- [ ] 输出每个 (数据集, 框范围, N)：门槛的中位数与范围、测试半边自动通过比例的中位数、通过中不合格比例的中位数、**20 次里风险超过 5% 的次数**、20 次里定不出门槛的次数。写 markdown 表到 `docs/calibration_size_table.md`，原始行写到 `platform/data/benchmarks/calibration_size.jsonl`。
- [ ] 本机跑一次，把表贴进任务记录。只看紧贴框时 BUSI 坏图只有约 2%，预期大量“定不出门槛”或结果没有信息量，如实保留，不删行。

### Task 2：推理服务返回稳定性分数

**Files:** `platform/infer/segment.py`、`platform/infer/main.py`、`platform/tests/test_infer_service.py`

- [ ] 写测试：替换掉真实解码，让 `segment_image` 拿到一个已知的 `DecodeResult`，断言返回的 `InferResult` 带该 `stability`，写出的掩膜不变；断言 `/v1/infer` 响应里有 `stability` 字段。
- [ ] 实现：`InferResult` 加 `stability: float | None`。`segment_image` 走编码加 `decode_with_scores`，不再走 `predict_mask`。掩膜输出逻辑不变。
- [ ] 跑已有的 `test_infer_service.py` 与 `test_confidence.py`，确认掩膜结果与旧路径一致。

### Task 3：表结构

**Files:** `platform/app/models.py`、新建 `platform/alembic/versions/002_quality_judge.py`、`platform/tests/test_models.py`

- [ ] 写测试：建一条预测并挂两条判断，断言两条都在；断言 `Project.judge_threshold` 与 `Annotation.opened_at` 可空。
- [ ] 实现 `PredictionJudgement`：`id`、`prediction_id`（外键）、`judge_name`、`judge_version`、`score`（Float）、`auto_accept_suggested`（Boolean，可空：项目没设门槛时为空）、`latency_ms`（可空）、`created_at`。
- [ ] `Project` 加 `judge_threshold: Float | None`；`Annotation` 加 `opened_at: DateTime(timezone=True) | None`。
- [ ] 迁移 `002`：一张新表，两列新列，全部可空，不回填。`alembic upgrade head` 在本机 Compose 库上跑通，再 `downgrade -1` 跑通。

### Task 4：worker 写判断

**Files:** `platform/worker/jobs.py`、`platform/tests/test_infer_jobs.py`

- [ ] 写测试：假推理客户端返回 `stability=0.91`，项目门槛 0.898，断言生成一条判断，`score=0.91`、`auto_accept_suggested=True`；门槛为空时 `auto_accept_suggested` 为空；客户端返回 `stability=None` 时不写判断、任务仍是 `predicted`。
- [ ] 实现：`InferResponse` 加 `stability: float | None = None`；`HttpInferClient` 用 `body.get("stability")` 读。`_infer` 在预测落库后写判断行。`job.result` 不加分数，避免标注页拿到。

### Task 5：API

**Files:** `platform/app/schemas.py`、`routers/projects.py`、`routers/tasks.py`、`platform/tests/test_projects.py`、`test_annotations.py`

- [ ] 写测试：建项目时可带 `judge_threshold`；`GET /api/projects/{id}/tasks` 每个任务带 `judge_score` 和 `judge_flag`（分数低于门槛为真；无门槛或无分数为空）；`?sort=judge` 时按分数升序排、无分数的排最后；`GET /api/tasks/{id}` **不**带分数；标注请求带 `opened_at` 时落库，不带时为空，`opened_at` 晚于服务端当前时间时拒绝。
- [ ] 实现上述字段与排序。最新判断取该任务最新一条预测的最新一条 `b0-stability` 判断。

### Task 6：界面

**Files:** `platform/app/static/index.html`

- [ ] 项目页任务列表：加“按风险排序”开关，`judge_flag` 为真的行显示一个“建议复核”标记。
- [ ] 标注页：载入任务时记下打开时间，提交标注时作为 `opened_at` 发出。页面上不出现分数、门槛、标记。
- [ ] 用浏览器预览实测：建项目、传两张图、画框、推理、确认列表上标记与排序正常、标注页上没有分数，截图留档。

### Task 7：计时批次

**Files:** 新建 `platform/eval/build_timing_batch.py`、`platform/tests/test_timing_batch.py`

- [ ] 写测试：给一份假的图像清单，断言抽出 40 张内镜、20 张超声，全部来自测试半边，种子固定时结果稳定，超声不抽无病灶的 133 张。
- [ ] 实现：抽样后通过业务 API 建两个项目（每个模态一个，门槛分别用 `confidence_routing_table.md` 里全部 12 种框那一行的 0.898 和 0.859），上传图片，写一份批次清单 `platform/data/benchmarks/timing_batch.json`（任务 id、数据集、文件名、金标准路径）。清单只给汇总脚本用，不在界面上出现。
- [ ] 本机跑一次，确认两个项目各有正确张数的 `pending` 任务。

### Task 8：标注员下场（人工步骤）

- [ ] 作者在平台上逐张画框、提交推理，再逐张复核：接受或笔刷修改。画框时按自己真实习惯画，不刻意贴紧。
- [ ] 一次完成。中途离开超过 10 分钟的那张会在汇总时剔除。

### Task 9：计时汇总

**Files:** 新建 `platform/eval/summarize_timing.py`、`platform/tests/test_summarize_timing.py`

- [ ] 写测试：构造三张图的假记录（含一张超过 10 分钟），断言该张被剔除且分母变为 2；断言 S1 总耗时是全部有效图之和，S2 只算 `auto_accept_suggested` 不为真的那些；断言漏网率只数“被 S2 自动通过且金标准 Dice < 0.80”的图。
- [ ] 实现：从库里读这两个项目的任务、最新预测、最新判断、最新标注；耗时 = `created_at − opened_at`；用金标准算预测 Dice 与人工 Dice。输出每个模态和合计的：S1 与 S2 的人看张数、总耗时、中位耗时、漏网率、批次最终中位 Dice、剔除张数。另报一个参照：这 60 张里按金标准算的真实坏图比例。
- [ ] 结果表上方固定写“逐张实测、按策略汇总；n=1；标注员即实验设计者”。

### Task 10：报告

**Files:** 新建 `docs/3_评测报告_质量判官与标注调度.md`

- [ ] 写明：0.80 阈值与父设计启用门槛的区别（原样用设计里那段）；B0 的结果引用 `b9baf42`，注明由另一个会话提交、本人复核；实验三的表与一句话结论；计时研究的诚实边界、结果表和一句话权衡；对父设计启用门槛假设的修改意见。
- [ ] 只写跑出来的数字。实验二没做就写“未做”。

---

## Review Focus

- `segment_image` 改走 `decode_with_scores` 后，掩膜与旧路径逐像素一致。
- 判官缺分数、项目缺门槛、旧数据没有判断行，三种情况都不让任务卡住或报错。
- `GET /api/tasks/{id}` 和 `job.result` 里都拿不到分数，保证计时研究的盲法。
- 实验三按图抽样，不按框行抽样，否则同一张图的 12 种框会同时出现在定门槛的样本里。
- 计时汇总里剔除的图从 S1 和 S2 一并剔除。
