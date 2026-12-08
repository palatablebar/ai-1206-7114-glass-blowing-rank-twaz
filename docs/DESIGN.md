# 热玻璃吹制工坊炉位精排系统设计文档

## 1. 项目定位与核心目标
- **应用领域**：AI/ML - 搜索与推荐（精排重排、多样性配额约束与策略版本调度）
- **工程定位**：面向热玻璃吹制工坊（Hot Glass Studio）的炉位与烤口工位精排引擎，基于 Python 3.11 纯标准库与 SQLite WAL 持久化，衔接上下文解析、在线方差归约、数值稳定校准打分、温区配额打散、清炉半开窗过滤与防篡改排程台账。
- **目标场景**：工坊玻璃艺术创作者（Gaffer）提交坩埚温区、退火窑类型、套料/吹制技法与预约时长请求；排产调度人员对候选热熔炉及烤口工位进行精排推荐、温区均衡调度及策略灰度发布/回滚。

## 2. 系统模块划分与调用入口

| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `gaffer_ctx_prep` | 解析创作者工位请求，清洗温度单位与中英文别名，隔离异常候选记录 | `GafferContextPrepService.prepare` | `src/glass_blowing_rank/gaffer_ctx_prep/service.py` | `tests/test_gaffer_ctx_prep.py` |
| `anneal_welford_norm` | 采用单趟在线 Welford 归约计算炉温稳定性与余温特征统计量并标准化 | `AnnealWelfordNormService.normalize_batch` | `src/glass_blowing_rank/anneal_welford_norm/service.py` | `tests/test_anneal_welford_norm.py` |
| `glory_hole_ranker` | 局部极值平移 LogSumExp 与温度缩放 Softmax 精排及自由能校验 | `POST /api/furnace/rank` / `GloryHoleRankerService.rank` | `src/glass_blowing_rank/glory_hole_ranker/service.py` | `tests/test_glory_hole_ranker.py` |
| `color_zone_div_mix` | 结合最大余额法配额守恒与滑窗反连屏策略打散三类退火温区 | `POST /api/furnace/diversify` / `ColorZoneDivMixService.diversify` | `src/glass_blowing_rank/color_zone_div_mix/service.py` | `tests/test_color_zone_div_mix.py` |
| `skimming_age_rerank` | 严格半开清炉换料窗剔除、余温临期衰减加权及批不变性推理 | `POST /api/furnace/skimming-filter` / `SkimmingAgeRerankService.rerank` | `src/glass_blowing_rank/skimming_age_rerank/service.py` | `tests/test_skimming_age_rerank.py` |
| `furnace_calibration` | 近期验炉记录自校自由能阈值、少见技法校准依据借用与防篡改校准回执签发/核验 | `POST /api/calibration/verifications` / `GET /api/calibration/state` / `POST /api/calibration/receipts/verify` / `FurnaceCalibrationService.adjudicate` | `src/glass_blowing_rank/furnace_calibration/service.py` | `tests/test_furnace_calibration.py` |
| `furnace_policy_vault` | 基于 SQLite WAL 事务乐观锁发布/回滚策略并广播失效下游缓存 | `POST /api/policy/publish` / `POST /api/policy/rollback` | `src/glass_blowing_rank/furnace_policy_vault/service.py` | `tests/test_furnace_policy_vault.py` |
| `glass_rank_log` | SHA-256 哈希链排程凭证台账、全链核验与原子化 JSON 导出 | `GET /api/journal/chain` / `GlassRankLogService.export_chain_atomic` | `src/glass_blowing_rank/glass_rank_log/service.py` | `tests/test_glass_rank_log.py` |
| `furnace_ndcg_eval` | 离线计算 NDCG@k、MRR 与温区覆盖率，显式拆分空正例与全负例桶 | `POST /api/eval/ndcg` / `FurnaceNdcgEvalService.evaluate_dataset` | `src/glass_blowing_rank/furnace_ndcg_eval/service.py` | `tests/test_furnace_ndcg_eval.py` |

## 3. 关键边界条件与防错设计

| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 炉温指标含 `1e5` 大常数偏移或全常数列 | 二阶矩相减出现负方差开方异常或零标准差除零 | Welford 单趟中心化递推并钳位非负方差，将 `eps` 置于 `sqrt(var + eps)` 内部并对全常数列归零 | `src/glass_blowing_rank/anneal_welford_norm/service.py` | `tests/test_anneal_welford_norm.py::TestAnnealWelfordNorm::test_large_constant_offset_matches_decimal_without_negative_variance` |
| 候选池出现 `±500` 极端对数分值 | 直接 `exp(x)` 发生上溢 `OverflowError` 或全负下溢 `0/0` | 先除以温度 `tau` 再扣除最大平移量 `max(s)` 计算 LogSumExp 与 Softmax | `src/glass_blowing_rank/glory_hole_ranker/service.py` | `tests/test_glory_hole_ranker.py::TestGloryHoleRanker::test_extreme_500_logits_match_decimal_reference` |
| 退火温区配额小数舍入尾差 | 各自四舍五入后总席位不等于工坊总炉位 | 使用基于 `Decimal` 精度的最大余额法分配余数并执行总和守恒断言 | `src/glass_blowing_rank/color_zone_div_mix/service.py` | `tests/test_color_zone_div_mix.py::TestColorZoneDivMix::test_largest_remainder_conserves_total_seats` |
| 清炉换料窗边界紧邻预约时段 | 闭区间端点误判导致紧邻时段被重复拦截或漏截 | 统一以严格半开区间 `[start, end)` 判定交集（`a1 < b2 and b1 < a2`）并隔离零长/倒置窗 | `src/glass_blowing_rank/skimming_age_rerank/service.py` | `tests/test_skimming_age_rerank.py::TestSkimmingAgeRerank::test_adjacent_half_open_windows_do_not_overlap` |
| 混长短拼批重排推理 | 补齐填充位污染短请求的均值统计或衰减分数 | 在 `rerank_batch` 维护显式 `valid_mask` 仅对有效槽位独立打分，确保与单条推理偏差 `<1e-6` | `src/glass_blowing_rank/skimming_age_rerank/service.py` | `tests/test_skimming_age_rerank.py::TestSkimmingAgeRerank::test_mixed_length_batch_matches_single_request_invariance` |
| 并发修改策略与下游缓存陈旧 | 后到旧版本号提交覆盖新策略，或下游沿用旧权重缓存 | SQLite WAL `BEGIN IMMEDIATE` 校验 `expected_version == active_version` 并广播失效三大下游缓存 | `src/glass_blowing_rank/furnace_wal_db.py` | `tests/test_furnace_policy_vault.py::TestFurnacePolicyVault::test_stale_version_rejected_and_publish_invalidates_three_caches` |
| 离线评测无相关候选或全零标注 | `idcg == 0` 触发除零错误或分母统计失真 | 显式划分 `EMPTY_RELEVANT_SET`、`ALL_NEGATIVE_BUCKET` 与 `EMPTY_PREDICTIONS` 评估桶 | `src/glass_blowing_rank/furnace_ndcg_eval/service.py` | `tests/test_furnace_ndcg_eval.py::TestFurnaceNdcgEval::test_empty_and_all_negative_buckets_avoid_zero_division` |
| 炉温漂移时的放行收紧 | 一刀切收紧阈值会把能做的少见技法整体挡在门外 | 按近期验炉记录计算漂移收紧系数；直接证据不足时按 炉→技法→温区 优先级借用校准依据并以 `borrow_damping` 阻尼收紧，回退策略基准 | `src/glass_blowing_rank/furnace_calibration/service.py` | `tests/test_furnace_calibration.py::TestFurnaceCalibrationService::test_rare_technique_borrows_furnace_basis_with_damped_tightening` |
| 拒识请求的下游污染 | 高自由能拒识单仍进入候选排序并被台账记为已选炉位 | 精排裁决 `REJECTED_OOD` 时 `ranked_candidates` 置空，协调器跳过台账落账，仅以防篡改校准回执返回裁决依据 | `src/glass_blowing_rank/glory_hole_ranker/service.py`、`src/glass_blowing_rank/glass_coordinator.py` | `tests/test_furnace_calibration.py::TestCalibrationPipelineIntegration::test_rejected_request_skips_ranking_and_journal` |
| 阈值规则更新后的旧回执滥用 | 过期回执仍被拿来确认炉位 | 回执绑定 `(config_hash, rule_version)` 并附内容摘要；规则更新即清空回执注册表，核验旧回执返回 `STALE_RULE_VERSION` / `STALE_CONFIG_HASH` | `src/glass_blowing_rank/furnace_calibration/service.py` | `tests/test_furnace_calibration.py::TestFurnaceCalibrationService::test_rule_update_invalidates_old_receipts_immediately` |
| 同一单同版本重试 | 重复裁决不一致或台账重复记账 | 回执注册表按裁决上下文幂等返回同一回执；台账以 `(request_id, config_hash)` 为幂等键在单事务内查重落账 | `src/glass_blowing_rank/furnace_calibration/service.py`、`src/glass_blowing_rank/furnace_wal_db.py` | `tests/test_furnace_calibration.py::TestCalibrationPipelineIntegration::test_same_request_retry_same_version_no_duplicate_journal` |

## 4. 核心一致性与工程不变式
- **模块有向无环图（DAG）**：各功能子包物理隔离，仅通过公开契约（`contracts.py`）与门面（`service.py`）交互，由顶层 `glass_coordinator.py` 串联全流程。
- **配置指纹驱动缓存失效**：策略每次成功发布或回滚均重新计算 SHA-256 `config_hash` 并同步刷新 `glory_hole_ranker`、`skimming_age_rerank` 与 `glass_rank_log` 绑定视图；协调器同步将 `furnace_calibration` 重绑至新 `(config_hash, rule_version)`，旧校准回执立即失效。
- **排程凭证防篡改与原子落盘**：台账每条记录链接 `prev_hash` 形成 SHA-256 哈希链，导出时通过同目录临时文件写盘、`os.fsync` 刷盘及 `os.replace` 原子切换；落账以 `(request_id, config_hash)` 为幂等键，同事务内查重并固化链尾，同一单同版本重试不重复记账。
- **校准回执可核验且随规则失效**：回执内容寻址（`receipt_id` 派生自内容摘要），核验无状态化——仅依赖活跃 `(config_hash, rule_version)` 与内容摘要重算，服务重启后结论一致。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库实现，离线自足运行，不依赖第三方科学计算或 Web 框架包。
- 面向中小型工坊排炉调度与策略验证，不包含跨数据中心分布式共识或实时 PLC 硬件串口采集驱动。
