# Glass Blowing Rank 规格与数学契约 (`SPEC.md`)

## 1. 数据结构与字段契约

### 1.1 `GafferRequest`（工位请求契约）
- `request_id: str`：非空请求唯一标识。
- `gaffer_name: str`：玻璃艺术创作者姓名。
- `crucible_temp_min_c / crucible_temp_max_c: float`：坩埚工作温度闭区间（单位 `°C`，物理有效范围 `[400.0, 1800.0]`；支持 `"1,185℃"` 等单位后缀清洗，若上下界反置则自动交换并置位 `swapped_temp_bounds=True`）。
- `required_kiln_type: str`：规范退火窑温区枚举，取值为 `borosilicate_high`（硼硅高温）、`soda_lime_mid`（钠钙中温）、`lead_crystal_low`（铅晶低温）。
- `technique: str`：规范吹制技法枚举，取值为 `cased_overlay`（套料）、`free_blown`（自由吹制）、`mold_blown`（模吹）、`cane_pulling`（拉丝）。
- `duration_minutes: int`：正整数预约时长（分钟，`> 0`）。
- `slot_start_min / slot_end_min: int`：工位预约时间区间，遵循半开约定 `[slot_start_min, slot_end_min)`，满足 `slot_end_min > slot_start_min`。

### 1.2 `SkimmingWindow`（清炉换料维护窗契约）
- 有效维护窗采用严格半开区间 `[start_min, end_min)`，满足 `end_min > start_min`。
- 退化区间分类：
  - `end_min == start_min` → 隔离为 `ZERO_LENGTH_WINDOW`。
  - `end_min < start_min` → 隔离为 `INVERTED_WINDOW`。
- 区间重叠充要条件：`a_start < b_end and b_start < a_end`。紧邻区间 `[480, 540)` 与 `[540, 630)` 判定为无交集。

## 2. 核心数学公式与数值容限

### 2.1 Welford 单趟在线归约（`anneal_welford_norm`）
对观测序列 \(x_1, \dots, x_n\) 初始化 \(n=0, \mu_0=0, M_{2,0}=0\)，每步更新：
\[
\delta_k = x_k - \mu_{k-1},\quad
\mu_k = \mu_{k-1} + \frac{\delta_k}{k},\quad
M_{2,k} = M_{2,k-1} + \delta_k (x_k - \mu_k)
\]
总体方差与稳健标准差定义为：
\[
\sigma^2 = \max\!\left(0,\ \frac{M_{2,n}}{n}\right),\qquad
\sigma_{\text{stab}} = \sqrt{\sigma^2 + \varepsilon}\quad (\varepsilon = 10^{-8})
\]
当特征列最大最小值相等或 \(\sigma^2 \le 10^{-18}\) 时标记 `is_constant = True` 并直接输出标准化值 `0.0`。相对 60 位 `Decimal` Oracle 参考值误差要求 `< 1e-6`。

### 2.2 平移 LogSumExp 与温度缩放 Softmax（`glory_hole_ranker`）
给定原始实用度对数分值 \(z_i\) 与温度参数 \(\tau > 0\)，令 \(s_i = z_i / \tau\)，\(m = \max_j s_j\)：
\[
\text{LSE}(z, \tau) = m + \ln\left(\sum_j \exp(s_j - m)\right),\qquad
p_i = \frac{\exp(s_i - m)}{\sum_j \exp(s_j - m)}
\]
Helmholtz 自由能定义为 \(E = -\tau \cdot \text{LSE}(z, \tau)\)。当 \(E > \text{ood\_energy\_threshold}\) 时标记 `ood_rejected = True`。在 `±500` 量级输入下相对 60 位 `Decimal` 参考值最大绝对误差 `< 1e-6`。

### 2.3 最大余额法配额守恒（`color_zone_div_mix`）
给定总席位 \(S\) 与各温区权重 \(w_z \ge 0\)（受限于供给上限 \(c_z\)），有效总席位 \(S_{\text{eff}} = \min(S, \sum_z c_z)\)。按高精度十进制份额 \(q_z = S_{\text{eff}} \cdot \frac{w_z}{\sum_u w_u}\) 取下界 \(\lfloor q_z \rfloor\)，并将剩余差额按小数余数 \(r_z = q_z - \lfloor q_z \rfloor\) 降序逐一补足，严格保证：
\[
\sum_z \text{quota}_z = S_{\text{eff}}
\]

### 2.4 余温临期衰减加权与批不变性（`skimming_age_rerank`）
令静置时长 \(\Delta t = \max(0, t_{\text{ref}} - t_{\text{charge}})\)，余温衰减因子 \(d = \exp(-\lambda \Delta t)\)。对非负基础分 \(b\)：
\[
s_{\text{final}} = b \cdot \big(\alpha + (1 - \alpha) d\big)
\]
若距离下一次清炉余量低于 `min_skim_buffer_min`，扣减缓冲惩罚项。混长短请求拼批时通过并行布尔 `valid_mask` 严密隔离填充哨兵位，保证同一样本在 `batch=1` 与混长拼批中 `final_score` 最大绝对偏差 `< 1e-6`。

### 2.5 离线评估与空桶防护（`furnace_ndcg_eval`）
- `DCG@k`：\(\sum_{i=1}^{\min(k,|P|)} \frac{2^{\max(0, r_i)} - 1}{\log_2(i + 1)}\)。
- 分桶规则：
  - `EMPTY_RELEVANT_SET`：`ground_truth` 为空字典，不计入 `NDCG/MRR` 均值分母。
  - `ALL_NEGATIVE_BUCKET`：`ground_truth` 非空但所有相关度 `<= 0`（`IDCG == 0`），显式归桶且不计入 `NDCG/MRR` 均值分母。
  - `EMPTY_PREDICTIONS`：存在正例真值但预测列表为空，记 `NDCG = 0.0, MRR = 0.0` 并计入有效查询分母。
  - `EVALUATED`：存在正例真值且预测非空。

## 3. 退化与异常原因码

| 状态 / 原因码 | 所属模块 | 触发条件 |
|---|---|---|
| `MISSING_IDENTIFIER` | `gaffer_ctx_prep` | 候选 `slot_id` 或 `furnace_id` 为空 |
| `UNKNOWN_ZONE` | `gaffer_ctx_prep` | 退火温区不在三类规范枚举与别名表中 |
| `UNSUPPORTED_TECHNIQUE` | `gaffer_ctx_prep` | 吹制技法列表为空或包含未定义技法 |
| `NON_FINITE_METRIC` | `gaffer_ctx_prep` | 数值字段出现 `NaN`、`Inf` 或空值哨兵 |
| `NEGATIVE_WINDOW` | `gaffer_ctx_prep` | 候选时段 `window_end_min <= window_start_min` |
| `EMPTY_TELEMETRY` | `anneal_welford_norm` | 输入候选列表为空 |
| `HIGH_FREE_ENERGY_OOD` | `glory_hole_ranker` | 自由能超出 `ood_energy_threshold` |
| `ZERO_LENGTH_WINDOW` | `skimming_age_rerank` | 维护窗 `start_min == end_min` |
| `INVERTED_WINDOW` | `skimming_age_rerank` | 维护窗 `end_min < start_min` |
| `STALE_POLICY_VERSION` | `furnace_policy_vault` | 提交 `expected_version != active_version` |
| `EMPTY_RELEVANT_SET` | `furnace_ndcg_eval` | 评测样本缺少真值映射 |
| `ALL_NEGATIVE_BUCKET` | `furnace_ndcg_eval` | 评测样本真值全为 0 或负相关 |
