> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Glass Blowing Rank (`glass_blowing_rank`)

热玻璃吹制工坊炉位精排、退火温区打散与清炉换料半开窗重排引擎（Python 3.11 纯标准库）。

## 工程定位

本服务面向玻璃艺术创作者（Gaffer）工坊排炉调度场景，按请求工况（坩埚温度区间、退火窑温区、套料/吹制/模吹/拉丝技法与预约时长）对候选热熔炉与烤口工位执行多阶段精排、色料温区配额打散、清炉换料时段隔离与余温临期衰减加权，并提供版本化策略事务库、防篡改排程凭证台账及离线评估工具。

## 系统模块结构

- `gaffer_ctx_prep`：解析工坊创作者请求与原始炉位数据，统一温区别名与温度单位，隔离非法数值或负时长记录并输出原因码。
- `anneal_welford_norm`：采用 Welford 单趟在线归约算法计算炉温稳定性与余温热量均值方差，处理大常数偏移与全常数特征列。
- `glory_hole_ranker`：基于局部极值平移 LogSumExp 与温度缩放 Softmax 完成精排校准，输出自由能与置信诊断，并绑定 `config_hash` 缓存。
- `color_zone_div_mix`：结合最大余额法保证退火温区（`borosilicate_high` / `soda_lime_mid` / `lead_crystal_low`）席位配额守恒，使用滑窗打散防止同温区连续霸屏。
- `skimming_age_rerank`：依据严格半开清炉换料区间 `[start, end)` 剔除停炉维护重叠工位，按余温静置时间计算临期衰减加权，并锁定逐样本掩码以维持单条与混长拼批推理一致。
- `furnace_calibration`：按近期验炉记录自校自由能阈值（炉温漂移收紧放行），少见技法缺少验炉记录时按 炉→技法→温区 优先级阻尼借用校准依据；精排接口随裁决返回防篡改校准回执，阈值规则更新后旧回执立即失效，同一单同版本重试裁决一致且台账不重复记账。
- `furnace_policy_vault`：依托 SQLite WAL 与 `BEGIN IMMEDIATE` 事务乐观锁执行策略发布与回滚，拒绝过期版本提交，更新 `config_hash` 并同步失效下游缓存。
- `glass_rank_log`：以 SHA-256 哈希链持久化排程凭证台账，支持全链完整性核验与 `fsync + os.replace` 原子 JSON 导出。
- `furnace_ndcg_eval`：离线计算 `NDCG@k`、`MRR` 与退火温区覆盖率，显式拆分 `EMPTY_RELEVANT_SET` 与 `ALL_NEGATIVE_BUCKET` 评估桶。

## 快速运行

### 运行单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### CLI 子命令

```bash
# 完整标准链路演示
PYTHONPATH=src python3 -m glass_blowing_rank.cli demo

# 脏数据与极端数值退化演示
PYTHONPATH=src python3 -m glass_blowing_rank.cli degraded

# 执行炉位精排并原子导出哈希链台账
PYTHONPATH=src python3 -m glass_blowing_rank.cli rank --export-journal /tmp/glass_journal.json

# 查看 / 发布 / 回滚策略
PYTHONPATH=src python3 -m glass_blowing_rank.cli policy state

# 查看校准规则状态 / 摄入验炉记录 / 核验校准回执
PYTHONPATH=src python3 -m glass_blowing_rank.cli calibration state
PYTHONPATH=src python3 -m glass_blowing_rank.cli calibration ingest --file sample_data/furnace_verifications.json
PYTHONPATH=src python3 -m glass_blowing_rank.cli calibration verify --file receipt.json

# 运行离线评估
PYTHONPATH=src python3 -m glass_blowing_rank.cli eval --k 5
```

### HTTP JSON API

启动服务（默认监听 `0.0.0.0:8000`，Docker Compose 映射宿主机端口 `19614`）：

```bash
PYTHONPATH=src python3 -m glass_blowing_rank.server --host 0.0.0.0 --port 8000
```

可用端点：

- `GET /healthz`
- `GET /routes`
- `POST /api/furnace/rank`
- `POST /api/furnace/diversify`
- `POST /api/furnace/skimming-filter`
- `GET /api/policy/state`
- `POST /api/policy/publish`
- `POST /api/policy/rollback`
- `POST /api/eval/ndcg`
- `GET /api/journal/chain`
- `POST /api/calibration/verifications`
- `GET /api/calibration/state`
- `POST /api/calibration/receipts/verify`

## Docker 运行

```bash
docker compose up --build -d
curl -s http://127.0.0.1:19614/healthz
docker compose down --remove-orphans
```
