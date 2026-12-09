> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 铝型材挤压模口型温微批梯度累积与批不变对齐引擎 (`extrude-die-align`)

纯 Python 3.11 标准库实现的卧式铝型材挤压机在线模口型温补偿参数训练与版本校验服务。系统围绕棒温、挤速、盛锭筒温度与模口型温传感批次，在微批切片、跨压机分片归约、动量梯度累积、表面撕裂风险门控与模具退火提醒全链路维持数值批不变性，并通过 SQLite WAL 检查点账本实现规则版本控制与回滚隔离。

## 核心能力

- **微批接入与时间窗边界过滤** (`billet_batch_in`)：校验卧式挤压机压机号、铸棒批号与采样时间戳，拦截未来时间窗样本与过期迟到数据，并按指定微批大小切分及标记填充槽位。
- **区段特征清洗与零贡献掩码** (`ram_padding_zero`)：隔离热电偶断线哨兵值与非有限读数，消除填充槽位对批统计量及后续更新的贡献，在极高基础温度偏移下保持高精度均值/方差归一化与零方差除零保护。
- **规范哈希分片精确归约** (`die_shard_combiner`)：基于铸棒与压机规范主键确定性分桶并归约，保证逐条、微批、整批、乱序到达与跨压机分片切分下的数值完全一致。
- **规则版本绑定的动量梯度累积** (`profile_temp_accum`)：按生效模具规则版本执行微批未归一化梯度聚合、步长/动量调度、范数裁剪与统一参数更新；规则换版后自动切断旧动量复用。
- **表面撕裂门控与模具退火提醒** (`tearing_risk_gate`)：区分极端传感器异常（隔离剔除）与高温高速长尾工艺样本（平滑降权保留），并输出模口撕裂预警与模具退火建议。
- **持久化版本账本与回滚隔离** (`extrude_state_wal`)：基于 SQLite WAL 提供规则版本快照、批次幂等去重、乐观锁修订校验、回滚与迟到批次撤回冻结。
- **批前/批后对账与五态基准** (`die_check_audit`, `billet_bench_fuzz`)：记录可观测对账偏差摘要，提供五态等价验证及线性时间与 `tracemalloc` 内存基准。
- **温升规程影子比对与自动换版** (`policy_shadow_switch`)：在批次入口对同一批读数并行跑「现版基线」与「候选新版」两套规程并逐项比对；试跑全程只读正式账本、结果写入独立影子表，绝不改动正式权重/批次/退火状态。候选规程同样校验分块与整批补偿一致，退火提醒按新规程重算并依据物理实测过热标签区分误报/漏报；累计足够炉次且通过千棒耗时/内存（≤2×）、零漏过热、误报不回归、批不变性等硬门后由系统自动换版，否则继续观察或拒绝，避免切早漏掉过热。

## 快速运行

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行主链路演示
PYTHONPATH=src python3 -m extrude_die_align.cli demo

# 运行五态一致性与异常场景回放
PYTHONPATH=src python3 -m extrude_die_align.cli fault-replay

# 运行 O(N) 吞吐与内存基准
PYTHONPATH=src python3 -m extrude_die_align.cli bench --items 1500 --batch-size 50

# 运行影子规程双版比对 + 自动换版演示（不产生任何正式提交）
PYTHONPATH=src python3 -m extrude_die_align.cli shadow-demo

# 千棒影子性能/内存预算基准（候选 vs 现版，预算默认 2 倍）
PYTHONPATH=src python3 -m extrude_die_align.cli shadow-bench --items 1000 --repetitions 3

# 启动 HTTP API 服务 (默认端口 8000，Compose 映射 18398:8000)
PYTHONPATH=src python3 -m extrude_die_align.cli serve --host 0.0.0.0 --port 8000
```

## 影子换版工作流

1. `POST /api/v1/extrude/shadow/candidates` 注册候选规程（与现版不同的 `rule_version` 及换版门控参数）。
2. 对每炉数据调用 `POST /api/v1/extrude/shadow/trials` 做双版试跑（或在正式 `POST /api/v1/extrude/batches` 请求中带 `shadow_candidate_id`，在正常落账同时旁路比对）。试跑结果只写影子表，正式修订号、权重、退火状态均不变。
3. 调 `POST /api/v1/extrude/shadow/bench` 产出权威千棒耗时/峰值内存预算结果（预热 + 多次中位数），作为性能硬门。
4. 调 `POST /api/v1/extrude/shadow/cutover`（或试跑时带 `auto_cutover`）由系统按硬门裁决：满足最小炉次、出现过真实过热且零漏报、误报不超过现版、批不变性通过、性能在预算内才自动发布新版；任一安全门不过即拒绝并保持现版，证据不足则继续观察。
5. `GET /api/v1/extrude/shadow/candidates/{id}` 查询试跑证据、汇总与换版决策。

## HTTP 接口

- `GET /healthz`：服务健康检查
- `GET /routes`：列出当前暴露的 API 路由
- `GET /api/v1/extrude/state`：查询当前生效规则版本、修订号、温升补偿权重与退火门控状态
- `POST /api/v1/extrude/batches`：提交挤压批次执行微批对齐、风险裁决与幂等落账（可选 `shadow_candidate_id` 旁路双版比对，不影响正式结果）
- `POST /api/v1/extrude/policies/rollback`：按目标修订号回滚检查点或撤回指定批次并冻结关联下游记录
- `GET /api/v1/extrude/audit`：查询批前/批后一致性对账与审计日志
- `POST /api/v1/extrude/shadow/candidates`：注册候选温升规程及换版门控
- `GET /api/v1/extrude/shadow/candidates` / `.../{candidate_id}`：列出/查询候选规程、试跑证据与换版决策
- `POST /api/v1/extrude/shadow/trials`：对同一批读数并行试跑现版与候选版（只读正式账本，不落正式结果）
- `POST /api/v1/extrude/shadow/bench`：千棒候选 vs 现版耗时与峰值内存预算基准
- `POST /api/v1/extrude/shadow/cutover`：依据累计证据自动换版或拒绝候选规程
