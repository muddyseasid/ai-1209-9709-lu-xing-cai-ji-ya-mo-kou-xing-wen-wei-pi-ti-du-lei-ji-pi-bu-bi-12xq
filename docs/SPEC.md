# 接口与数据契约规范 (`extrude_die_align`)

## 1. 核心数据契约

### 1.1 挤压铸棒观测记录 (`BilletObservation`)

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `press_id` | `str` | 卧式挤压机台编号（如 `PRESS-01`） |
| `lot_id` | `str` | 铸棒熔炼炉批号 |
| `billet_id` | `str` | 铸棒序列标识 |
| `seq_no` | `int` | 棒内采样序号 |
| `ts_ms` | `int` | 采样毫秒时间戳 |
| `billet_temp_c` | `float` | 加热棒温（°C） |
| `ram_speed_mm_s` | `float` | 挤压杆推进速度（mm/s） |
| `container_temp_c` | `float` | 盛锭筒温度（°C） |
| `die_bearing_temp_c` | `float` | 模口工作带温度（°C） |
| `extrusion_ratio` | `float` | 挤压比 |
| `exit_temp_rise_c` | `float` | 实测模口出口温升（目标标签，°C） |
| `is_padding` | `bool` | 微批补齐槽位标记（`true` 时不得参与统计与更新） |

### 1.2 规则版本与检查点 (`DieRulePolicy` / `ExtrudeCheckpoint`)

- `rule_version`: 模具补偿规则版本号（如 `die-rule-v1`）
- `revision`: 全局单调递增乐观锁修订号（初始为 `1`）
- `policy_digest`: 规则参数 SHA-256 摘要，用于校验动量缓存与规则版本一致性
- `weights`: 5 维温升补偿权重向量
- `bias`: 偏置项
- `velocity`: 5 维动量速度缓存向量
- `step`: 已执行的有效更新步数

## 2. 数值与时间窗不变量

1. **时间窗过滤**：仅保留满足 `window_start_ms - allow_late_ms <= ts_ms <= window_end_ms` 的观测记录；超出未来截止边界或超过迟到容忍下界的样本记入 `rejected_window_count` 并拦截。
2. **哨兵与补齐零贡献**：任何 `is_padding=true` 槽位、包含热电偶哨兵值（默认 `-999.0`、`-9999.0`、`9999.0`）或非有限数值（`NaN`/`Inf`）的记录在归一化阶段权重归零，且不计入均值、方差及有效梯度计数；全补齐微批不推进模型权重与步数。
3. **五态批不变性**：同一批样本在逐条、微批、整批、乱序及多分片输入模式下的更新后权重最大绝对偏差不超过 `max_parity_delta`（默认 `1e-9`）。
4. **离群与长尾分级**：标准化偏离度介于 `[long_tail_z, quarantine_z]` 的高负荷工艺样本保留并做平滑降权；超过 `quarantine_z` 的异常样本进入隔离区，不参与权重更新。
5. **退火提醒条件**：当模口工作带预测或实测峰值温度达到 `anneal_trigger_c` 或表面撕裂风险率超限时，输出 `annealing_recommended=true`。
6. **影子双版批不变性**：候选规程对同一批接受样本在分块/微批路径与整批参考路径下算出的补偿权重最大绝对偏差同样不得超过 `max_parity_delta`；基线与候选两套规程必须消费完全相同的规范化样本集合。
7. **影子试跑隔离性**：影子试跑只读取正式检查点快照，所有候选结果写入独立的 `shadow_*` 表；不得新增正式检查点、不得推进 `revision`、不得写入 `batch_commits` 或改变正式退火状态。并发正式提交与影子试跑互不阻塞、互不篡改。
8. **过热事实标签与提醒评分**：过热事实标签仅由物理实测给出——`max(die_bearing_temp_c + max(0, exit_temp_rise_c)) >= anneal_trigger_c`（现版阈值），与任何模型预测无关。据此对两版退火提醒分别统计误报（提醒但未过热）与漏报（过热但未提醒）。
9. **自动换版门控**：仅当试跑炉次达到 `min_trials`、至少出现一次真实过热、候选漏过热数为 0、候选误报数不超过基线、候选批不变性全部通过、且千棒基准的耗时比与峰值内存比均不超过 `perf_budget_ratio`（默认 2.0）时，系统才自动发布候选规程；任一安全硬门不过立即拒绝并保持现版，证据不足则维持观察。性能门以预热后多次中位数的千棒基准为准，单次试跑计时仅作观测。

## 3. HTTP API 契约

- `GET /healthz` -> `200 {"status": "ok", ...}`
- `GET /routes` -> `200 {"routes": [...]}`
- `GET /api/v1/extrude/state` -> `200` 返回当前规则版本、修订号、补偿权重、退火状态与冻结批次数
- `POST /api/v1/extrude/batches` -> 请求体含 `batch_id`、`expected_revision`、`rule_version`、`window_start_ms`、`window_end_ms`、`records`；正常提交或幂等重放返回 `200`，修订号冲突/版本不匹配/同 ID 异载荷冲突返回 `409`，非法输入返回 `400`
- `POST /api/v1/extrude/policies/rollback` -> 请求体含 `expected_revision`，支持按 `target_revision` 回滚或按 `retract_batch_id` 撤回；成功返回 `200`，版本冲突返回 `409`，目标不存在返回 `404`
- `GET /api/v1/extrude/audit` -> 返回最近的对账与回滚审计记录列表
- `POST /api/v1/extrude/shadow/candidates` -> 请求体含 `candidate_id`、候选 `policy` 与换版门控 `gates`；注册成功 `200`，重复注册/同版本号/非法门控返回 `409` 或 `400`
- `GET /api/v1/extrude/shadow/candidates` 与 `GET /api/v1/extrude/shadow/candidates/{candidate_id}` -> 返回候选生命周期状态、试跑证据汇总与换版决策；候选不存在返回 `404`
- `POST /api/v1/extrude/shadow/trials` -> 请求体含 `candidate_id`、`batch_id`、时间窗与 `records`；对同一批读数并行执行基线与候选规程，返回双版补偿、退火提醒、误报/漏报评分与观测性能比，`200`；不写任何正式结果。候选不存在 `404`，基线漂移/重复批次/候选已结束 `409`
- `POST /api/v1/extrude/shadow/bench` -> 请求体含 `candidate_id`、`items`（默认 1000）与 `repetitions`；返回候选对基线的耗时比、峰值内存比及 `within_budget`，并持久化为权威性能门证据
- `POST /api/v1/extrude/shadow/cutover` -> 请求体含 `candidate_id` 与 `auto_promote`；返回 `promoted`/`rejected`/`observing`/`ready_to_promote` 决策及未通过门控原因
- `POST /api/v1/extrude/batches` 可选字段 `shadow_candidate_id`：正式落账成功后旁路记录一次影子试跑；影子侧任何异常都不影响正式提交结果（响应中以 `shadow_comparison.skipped` 标注）
