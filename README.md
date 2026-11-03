# 🛢️ LangGraph SQL Agent

基于 **LangGraph** 的中文 Text-to-SQL 智能体：把自然语言问题转成 SQL、执行查询、用自然语言分析结果并自动生成图表。

核心亮点：**不止检查 SQL 语法，更检查业务语义** —— 重点解决「SQL 能跑通，但业务答案错误」的问题（例如统计「用户数」时该用 `COUNT(DISTINCT user_id)` 却写成了 `COUNT(user_id)`）。

## 核心工作流

入口 Planner 输出 `complexity: 1|2|3`，由确定性规则标准化为安全的 L1/L2/L3 路径。每个动作结束后统一回到 `policy` 节点：Policy 读取最新状态，写入 `next_action`，再由同一条条件边派发到 SQL、Schema、指标口径、Python、可视化或结束动作。模型不能直接跳过 SQL 安全检查和预算守卫；无效规划默认走 L3 安全路径。

| 等级 | 典型问题 | 实际执行路径 |
|---|---|---|
| L1 查询 | 2024 年订单数是多少？ | Planner → SQL → Risk Scorer → Execute → Answer |
| L2 分析 | 2024 年各月销售额趋势怎么样？ | Planner → SQL → Risk Scorer → 按风险审查 → Execute → Result Validator → Chart → Analysis |
| L3 诊断 | 为什么 7 月销售额比 6 月下降？ | Planner → Schema/指标口径 → 分析计划 → SQL/风险路由/质检 → 有界下钻 → 归因校验 → Chart → Summary |

L3 的 `max_depth` 默认 3，且不超过环境变量 `MAX_ANALYSIS_DEPTH`；每轮依据实际结果决定是否继续，`max_tool_calls` 同时限制 SQL 生成与执行次数。L1 不做 Schema Linking，但会读取简短 DDL 元数据。所有等级在执行 SQL 前**始终**进行确定性的只读安全校验和 `EXPLAIN` 编译校验；L2/L3 进行结果合理性检查；LLM SQL 语义审查由 SQL 风险分数决定。图表开关关闭时会直接进入分析，L1 单行结果不调用图表节点。

Policy 的决策轨迹保存在 `policy_trace`；实际动作、工具调用和 SQL 尝试分别保存在 `attempted_actions`、`tool_history`、`sql_history`。`next_action` 是本轮真实路由状态，而不是只展示在 JSON 中的建议。L1 仍只有一次 SQL 生成与执行，不会额外调用 Analyzer；Policy 节点本身是本地确定性判断，不增加 LLM 请求。

`confidence` 是 0～0.99 的**证据充分度启发式分数**，由有效证据轮数、质检通过、独立问题覆盖、Analyzer 的充分性判断与下一问信息增益加分，并因失败、空结果或截断扣分；`confidence_detail` 记录各项贡献。它不是统计置信概率，也不能单独证明因果结论。Policy 在证据充分度达到 0.85 且下一问收益低或预算紧张时停止；证据不足且至少还能完成一次 SQL 生成与执行时继续。`previous_failures` 记录审查、执行和质检反馈；重复同一错误会提前止损。Analyzer 只提出下一问，Policy 批准后 `prepare_followup` 才会修改状态并生成 SQL。

## Tool Router：SQL 取数，Python 做检验

Planner 对需要统计推断的问题输出 `python_task` 和 `follow_up_action: "python_analysis"`。实际路径先走 `check_tool_inputs` 检查源字段，再由 SQL 返回规定粒度的数据，Result Validator 通过后才进入固定的 Python 工具。不会执行模型生成的 Python 代码。

- “不同渠道的客单价差异显著吗？”：先将“渠道”识别为分类变量、“客单价”识别为数值指标；SQL 按指标口径返回每个独立订单的 `observation_id, group, value`，Python 执行置换单因素 ANOVA、置换 Kruskal–Wallis 和探索性 bootstrap 区间。分组汇总均值或重复观测 ID 会反馈给 SQL 节点限次修复；每组少于 5 个观测则说明样本不足。
- 分类 × 数值检验同时返回哑变量线性回归：以一个分组为基准，报告其他组的差值、HC3 稳健标准误、近似 95% 区间，以及置换部分 F 检验。若用户明确要求“控制 age 后比较 channel 与 revenue”，Planner 可指定 `stat_variables.controls`；前置检查必须将控制变量绑定到真实字段，SQL 才能以 `control_numeric_1` / `control_category_1` 列提供观测级数据。未请求或未找到控制字段时，绝不把未调整结论称为“调整后”。最多支持 3 个控制字段；这仍是观测性关联分析，不证明因果。
- “广告投入和销售额有没有关系？”：先检查两个数值变量在当前 schema/语义配置中能否定位，并确定共同观测粒度；SQL 返回 `observation_id, x, y` 配对样本，Python 计算 Pearson 相关、简单回归、置换 p 值和 bootstrap 斜率区间；至少需要 10 个独立观测。示例库没有广告投入数据时会在 SQL 生成前说明缺少变量，不臆造数据。相同工具也能处理其他数值变量，不依赖广告字段。
- “渠道与客户分群是否有关联？”：两个分类变量走卡方独立性检验。SQL 返回 `observation_id, x_category, y_category` 独立观测，Python 计算列联表、卡方统计量、Cramér's V 和 p 值；稀疏 2×2 表自动改用双侧 Fisher 精确检验，其余使用置换卡方 p 值。关联不等于因果。
- 对统计问题，SQL 只负责取独立观测级样本，不负责计算 p 值。若误按渠道汇总成每组一行，结果质检会确定性地拒绝并要求修复 SQL；不会把分类渠道编码后计算 Pearson 相关。

统计工具固定随机种子（999 次置换/重采样）。检验基于观测样本，相关不等于因果；渠道最高/最低组是事后选出的，区间只作探索性描述。统计结果和限制在界面与命令行中可审计，最终 LLM 只负责解释这些结果。

## SQL 风险路由

每条候选 SQL 生成后由确定性 `assess_sql_risk` 节点评分，并保存命中特征和每次重试的风险历史。JOIN +2、COUNT +1、用户数未使用 `COUNT(DISTINCT ...)` +2、至少三表 +2、比率 +2、cohort/留存 +3；窗口函数、复杂日期表达式和诊断场景也加分。

| 风险分数 | 执行路径 |
|---|---|
| 0～1 | 跳过 LLM SQL Reviewer；确定性安全检查和 `EXPLAIN` 后执行 |
| 2～4 | LLM SQL Reviewer → 执行 → 常规 Result Validator |
| 5+ | LLM SQL Reviewer → 执行 → 强化 Result Validator |

强化质检除常规规则外，还检查高风险指标列全部为 NULL、明确标为小数的比例超出 [0,1]，并要求模型重点复核 JOIN 膨胀、去重、比率分母和 cohort 窗口。风险规则是审查资源分配启发式，不保证低风险 SQL 的业务语义一定正确；安全与编译检查始终强制执行。



SQL 审查分三层：

1. **安全校验**（确定性）：只允许单条 `SELECT`，禁止写操作
2. **编译校验**（确定性）：用 `EXPLAIN` 验证语法 / 表名 / 列名，不真正执行
3. **语义审查**（LLM · SQL Reviewer）：检查 COUNT vs COUNT(DISTINCT)、JOIN 数据膨胀、聚合粒度、时间窗口、NULL 处理、分母定义、GROUP BY 遗漏等 9 类问题

复杂路径执行后还有一道两层 **Result Validator**：先用确定性规则检查空结果、异常行数、比率/留存率范围、负金额、总量与分组加总、重复记录，再由 LLM 结合问题复核结果粒度、时间窗口与业务量级。发现异常时会把结构化报告反馈给 SQL 生成节点自动修复，并保留每次异常 SQL 的回溯历史。

需要下钻时，`create_analysis_plan` 只确定首轮核心指标查询，不预排后续 SQL。每轮 SQL 通过质检后，`observe_result` 将问题、SQL 和结果保存为 Observation，`plan_analysis` 再基于完整证据链判断是否足够，并从最多 3 个候选中选出信息增益最高且可执行的一项。执行新查询后再次观察、再次规划，形成有界的 Plan → Act → Observe → Re-plan 循环。例如订单数降幅明显大于客单价时，下一轮优先拆订单数；若证据已经足够则停止。信息增益是模型的相对优先级，不是统计学估计；结论仍需由实际 SQL 结果支撑。后续查询失败时，用已有证据降级总结。

## 特性

- ✅ 默认 GLM 主模型、DeepSeek 运行时故障切换；仅配置一方 Key 时仍可运行
- ✅ Schema Linking：自动构建 Catalog，链接表、字段、枚举值、业务指标和外键 JOIN 路径
- ✅ 完整的 Agent workflow（不是把 prompt 一次性丢给 LLM）
- ✅ 三级动态推理深度：L1 直答、L2 单轮分析、L3 有界归因下钻
- ✅ 自主归因分析：从核心指标出发，自动拆指标、提出下一问题并继续查询
- ✅ 多轮证据链：每轮问题、SQL、结果、候选取舍与 Analyzer 决策均可审计
- ✅ 防失控机制：去重追问、拦截缺字段候选、默认最多深挖 3 轮（可配置 0～5），后续失败时用已有证据降级总结
- ✅ Tool Router：依据真实表结构和语义指标，把分类 × 数值路由到组间检验、数值 × 数值路由到相关回归、分类 × 分类路由到卡方独立性检验；SQL 按统一观测列契约取样，缺变量时提前停止
- ✅ 风险驱动的 SQL 语义审查：低风险跳过 LLM Reviewer，中高风险按需复核
- ✅ SQL 安全校验 + 编译校验：只允许单条 `SELECT`，表 / 列 / 语法错误确定性拦截
- ✅ 执行结果质检：成功执行后再次校验结果合理性
- ✅ 结果异常可追溯：保留异常类型、异常值、对应 SQL 和重试轮次
- ✅ 失败自动携带反馈重试（默认最多 3 次，可在 `.env` 调 `MAX_RETRIES`；结果行数阈值可用 RESULT_MAX_ROWS 配置；自动深挖上限可用 MAX_ANALYSIS_DEPTH 配置）
- ✅ 自动选择图表类型（柱状 / 折线 / 饼图 / 散点），带启发式兜底
- ✅ 内置 SQLite 电商示例数据，开箱即用
- ✅ Streamlit 交互界面 + 命令行两种用法
- ✅ Streamlit 实时进度面板：展示任务分级、SQL 审查、结果质检、下钻/收束决策和失败回溯；最终仍保留完整审计轨迹

## Schema Linking

数据库首次接入时，系统从 SQLite 元数据确定性读取表、字段、类型、主键和外键，并对文本字段做有上限的低基数值采样。Catalog 会写入数据库旁的 `*.schema_catalog.json`；数据库结构或数据文件发生变化后自动重建，也可手动执行：

~~~bash
python -m src.schema_linking --db data/ecommerce.db --rebuild
~~~

在线查询阶段会把自然语言链接为结构化结果：

- 表与字段：真实名称来自 Schema Catalog；业务别名/描述来自可替换的 Semantic Layer
- 字段值：例如“上海”链接到 `customers.city = '上海'`
- 业务指标：例如“客单价”链接到统一公式和默认订单状态口径
- JOIN 路径：根据真实外键图补齐中间表和关联键
- 安全回退：没有高置信度链接时返回全部可用表，避免因召回遗漏导致 SQL 无法生成

每次 Analyzer 产生新的下钻问题后都会重新执行 Linking，并保留 `schema_link_history` 供审计。邮箱、手机号、地址等疑似敏感字段不会采样原始值。业务语义不再写死于 `src/schema_linking.py`，由独立 YAML 配置提供。

## Semantic Layer 与跨业务库迁移

`src/schema_linking.py` 的 Catalog 只发现数据库结构、低基数值及外键；`src/semantic/` 加载并解析指标、维度、业务规则、表/字段别名。Linking 将两者合并，SQL Generator 和风险触发的 SQL Reviewer 都会收到同一份匹配口径（公式、默认过滤、粒度、规则），不把配置中不存在的字段当成真实 schema。派生指标支持引用其他指标，如 `aov = gmv / paid_order_count`。

默认配置是 `semantic_configs/ecommerce.yaml`。迁移到新库时：

1. 设置 `.env` 的 `DB_PATH`，构建/刷新真实 Schema Catalog。
2. 复制 `semantic_configs/game_example.yaml` 作为模板，填写该库真实的表/字段别名、指标公式、维度和业务规则；将 `SEMANTIC_CONFIG_PATH` 指向新 YAML（相对项目根目录或绝对路径）。
3. 用 `load_semantic_config(path, catalog=build_schema_catalog(db_path), strict_schema=True)` 检查引用。缺失字段或表会抛出明确错误；非严格模式给出 warning 并在匹配时跳过不可用指标。

设 `SEMANTIC_CONFIG_PATH=none` 可禁用语义配置：系统仍发现真实 schema、采样值并生成 SQL，但不提供受治理的业务指标。配置文件不存在会明确报错，不会静默使用错误业务口径。示例游戏配置只是迁移范例，需和实际游戏库的表/字段对应。Python 统计工具使用通用观测列契约；跨域迁移时应在语义配置中添加用户自然语言与真实字段/指标的别名，不能把缺失数据当成已存在。仅用于部分数据库的字段别名可标记 `optional: true`，字段不存在时不会被绑定，也不会造成全局 schema 警告。

## Evaluation

项目内置 50 条带 gold SQL 的 benchmark，面向仓库自带的 SQLite 电商示例库，覆盖 8 类问题：

| 类别 | 数量 | 重点能力 |
|---|---:|---|
| 基础聚合 | 8 | SUM、COUNT DISTINCT、客单价、利润 |
| 多表 JOIN | 8 | 客户、订单、明细、商品关联与去重 |
| Top N | 6 | 排序、LIMIT、聚合粒度 |
| 窗口函数 | 6 | RANK、ROW_NUMBER、LAG、累计值 |
| 时间对比 | 8 | 月度、季度、同比、环比 |
| 比率与均值 | 6 | 占比、完成率、复购率、加权均价 |
| Cohort / 留存代理 | 4 | 首购、30 天转化、跨年付费 |
| 复杂归因 | 4 | 指标拆解、渠道/品类/城市贡献 |

三项核心指标严格分开：

- Execution Accuracy：候选 SQL 是否安全并能成功执行。
- SQL Semantic Accuracy：候选 SQL 结果是否与 gold SQL 结果集等价，而不只是“能跑”。比较时忽略行顺序、列别名和全局列顺序。
- Answer Accuracy：LLM Judge 根据 gold 结果判断最终自然语言答案是否正确，阈值为 0.8；建议通过 EVAL_JUDGE_MODEL 配置与被测模型不同的 Judge。

先验证题库，不调用模型：

~~~bash
python evals/run_eval.py --validate-only
~~~

分别运行 Baseline、SQL Reviewer 和完整 Agent：

~~~bash
python evals/run_eval.py --mode baseline --output evals/results/baseline.jsonl
python evals/run_eval.py --mode reviewer --output evals/results/reviewer.jsonl
python evals/run_eval.py --mode full --output evals/results/full.jsonl
~~~

Answer Judge 会额外调用模型。只评 SQL 时可增加 --skip-answer-judge；调试时可用 --limit、--category 或 --case-id 缩小范围。

生成对比报告：

~~~bash
python evals/compare.py \
  evals/results/baseline.jsonl \
  evals/results/reviewer.jsonl \
  evals/results/full.jsonl \
  --output evals/results/comparison.md
~~~

报告包含总体和分类准确率、95% Wilson 置信区间、p50/p95 延迟，以及相对 Baseline 的逐题改进、退化数和 exact McNemar 检验。每次运行还会保存模型、温度、重试配置、benchmark SHA-256、Git commit 和工作区状态等 manifest。仓库不预填虚构分数，所有结果均由实际模型运行生成。

## 快速开始

### 1. 安装依赖

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# 国内网络慢的话，用清华镜像：
# pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

### 2. 配置 API Key

~~~bash
cp .env.example .env
~~~

默认以 GLM 为主模型，DeepSeek 为自动 fallback。在 .env 中填入：

~~~ini
LLM_PROVIDER=glm
GLM_API_KEY=你的智谱API_Key
DEEPSEEK_API_KEY=你的DeepSeek_API_Key
~~~

也可用 ZAI_API_KEY 代替 GLM_API_KEY。每次模型请求先调用 GLM；请求抛错时自动以相同输入调用 DeepSeek。只配置 GLM Key 时不会自动回退；只配置 DeepSeek Key 时会直接使用 DeepSeek。GLM_MODEL / GLM_BASE_URL 与 DEEPSEEK_MODEL / DEEPSEEK_BASE_URL 可分别覆盖默认值，互不混用。[智谱官方 LangChain 接入说明](https://docs.bigmodel.cn/cn/guide/develop/langchain/introduction)

如需仅使用 DeepSeek 或其他 OpenAI 兼容服务，可设 LLM_PROVIDER=deepseek，并继续使用原有 LLM_BASE_URL、LLM_MODEL 配置。

### 3. 启动

Web 界面：

```bash
streamlit run app.py
```

命令行测试：

```bash
python cli.py "2024 年每月销售额是多少？"
```

## 示例问题

- 2024 年每月销售额是多少？（折线图）
- 各品类的销售额占比？（饼图）
- 哪个城市的客户消费最高？（柱状图）
- 平均客单价最高的前 5 个客户是谁？
- 线上和门店渠道的订单量对比？
- 2024 年各月销售额有何变化，异常月份为什么变化？（自动拆解订单数、每单件数和成交单价并继续下钻）

## 项目结构

```
data_analyst_agent/
├── app.py              # Streamlit 界面
├── cli.py              # 命令行入口
├── requirements.txt
├── evals/              # 50 题 benchmark、运行器和对比报告工具
├── semantic_configs/  # 各业务域可替换的 YAML 指标、维度、业务规则
├── .env.example
├── data/               # SQLite 数据库（自动生成）
└── src/
    ├── config.py       # 配置
    ├── state.py        # Agent 状态定义
    ├── prompts.py      # 各节点提示词
    ├── analysis_workflow.py # 自主分析循环、证据快照与防重复逻辑
    ├── result_validator.py  # 查询结果确定性合理性检查
    ├── schema_linking.py    # 纯 Catalog、字段/值链接和外键路径补全
    ├── semantic/        # 配置模型、加载校验与语义匹配
    ├── db.py           # SQLite + 示例数据 + schema 内省
    ├── graph.py        # LangGraph 工作流
    └── viz.py          # 图表生成
```

## 换用你自己的数据

1. 准备一个已存在的 SQLite 业务数据库；应用不会在自定义库中创建电商示例表。
2. 修改 `.env` 里的 `DB_PATH` 指向你的数据库。
3. 执行 `python -m src.schema_linking --db 你的数据库路径 --rebuild` 构建 Catalog。
4. 复制并编辑 `semantic_configs/ecommerce.yaml` 或 `game_example.yaml`，设置 `SEMANTIC_CONFIG_PATH`；若无业务口径，设为 `none` 进入纯 Schema 模式。未知表仍可通过元数据、字段名、字段值和外键参与 Linking。
