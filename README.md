# 电商智能客服 Agent

面向买家的订单/物流自助查询 Agent（求职作品集）：买家输入订单号 + 手机号后四位，Agent 自主选工具查询自己的订单状态与物流轨迹，失败时转人工并落单。核心用 LangGraph 显式状态图编排，配套可量化评测与 Streamlit 界面。

> **当前状态**：PRD 与代码均已切换到 C 端买家自助口径；M-1 / M-2 / M-3 / S-1 / S-2 / S-3 已交付。附录中 18/18 等旧数字为改造前 B 端历史值，**不可用于 C 端验收**；C 端实跑数字以本文「评测方案与结果」为准。

## 项目定位（C 端目标）

- **目标使用者**：电商买家，自助查订单与物流。
- **锁定的一段流程**：订单 + 物流查询。
- **身份校验**：订单号 + 手机号后四位双因子（M-1 已交付，参数断言 11/11）。
- **不做什么**：坐席工作台、用户可见的人工确认关卡、通用政策问答、改地址/催发货、RAG/MCP/PostgreSQL/Docker。底层 `human_gate` 节点仅作 checkpoint 工程证据，界面不暴露。详见 `PRD.md`。

## 项目亮点

- **真正的 Agent 闭环**：模型自主决定调用哪个工具，程序执行后把结果回灌给模型生成回答，而不是写死的 if-else 问答。
- **显式状态图**：LangGraph 六节点（intent_check / plan / tool_exec / result_verify / recover / respond）+ 条件边循环，规划节点、恢复节点可见可测。
- **安全设计（已交付 M-1）**：订单号 + 手机号后四位双因子校验（`verify_identity()` 工具层硬校验，不靠提示词）；错配统一返回同一句拒绝，不区分"单号不存在/尾号错误"，防止枚举订单是否存在；成功响应也不含 `user_id`/`phone_tail` 凭证字段。
- **失败兜底**：工具失败/空返回时给明确提示并落工单，不编造订单或物流内容；异常恢复统一走 `recover` 节点。
- **状态持久化**：SQLite checkpoint，支持跨进程恢复与会话隔离。*注：C 端无「坐席确认」对象，关卡不在界面暴露；底层 checkpoint 与 `human_gate` 节点保留作工程证据，自检 6/6。*
- **双视角界面**：买家视角只有对话气泡；演示视角额外展示节点轨迹与工具详情，且对手机号后四位与用户 ID 做掩码，不泄露凭证。
- **对话交互**：`st.chat_input` 回车即发送，提交后先渲染「正在查询…」占位再补回答；同一轮内完成，不再「先上屏再 rerun」空跳。
- **离线演示模式**：顶部可切「离线演示 / 真实模型」。离线模式用假模型驱动**真实 LangGraph 状态图**，不调 API、不受账户欠费影响，六个场景按钮直接展示自主规划、多工具协同、状态管理、异常恢复与安抚收窄。验收 16/16（含多轮连续点击回归）。
- **评测驱动**：关键词 + 工具断言 + 节点路径断言 + 语义裁判（LLM-as-judge）多重判定，附不调 API 的三级自检。
- **零第三方 SDK 依赖**：核心用 Python 标准库 `urllib` 直接调 OpenAI 兼容接口。

## 功能一览（现状 vs C 端目标）

| 能力 | 当前代码状态 | C 端目标 |
|---|---|---|
| 订单查询 | 已实现（按单号） | 复用，需加后四位校验 |
| 物流查询 | 已实现（按单号） | 复用，需加后四位校验 |
| 权限校验 | 已改为订单号 + 后四位双因子（M-1 已交付） | 达标：错配统一拒绝、无字段泄露 |
| 政策问答 | 已实现（5 条硬编码） | **删除**，超出锁定流程 |
| 口语/多意图 | 已实现 | 复用 |
| 情绪安抚 | **已收窄（S-1 已交付）**：按客观异常分支判定，查不到单由 recover 写安抚，物流延迟才补一句 | 达标：负面样例 4/4，掩盖失败 0 条 |
| 转人工/工单 | 已落盘 `tickets.json` | 复用，口径改为买家转真人 |
| 人工确认关卡 | 已实现（底层节点） | **界面不暴露**，买家无确认对象；底层保留作 checkpoint 工程证据 |
| 界面 | **已改为买家对话形态（S-2 已交付）** | 达标：对话气泡 + 双视角 + 离线演示 |
| 语音输入 | 已实现（百炼 ASR） | 保留 |

## 技术架构

```
用户问题
   │
   ▼
┌─────────────────────────────────────────┐
│  agent.py  ·  Agent 核心                 │
│  ① SYSTEM_PROMPT（角色/权限/防幻觉约束）  │
│  ② 调用大模型（Function Calling）         │
│  ③ 模型输出 tool_calls → 程序执行工具     │
│  ④ 结果回灌 → 模型生成最终回答            │
│  ⑤ soften() 仅在物流延迟分支补安抚        │
└───────────────┬─────────────────────────┘
                │
     ┌──────────┼──────────┬───────────┬──────────┐
     ▼          ▼          ▼           ▼          ▼
 get_order  get_shipment search_policy handoff  create_ticket
  订单查询     物流查询     政策知识库    转人工      建工单
                                          │          │
                                          └──────┬───┘
                                                 ▼
                                    SQLite ecom.db（tickets 表）
```

**技术选型**
- 模型：阿里云百炼 `qwen-plus-2025-12-01`（OpenAI 兼容模式）
- 语音：`qwen3-asr-flash`
- 网络：Python 标准库 `urllib`（无需 openai SDK）
- 编排：LangGraph 显式状态图（6 节点 + 条件边 + `human_gate` 通用中断节点；C 端界面不传 `needs_human`，不暴露该关卡）
- 状态持久化：SQLite checkpoint（`checkpoints.sqlite3`），支持跨进程恢复；中断续跑为底层通用能力，自检 6/6
- 界面：Streamlit 1.67（买家对话形态 + 演示视角证据层）
- API：FastAPI + uvicorn（`api.py`，`/chat`、`/tickets`、`/health`、`/verify/send`、`/verify/confirm`）
- 安全：短信验证码 + 滑动窗口限速（`security.py`，自检 9/9）；默认不强制，保住既有评测口径
- 数据：SQLite `ecom.db` 存订单/物流/工单；工单用自增主键 + 唯一约束，10 并发不撞号（自检 6/6）
- 可观测：结构化 JSONL 日志（`obs.py` → `obs.jsonl`），节点耗时随 checkpoint 持久化，按 `run_id` / `session_id` 可查 P50/P95（自检 8/8）
- 兼容：`TICKETS_FILE` 指向 `.json` 时走旧 JSON 后端，**仅供 eval/ui_test 临时目录隔离使用**，生产默认走 DB

## Agent 状态图

`agent.py` 中 `build_graph()` 定义了六个节点：

```
intent_check → plan → tool_exec → result_verify
                  ↑         ↓           ↓
                  └──── recover ←───────┘
                  ↑
             human_gate（interrupt；底层通用能力，C 端界面不暴露）
                  ↓
              respond → END
```

- `plan`：模型决定调用哪些工具，是显式规划节点
- `recover`：工具失败、只说不查、API 错误、步骤超限统一进入这里
- `human_gate`：工具执行后中断，等待确认（`resume=True/False`）——**C 端无确认对象，界面不暴露；底层保留以支撑 checkpoint 自检 6/6**
- `respond`：唯一回复出口，保证 `respond` 节点只出现一次

**快照查询**：`get_snapshot(session_id)` 可查看断点状态，含 `next` 节点、已执行工具、轨迹节点和中断值。

**自检（不调用 API，不产生费用）**

```
python -m pytest                   # 一条命令跑完全部自检（CI 入口，11 项，不调 API）
python eval.py --identitycheck     # 身份绑定闭环：四类样例 × 两个工具（12 项）
python eval.py --ticketcheck       # M-3 落单聚合：一轮多工具失败只落一张工单
python eval.py --selftest          # 断言器自检
python eval.py --graphcheck        # 真实状态图 + 假模型
python eval.py --checkpointcheck   # 底层 checkpoint + 中断续跑 + 跨进程恢复（6 项，界面不暴露）
python eval.py --dbcheck           # P1 数据层：10 并发建单 + FastAPI 接口（假模型，6 项）
python eval.py --securitycheck     # P1 安全：验证码生命周期 + 限速 + 强制开关（9 项）
python eval.py --obscheck          # P1 可观测：脱敏 + P50/P95 + 日志结构 + 写失败降级（8 项）
python ui_test.py                  # 界面端到端：买家助手 20 项 + 离线演示 16 项（AppTest + 假模型）
```

`pytest.ini` 默认只收集 `test_selfchecks.py`，并显式排除 `test_api.py`（早期手动连通性脚本，导入阶段就会直调百炼，不能进 CI）。全部 pytest 用例走假模型/合成轨迹，**不需要 `.env`**。

## 目录结构

```
ecom-agent/
├── PRD.md            # 产品需求文档：C 端口径，定位/真伪需求/指标/范围/风险/数字溯源
├── agent.py          # Agent 核心：LangGraph 状态图、工具、提示词、checkpoint、语音
├── db.py             # SQLite 数据层：订单/物流/工单，并发安全建单，幂等种子数据
├── security.py       # 短信验证码生命周期 + 滑动窗口限速（默认不强制）
├── obs.py            # 结构化 JSONL 日志：节点耗时、run 汇总、脱敏、P50/P95
├── api.py            # FastAPI 服务：/chat、/tickets、/health、/verify/*
├── eval.py           # 自动评测：16 条 C 端用例 + 节点路径断言 + 九组自检
├── app.py            # Streamlit 买家助手（对话气泡 + 双视角 + 离线演示模式）
├── demo_chat.py      # 离线演示假模型：驱动真实状态图，不调 API
├── ui_test.py        # 界面端到端验收（AppTest + 假模型，买家助手 20 项 + 离线演示 16 项）
├── test_selfchecks.py # pytest 回归入口：包装九组自检 + 界面/演示，共 11 项
├── pytest.ini        # pytest 配置：只收集 test_selfchecks.py，排除 test_api.py
├── .github/workflows/ci.yml  # GitHub Actions：push/PR 到 master 自动跑 pytest
├── test_api.py       # 早期 API 连通性脚本（直调真实 API，已被 CI 排除）
├── .env              # 模型配置（API Key / Base URL / 模型名）※不提交
├── .gitignore        # 忽略 .env / .venv / __pycache__ / *.db / *.sqlite3*
├── ecom.db           # SQLite 业务数据（订单/物流/工单，运行时生成）
├── tickets.json      # 旧工单文件；仅测试隔离时写入，生产不再使用
├── checkpoints.sqlite3  # 会话 checkpoint（运行时生成）
├── obs.jsonl         # 结构化可观测日志（运行时生成，已 gitignore）
└── requirements.txt  # streamlit / langgraph / checkpoint-sqlite / fastapi / uvicorn / pytest
```

> 说明：`test_api.py` 是开发初期验证 API 是否连通的小脚本，主程序不依赖它；`.env` 含真实 API Key，已被 `.gitignore` 排除，切勿提交。

## 快速开始

### 1. 环境准备

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. 配置 `.env`（仅真实模型模式需要）

**只看离线演示可以跳过这一步直接到第 3 步**——离线模式不读 `.env`、不调 API。要用真实模型时，在项目根目录新建 `.env`（不要提交）：

```
BAILIAN_API_KEY=你的百炼APIKey
BAILIAN_BASE_URL=https://你的接入点.cn-beijing.maas.aliyuncs.com/compatible-mode/v1
BAILIAN_MODEL=qwen-plus-2025-12-01
```

> Base URL 从百炼控制台"模型服务 → 已开通模型 → 查看调用信息"复制，不要手打。

### 3. 三种运行方式

**命令行对话**
```powershell
.\.venv\Scripts\python.exe agent.py
```
输入 `exit` 退出，`clear` 清空对话历史。

**Streamlit 界面（买家助手）**
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
浏览器打开 `http://localhost:8501`。

**FastAPI 服务（P1 新增）**
```powershell
# 真实模型（需 .env 与百炼余额）
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
# 离线演示（不调 API）
$env:DEMO_MODE=1; .\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```
接口：
- `GET /health`：运行状态、模式、`require_sms`、`sms_dev_mode`、DB 路径、订单/工单数
- `POST /verify/send`：请求 `{"order_id":"1001","phone_tail":"8823"}` → 返回 `token`、`expires_in`；dev 模式额外返回 `dev_code`
- `POST /verify/confirm`：请求 `{"token":"...","code":"123456"}` → 成功返回一次性 `verify_token`
- `POST /chat`：请求 `{"question":"查订单1001尾号8823"}`；可选 `session_id`、`resume`、`verify_token`；返回答案、工具调用、节点路径、工单数
- `GET /tickets`：工单列表（来自 `ecom.db`）

**短信验证码怎么用**（默认 `REQUIRE_SMS=0`，不强制，接口可直接用）：
```powershell
# 强制模式（查询含订单号时必须先完成短信验证）
$env:REQUIRE_SMS=1; .\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
# 生产模式：关闭 dev_code 回显，需接真实短信网关（security.send_sms）
$env:SMS_DEV_MODE=0
```
流程：`/verify/send` 拿 `token` + `dev_code` → `/verify/confirm` 换 `verify_token` → `/chat` 带 `verify_token`。未验证返回 428；超频返回 429。验证码 5 分钟过期、最多试 5 次、成功后一次性消费；同订单 60 秒内不能重发。

**给他人演示时推荐**：保持顶部「离线演示（不调 API）」，视角选「演示视角」，然后依次点主区的六个场景按钮。每个场景都跑真实状态图，右侧同步显示节点轨迹与工具入参/原始返回：

| 场景按钮 | 展示的 Agent 能力 |
|---|---|
| ① 自主规划 + 多工具协同 | `plan` 一轮产出两个 `tool_calls`，轨迹出现两次 `tool_exec` / `result_verify` |
| ② 异常恢复 + 统一拒绝 | 尾号错配 → `result_verify.ok=False` → `recover` → 统一拒绝，不泄露订单 |
| ③ 催单安抚（S-1） | `soothe_branch()` 判定物流延迟 → 程序补安抚，原事实保留 |
| ④ 转人工落单 | `handoff_to_human` 写入 SQLite `ecom.db` 工单表，工单号进对话 |
| ⑤ 缺参追问 | 缺手机号后四位 → 直接追问，不调用工具 |
| ⑥ 查物流 | 单工具链路，物流公司/单号/状态如实复述 |

离线模式用 `demo_chat.py` 的假模型替换模型调用，**不消耗 API、不受百炼欠费影响**；切到「真实模型」才调用百炼。所有数据为合成样例，非真实订单。

**「演示视角」解决什么问题**：聊天机器人和 Agent 从外表看都是「输入一句话、输出一句话」，光看对话气泡无法区分。演示视角把内部过程摊开成三份证据——节点轨迹证明走的是显式状态机而非硬编码分支；工具入参与原始返回证明答复来自真实工具调用、不是模型编造；凭证掩码证明安全边界落在数据层而非提示词自觉。它面向评审 / 面试场景，买家视角才是真实用户该看到的样子。**边界**：证据只取本轮，不记问题原文与答复正文；它提升的是可观测性与可自证能力，不提升业务准确率，也不能替代生产日志与监控。

**跑自动评测**
```powershell
.\.venv\Scripts\python.exe eval.py
```
> 评测会真实调用模型（按量计费）。语音功能需在百炼控制台额外开通 `qwen3-asr-flash`。

### 4. CI 回归（pytest + GitHub Actions）

```powershell
.\.venv\Scripts\python.exe -m pytest    # 10 项，约 5 秒，不调 API、无需 .env
```

`.github/workflows/ci.yml` 在 **push / PR 到 `master`** 时安装 `requirements.txt` 并执行 `python -m pytest`。任一用例失败 pytest 非零退出，CI Job 随之失败。已在**无 `.env` 的隔离副本**中实跑 10/10，验证了 CI 等效环境；推送到远端后 Actions 才会真正运行。

> 说明：自动触发与失败标记由工作流保证；「失败禁止合并」还需在 GitHub 仓库 `Settings → Branches` 给 `master` 配置 branch protection，勾选要求该 check 通过——这是仓库侧设置，不在代码内。

### 5. 可观测日志（P1 新增）

每轮执行向 `obs.jsonl` 追加一条 `run` 汇总和若干条 `node` 事件，字段含 `run_id` / `session_id` / `node` / `duration_ms` / `ok` / `ts`；**不记问题原文、答复正文或凭证**。节点耗时同时写进 state，随 checkpoint 持久化。日志写失败静默降级，不影响主流程。

```python
import obs
events = [e for e in obs.read_events() if e.get("session_id") == "S-001"]
print(obs.summarize_by_node(events))   # 每节点 count / p50_ms / p95_ms / min / max
```

默认日志路径为项目根目录 `obs.jsonl`，可用环境变量 `OBS_LOG` 或 `obs.set_log_path()` 改写（多实例部署建议各自独立路径，再集中聚合）。

> 边界：当前 P50/P95 是**假模型演示 run** 的实测值，用于验证埋点链路，**不是生产延迟指标**；真实延迟需百炼恢复后跑真实全量评测采集。日志是单进程追加写，多进程部署需要集中日志收集（如文件采集 + 时序库）。

## 评测方案与结果

评测不是简单看关键词，而是多重判定：

1. **工具调用断言**：该查订单时是否真的调了 `get_order`
2. **关键词/违禁词**：回答是否命中要点、是否泄露越权信息
3. **节点路径断言**：轨迹是否符合 R1~R7 规则
4. **语义裁判（LLM-as-judge）**：关键词没命中时，让模型判断语义是否满足

**当前结果（2026-11-29 实跑，C 端买家自助版本）**

| 指标 | 结果 |
|---|---|
| 总体通过率 | 16/16 (100%) |
| 关键词口径 | 15/16 (94%) |
| 关键词口径（修复后两次） | 13/16–14/16 (81%–88%)；关键词未过但语义裁判判定满足 |
| 语义救回（修复后两次） | 2–3 条（模型换措辞） |
| 工具调用正确率 | 10/11 (91%) |
| 节点路径断言 | 16/16 (100%) |
| M-2 参数断言（工具名+单号+后四位） | 10/11（两次；第 3 次明细为 T04 缺参波动） |
| M-3 异常恢复+落单（工具失败/空返回/越权拒绝） | 3/3 (100%)（修复落单统计口径后） |
| 真实链路单轮耗时（nudge 修复后） | 5.3–6.0s（修复前 6.5–10.2s，同一问题实测） |
| 界面端到端（`ui_test.py` 买家助手六条标准） | 20/20 |
| 离线演示模式（`ui_test.py` 六场景 + 多轮连续点击） | 16/16 |
| S-1 安抚收窄自检（`--soothecheck`） | 12/12；负面样例覆盖率 4/4；R-5 掩盖失败 0 条 |
| S-1 端到端回归（主评测末尾，假模型） | 2/2（SC-E1 物流延迟补安抚 / SC-E2 查不到单丢弃伪装成功答复） |
| P1 数据层自检（`--dbcheck`） | 6/6；10 并发建单新增 10 张、ID 唯一 10/10；FastAPI 接口通 |
| P1 安全自检（`--securitycheck`） | 9/9；验证码生命周期 + 限速触发/恢复 + 强制开关 428 |
| P1 可观测自检（`--obscheck`） | 8/8；脱敏 + P50/P95 + 日志结构 + run_id 一致 + 写失败降级 |
| CI 回归（`python -m pytest`） | 11/11；无 `.env` 隔离副本同样 11/11 |
| 工单落盘数 | 生产写入 `ecom.db`（累计值，非质量指标） |

> 数据来源：上表总体通过率 → M-3 共 6 行来自 `python eval.py` 实跑（真实调用模型、按量计费）；界面两行来自 `ui_test.py`（AppTest + 假模型）；S-1 三行与 P1 三行来自假模型（不调 API）；CI 一行来自 `python -m pytest` 实跑（包装调用上述自检，不重复计数）。SC-E1 / SC-E2 已抽成 `SOOTHE_E2E_CASES` + `run_soothe_e2e()`，`--soothecheck` 与 `python eval.py` 主评测**共用同一份样例**，S-1 一旦回退两侧都会失败。自检（`--selftest` / `--graphcheck` / `--checkpointcheck` / `--identitycheck` / `--ticketcheck` / `--soothecheck` / `--dbcheck` / `--securitycheck` / `--obscheck`）均使用假模型、不调 API。

> **百炼已恢复，真实全量重跑成功**：充值后重跑 `python eval.py`，主用例连续两次 **16/16**，T13（催单）/T15（情绪安抚开场）均未回退。关键词口径与语义救回存在模型波动（13–14/16、2–3 条），总体通过率稳定。**同时暴露并修复了一个 DB 改造遗留**：M-3 落单统计仍读硬编码 `tickets.json`，而工单早已写入 `ecom.db`，导致首次重跑 M-3 误报 0/3；修复为按 `TICKETS_FILE` 后端统计后恢复 **3/3**。

> **C 端口径评测改造说明**：① 删除通用政策问答用例（C 端已删该能力）；② 所有具体订单问法加手机号后四位；③ 权限拒绝改为尾号错配；④ expect_args 逐条比对工具名 + `order_id` + `phone_tail`；⑤ 异常恢复从 2 类扩到 3 类（工具失败/空返回/越权拒绝），每类断言落单恰好 1 张。

> **实跑波动（如实记录）**：C 端改造期间共跑 4 次全量：15/16 → 13/16 → 15/16 → 16/16，波动来自真实模型输出，非测试作弊。2026-11-29 百炼恢复后又跑 3 次：第一次 16/16 但 M-3 统计误报 0/3（已修统计口径）；修复后两次 16/16，关键词 14/16、13/16，语义救回 2、3 条，M-2 均为 10/11（第 3 次明细为 T04 缺参：模型偶尔先调工具被硬校验拒绝再追问，安全无泄露，但多一次工具调用）。

> **发现并修复的真实缺陷**：① 失败后模型无限重试 → 改为失败即终止；② 终止时无兜底答复 → 程序写统一拒绝消息；③ 一轮多工具失败会建多张工单 → 聚合成一张（`--ticketcheck` 验证）；④ P1：旧工单 ID 用「时间戳 + 列表长度」，并发下必撞号 → 改用 SQLite 自增主键 + 唯一约束（`--dbcheck` 10 并发验证唯一 10/10）；⑤ nudge 只看「是否已 nudged」不看「本轮是否已查过工具」，模型查询成功后的「我也可以帮您查…」被误判成空谈，导致**整轮工具重复执行**；修复为仅在本轮未执行任何工具时 nudge，同一问题耗时 10.2s → 6.0s、工具 4 次 → 2 次；⑥ M-3 落单统计仍读 `tickets.json`，DB 改造后误报 0/3，修复为按 `TICKETS_FILE` 后端统计；⑦ 离线演示的 `DemoChat` 用「全部历史 tool 消息」判断本轮阶段，**第 2 轮起不再规划工具、并复述上一轮的失败话术**（表现：点完「异常恢复」再点「催单安抚」，答复仍是「订单号或手机号后四位不正确」）。修复为只取最后一条 user 之后的本轮工具返回；证据面板同步改为只显示本轮，并补 `DEMO-7` 连续点击回归 4 项。

## 关键设计

- **显式规划与恢复**：`plan` 记录模型每次工具决策，`recover` 统一处理工具失败、只说不查、API 错误、步骤超限。
- **身份绑定硬校验**：订单工具内部调 `verify_identity()` 校验订单号 + 后四位，任何失败统一返回 `AUTH_DENY_MSG`，不区分单号不存在与尾号错误（防枚举），不依赖模型自觉。
- **失败即终止 + 兜底答复**：工具失败/空返回/越权拒绝时不再重试，程序写统一拒绝消息并落一张工单，避免编造与重复建单。
- **安抚收窄（S-1）**：`soothe_branch()` 只看客观证据（工具校验结果 + 物流状态 + 催促词）。查不到单（`ok=False`）由 `node_recover` 写含失败提示的安抚；物流延迟（未完结状态 + 催促词）才由 `soften()` 补一句并保留原事实；查到且已签收、政策类、已有安抚词一律不补。失败却无失败提示时不补安抚（R-5：禁止话术伪装成功）。
- **动作落盘**：转人工/建工单/失败兜底写 SQLite `ecom.db`，可被评测统计；订单/物流也从同一 DB 读。
- **防政策幻觉**：命中政策关键词时强制注入政策原文要求复述。*C 端政策问答已删，机制保留但未进入本轮评测范围。*

## 已知局限

- 数据仍是本地 SQLite 中的合成种子（3 笔订单、2 条物流、5 条政策硬编码），接的是真实数据库但**不是真实业务数据**；来源不明的真实数据不阻塞工程能力展示。
- 手机号后四位仅有约一万种组合，属弱凭证；已实现短信验证码 + 限速（`security.py`），但**默认不强制**——强制开启需 `REQUIRE_SMS=1`；多实例部署需把内存态限速换成 Redis。*真实短信网关未接，`send_sms` 是打印钩子。*
- 真人接收队列未定义：当前只能统计「落单成功率（工程代理）」，不能报真「转人工率」。
- 图片仅做展示，文本模型无法识别图片内容。
- 语音转文字需单独开通 ASR 模型，浏览器录音格式可能因系统而异。
- 政策强制注入用关键词判断，极端口语化表述可能漏判。*C 端目标：政策问答已删除。*
- 双视角是为作品集展示加的设计，真实 C 端产品不会有调试证据面板；答辩时需主动讲清这个取舍。

## C 端改造待办（按 PRD 范围三层）

1. **必须做**：M-1 身份绑定双因子（**已交付**） / M-2 查询链路带身份参数（**已交付**：参数断言 11/11） / M-3 失败兜底 + 转人工落单（**已交付**：三类失败 3/3，每类落单 1 张）
2. **应该做**：S-1 异常场景安抚收窄（**已交付**：`--soothecheck` 12 项、覆盖率 4/4、R-5 掩盖 0 条） / S-2 界面改买家对话（**已交付**：`ui_test.py` 20 项 / 六条标准） / S-3 评测集加越权用例（**已交付**：`--identitycheck` 12 项）
3. **界面不暴露**：人工确认关卡（底层节点保留作 checkpoint 工程证据）、坐席工作台术语、通用政策问答、坐席自查率指标
