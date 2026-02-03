# Sales Analysis Agent - 真实场景示例

这是一个完整的 LangChain agent 示例，演示如何使用 vLLM + LangGraph 构建一个**真实的数据分析与行动 agent**。

## 功能概览

该 agent 会：
1. 尝试从数据库查询销售数据（可配置）
2. 若数据库不可用，要求用户提供本地文件路径
3. 解析 CSV/Excel 文件，找出增长最差的品类
4. 查找该品类的负责人联系方式
5. 起草邮件并通过 SMTP 发送给负责人
6. **每个工具调用前都需要人工确认（Human-in-the-loop）**

## 环境要求

### Python 包
```bash
# 基础依赖（已在 langchain monorepo 中）
pip install langchain langchain-openai langgraph

# 可选：Excel 支持（如果需要解析 .xlsx 文件）
pip install pandas openpyxl
```

### vLLM 服务
确保你的 vLLM 服务正在运行并支持 OpenAI 兼容的 `/v1/chat/completions` 接口：

```bash
# 启动 vLLM（示例）
vllm serve Qwen/Qwen2-VL-7B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --enable-auto-tool-choice  # 推荐开启（否则需要设置 FORCE_TOOL_FLOW=1）
```

## 配置（环境变量）

### 必需配置

```bash
# vLLM 服务地址（默认）
export VLLM_BASE_URL="http://192.168.1.253:8000/v1"
export VLLM_MODEL="Qwen2-VL-7B-Instruct"
```

### 可选配置

#### 数据库模式（默认禁用）
```bash
# 禁用数据库（agent 会自动 fallback 到文件上传）
export SALES_DB_MODE="disabled"  # 默认

# 或启用 CSV 模式
export SALES_DB_MODE="csv"
export SALES_DB_CSV_PATH="/data/sales/current_week.csv"
```

#### 联系人查找
```bash
# 使用 JSON 配置文件（推荐）
export CONTACTS_JSON_PATH="/data/contacts.json"

# 或使用 CSV 配置文件
export CONTACTS_CSV_PATH="/data/contacts.csv"
```

**contacts.json 格式示例：**
```json
{
  "Slippers": {"name": "张三", "email": "zhangsan@corp.com"},
  "Boots": {"name": "李四", "email": "lisi@corp.com"}
}
```

**contacts.csv 格式示例：**
```csv
category,name,email
Slippers,张三,zhangsan@corp.com
Boots,李四,lisi@corp.com
```

#### 邮件发送（默认 dry-run）
```bash
# Dry-run 模式（默认，不真实发送）
export EMAIL_DRY_RUN="true"  # 默认

# 真实发送（谨慎使用！）
export EMAIL_DRY_RUN="false"
export SMTP_HOST="smtp.example.com"
export SMTP_PORT="587"
export SMTP_USER="your_email@example.com"
export SMTP_PASS="your_password"
export SMTP_FROM="agent@example.com"
export SMTP_USE_TLS="true"
```

#### 强制工具流程（如果 vLLM 不支持 auto tool choice）
```bash
# 启用严格的状态机流程（强制每步调用指定工具）
export FORCE_TOOL_FLOW="1"
```

## 输入数据格式

### CSV/Excel 文件要求

**必需列（不区分大小写）：**
- `Category` / `category` / `品类` / `类别`
- `MoM_Growth` / `momgrowth` / `growth` / `增长率` / `环比增长`

**示例 CSV：**
```csv
Category,Sales,MoM_Growth
Slippers,15000,-20
Boots,25000,5
Sneakers,30000,10
```

**示例 Excel（.xlsx）：**
| Category | Sales | MoM_Growth |
|----------|-------|------------|
| Slippers | 15000 | -20        |
| Boots    | 25000 | 5          |
| Sneakers | 30000 | 10         |

## 运行示例

### 基础运行（dry-run 模式）

```bash
cd /path/to/langchain-master/examples/sales_analysis_agent

# 运行 agent
python run_scenario.py
```

**交互流程：**
1. Agent 会尝试查询数据库（默认失败）
2. Agent 会请求你提供文件路径：
   ```
   >> Please provide the full file path on this server:
      File path: /data/sales/week4.csv
   ```
3. 每个工具调用前会暂停并询问确认：
   ```
   [Human-in-the-loop] Agent wants to call tool: analyze_local_data
     Arguments: {...}
   >> Approve 'analyze_local_data'? (y/n): y
   ```
4. 最终会显示邮件内容（dry-run 不会真发）

### 真实 SMTP 发送

```bash
# 1. 准备数据文件
echo "Category,Sales,MoM_Growth
Slippers,15000,-20
Boots,25000,5" > /tmp/sales_data.csv

# 2. 准备联系人配置
echo '{"Slippers": {"name": "张三", "email": "test@example.com"}}' > /tmp/contacts.json

# 3. 配置邮件（替换为你的 SMTP 信息）
export EMAIL_DRY_RUN="false"
export SMTP_HOST="smtp.gmail.com"
export SMTP_PORT="587"
export SMTP_USER="your_email@gmail.com"
export SMTP_PASS="your_app_password"
export SMTP_FROM="your_email@gmail.com"
export SMTP_USE_TLS="true"
export CONTACTS_JSON_PATH="/tmp/contacts.json"

# 4. 运行
python run_scenario.py
# 当提示输入文件路径时，输入：/tmp/sales_data.csv
```

### 启用强制工具流程（如果模型不主动调用工具）

```bash
export FORCE_TOOL_FLOW="1"
python run_scenario.py
```

## 安全注意事项

1. **默认 dry-run**：邮件发送默认不会真实执行，必须显式设置 `EMAIL_DRY_RUN=false`
2. **代码执行已禁用**：`analyze_local_data` 工具不会执行模型生成的 Python 代码，使用固定的分析逻辑
3. **文件路径校验**：所有文件操作都会校验路径是否存在且可读
4. **SMTP 凭证**：永远不要在代码中硬编码 SMTP 密码，使用环境变量

## 故障排查

### 问题 1：Agent 不调用任何工具

**原因**：vLLM 未开启 `--enable-auto-tool-choice`，且模型不主动生成 tool_calls

**解决方案**：
```bash
export FORCE_TOOL_FLOW="1"
python run_scenario.py
```

### 问题 2：Excel 文件解析失败

**错误**：`MissingDependency: pandas/openpyxl`

**解决方案**：
```bash
pip install pandas openpyxl
```

或改用 CSV 文件（无需额外依赖）。

### 问题 3：SMTP 发送失败

**错误**：`SMTPAuthenticationError`

**解决方案**：
- Gmail 用户：使用"应用专用密码"而非账号密码
- 检查 SMTP 服务器地址和端口
- 确认 `SMTP_USE_TLS` 设置正确

### 问题 4：联系人查找失败

**错误**：`ContactNotFound`

**解决方案**：
- 检查 `CONTACTS_JSON_PATH` 或 `CONTACTS_CSV_PATH` 是否正确
- 确认文件中包含对应的品类名称（支持部分匹配）
- 查看日志中的 "Available categories" 列表

## 扩展方向

1. **真实数据库连接**：修改 `query_sales_database` 添加 SQLAlchemy 支持
2. **多模态输入**：利用 Qwen2-VL 处理销售图表/报告截图
3. **流式输出**：使用 `app.astream()` 实现逐 token 显示
4. **持久化对话**：配置 checkpointer 实现多轮对话记忆
5. **更复杂的分析**：添加趋势预测、同比分析等工具

## 项目结构

```
sales_analysis_agent/
├── run_scenario.py    # 主脚本（包含所有工具和执行逻辑）
├── README.md          # 本文档
└── tests/             # （可选）单元测试
```

## 许可与免责声明

本示例仅供学习与演示使用。在生产环境中：
- 务必配置适当的权限与访问控制
- 对所有外部输入进行严格校验
- 启用审计日志记录所有工具调用
- 遵守数据隐私与合规要求

