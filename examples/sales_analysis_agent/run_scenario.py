#!/usr/bin/env python3
"""
Sales Analysis Agent Scenario

This script implements a complex agentic workflow:
1. Data Retrieval (Access Denied -> Fallback to User Upload)
2. Data Analysis (KeyError -> Self-Correction)
3. Action (Look up contact -> Draft Email -> Human Approval -> Send)
"""

import os

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver


# --- Mock State for Tools ---
class MockSystemState:
    def __init__(self):
        self.db_access_attempts = 0
        self.analysis_attempts = 0


state_monitor = MockSystemState()

# --- Tools ---


@tool
def query_sales_database(query: str) -> str:
    """Query the corporate sales database.

    Configuration:
    - SALES_DB_MODE: "disabled" (default), "csv", or "sql"
    - SALES_DB_CSV_PATH: path to CSV file (if mode=csv)
    - SALES_DB_*: connection params (if mode=sql, not implemented here)
    """
    global state_monitor
    state_monitor.db_access_attempts += 1

    print(f"\n[Tool: Database] Query request: {query[:100]}...")

    db_mode = os.environ.get("SALES_DB_MODE", "disabled").lower()

    if db_mode == "disabled":
        return "Error: SalesDatabaseNotConfigured: Set SALES_DB_MODE=csv and SALES_DB_CSV_PATH to enable."

    if db_mode == "csv":
        csv_path = os.environ.get("SALES_DB_CSV_PATH")
        if not csv_path:
            return "Error: ConfigMissing: SALES_DB_CSV_PATH not set."

        # Just return the path so agent can use ask_user_for_file or analyze_local_data
        return f"Info: Sales database is in CSV mode. File path: {csv_path}. Please use analyze_local_data tool."

    return f"Error: UnsupportedDBMode: {db_mode}. Supported: disabled, csv."


@tool
def ask_user_for_file(prompt: str) -> str:
    """Ask the user to provide a file path when data access fails."""
    from pathlib import Path

    print(f"\n[Tool: Ask User] Agent is asking: {prompt}")
    print("\n>> Please provide the full file path on this server:")
    file_path = input("   File path: ").strip()

    if not file_path:
        return "Error: FileNotProvided: No file path entered."

    path_obj = Path(file_path)
    if not path_obj.exists():
        return f"Error: FileNotFound: The file '{file_path}' does not exist on this server."

    if not path_obj.is_file():
        return f"Error: NotAFile: The path '{file_path}' is not a regular file."

    print(f">> [User Interaction] User provided file: {file_path}")
    return f"File uploaded: {file_path}"


@tool
def analyze_local_data(file_path: str, python_code: str = "") -> str:
    """Analyze a local data file to find the worst performing category.

    Note: python_code parameter is ignored for security reasons.
    The analysis logic is fixed: find category with minimum MoM_Growth.
    """
    import csv
    from pathlib import Path

    global state_monitor
    state_monitor.analysis_attempts += 1

    print(f"\n[Tool: Analysis] Analyzing {file_path}")
    if python_code:
        print("  (Note: python_code execution is disabled for security; using built-in analysis)")

    path_obj = Path(file_path)
    if not path_obj.exists():
        return f"Error: FileNotFound: {file_path}"

    # Determine file type
    suffix = path_obj.suffix.lower()

    data_rows = []

    if suffix == ".csv":
        # Parse CSV
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                data_rows = list(reader)
        except Exception as e:
            return f"Error: CSVParseError: {e}"

    elif suffix in [".xlsx", ".xls"]:
        # Try pandas
        try:
            import pandas as pd

            df = pd.read_excel(file_path)
            data_rows = df.to_dict("records")
        except ImportError:
            return "Error: MissingDependency: pandas/openpyxl required for Excel files. Please install them or provide a CSV file."
        except Exception as e:
            return f"Error: ExcelParseError: {e}"
    else:
        return f"Error: UnsupportedFileType: {suffix}. Please provide .csv or .xlsx/.xls file."

    if not data_rows:
        return "Error: EmptyFile: No data rows found."

    # Identify columns (case-insensitive match)
    first_row = data_rows[0]
    col_mapping = {k.lower(): k for k in first_row.keys()}

    category_col = None
    growth_col = None

    for candidate in ["category", "品类", "类别"]:
        if candidate in col_mapping:
            category_col = col_mapping[candidate]
            break

    for candidate in ["mom_growth", "momgrowth", "growth", "增长率", "环比增长"]:
        if candidate in col_mapping:
            growth_col = col_mapping[candidate]
            break

    if not category_col or not growth_col:
        available = list(first_row.keys())
        return f"Error: ColumnNotFound: Cannot find 'Category' and 'MoM_Growth' columns. Available columns: {available}"

    # Find worst performing category (minimum growth)
    worst_category = None
    worst_growth = None

    for row in data_rows:
        category = row.get(category_col, "").strip()
        growth_str = row.get(growth_col, "")

        if not category or not growth_str:
            continue

        try:
            # Handle percentage format like "-20%" or plain number
            growth_str_clean = str(growth_str).replace("%", "").strip()
            growth_val = float(growth_str_clean)
        except (ValueError, TypeError):
            continue

        if worst_growth is None or growth_val < worst_growth:
            worst_growth = growth_val
            worst_category = category

    if worst_category is None:
        return "Error: NoValidData: Could not compute worst performing category."

    return f"Analysis Result: Worst performing category is '{worst_category}' with {worst_growth}% MoM Growth."


@tool
def lookup_contact(category: str) -> str:
    """Look up the responsible person for a product category.

    Configuration:
    - CONTACTS_JSON_PATH: path to JSON file with {category: {name, email}} mapping
    - CONTACTS_CSV_PATH: path to CSV file with columns: category, name, email
    - If neither is set, returns a fallback contact.
    """
    import json
    import csv
    from pathlib import Path

    print(f"\n[Tool: Contact] Looking up lead for: {category}")

    json_path = os.environ.get("CONTACTS_JSON_PATH")
    csv_path = os.environ.get("CONTACTS_CSV_PATH")

    contacts = {}

    # Try JSON first
    if json_path:
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                contacts = json.load(f)
        except Exception as e:
            return f"Error: ContactsLoadError: Failed to load JSON from {json_path}: {e}"

    # Try CSV if JSON not provided
    elif csv_path:
        try:
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    cat = row.get("category", "").strip()
                    name = row.get("name", "").strip()
                    email = row.get("email", "").strip()
                    if cat and name and email:
                        contacts[cat] = {"name": name, "email": email}
        except Exception as e:
            return f"Error: ContactsLoadError: Failed to load CSV from {csv_path}: {e}"

    # Fallback: if no config, return a default contact
    if not contacts:
        print("  >> No CONTACTS_JSON_PATH or CONTACTS_CSV_PATH set, using fallback contact.")
        return "Name: Admin, Email: admin@example.com"

    # Case-insensitive lookup
    category_lower = category.lower()
    for cat_key, contact_info in contacts.items():
        if cat_key.lower() == category_lower or category_lower in cat_key.lower():
            name = contact_info.get("name", "Unknown")
            email = contact_info.get("email", "unknown@example.com")
            return f"Name: {name}, Email: {email}"

    return f"Error: ContactNotFound: No contact found for category '{category}'. Available categories: {list(contacts.keys())}"


@tool
def send_email(to_email: str, subject: str, content: str) -> str:
    """Send an email to a recipient via SMTP.

    Configuration via environment variables:
    - EMAIL_DRY_RUN: "true" (default) or "false"
    - SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASS, SMTP_FROM
    - SMTP_USE_TLS: "true" or "false"
    """
    import smtplib
    from email.message import EmailMessage

    dry_run = os.environ.get("EMAIL_DRY_RUN", "true").lower() == "true"

    print(f"\n[Tool: Email] Preparing email to {to_email}...")
    print(f"  Subject: {subject}")
    print(f"  Content (first 100 chars): {content[:100]}...")

    if dry_run:
        print("  >> EMAIL_DRY_RUN=true: Not actually sending.")
        return f"Email dry-run: would send to {to_email} with subject '{subject}'"

    # Real SMTP send
    smtp_host = os.environ.get("SMTP_HOST")
    smtp_port = int(os.environ.get("SMTP_PORT", "587"))
    smtp_user = os.environ.get("SMTP_USER")
    smtp_pass = os.environ.get("SMTP_PASS")
    smtp_from = os.environ.get("SMTP_FROM", smtp_user)
    smtp_use_tls = os.environ.get("SMTP_USE_TLS", "true").lower() == "true"

    if not smtp_host or not smtp_user or not smtp_pass:
        return "Error: SMTPConfigMissing: Please set SMTP_HOST, SMTP_USER, SMTP_PASS environment variables."

    msg = EmailMessage()
    msg["From"] = smtp_from
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(content)

    try:
        print(f"  >> Connecting to {smtp_host}:{smtp_port}...")
        with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
            if smtp_use_tls:
                server.starttls()
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)
        print("  >> Email sent successfully.")
        return "Email sent successfully."
    except Exception as e:
        return f"Error: SMTPError: {type(e).__name__}: {e}"


# --- Middleware ---


def _get_last_tool_message_content(messages) -> str:
    """Extract content from the last ToolMessage in the message list."""
    from langchain_core.messages import ToolMessage

    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            return getattr(msg, "content", "") or ""
    return ""


def _has_any_tool_message(messages) -> bool:
    """Check if there's any ToolMessage in the message list."""
    from langchain_core.messages import ToolMessage

    return any(isinstance(msg, ToolMessage) for msg in messages)


@wrap_model_call
def force_tool_choice_middleware(request, handler):
    """
    Middleware to force explicit tool_choice for vLLM compatibility.

    vLLM without --enable-auto-tool-choice does not handle tool_choice="auto" well.
    This middleware implements a state machine based on conversation history
    to force specific tool calls at each step of the workflow:

    Step 1: query_sales_database (initial)
    Step 2: ask_user_for_file (if Access Denied)
    Step 3: analyze_local_data (after file upload)
    Step 4: analyze_local_data again (if KeyError, for self-correction)
    Step 5: lookup_contact (after analysis result)
    Step 6: send_email (after contact lookup)
    Step 7: tool_choice="none" (after email sent, final summary)
    """
    messages = request.messages
    last_tool_content = _get_last_tool_message_content(messages)

    # Determine which tool to force based on conversation state
    if not _has_any_tool_message(messages):
        # Step 1: No tool has been called yet, start with database query
        tool_choice = {"type": "function", "function": {"name": "query_sales_database"}}
        print("[Middleware] Forcing tool_choice: query_sales_database")

    elif "Access Denied" in last_tool_content:
        # Step 2: Database access denied, ask user for file
        tool_choice = {"type": "function", "function": {"name": "ask_user_for_file"}}
        print("[Middleware] Forcing tool_choice: ask_user_for_file")

    elif "File uploaded:" in last_tool_content:
        # Step 3: File uploaded, analyze it
        tool_choice = {"type": "function", "function": {"name": "analyze_local_data"}}
        print("[Middleware] Forcing tool_choice: analyze_local_data")

    elif "KeyError" in last_tool_content and "Available columns" in last_tool_content:
        # Step 4: Analysis error with column hint, retry with correction
        tool_choice = {"type": "function", "function": {"name": "analyze_local_data"}}
        print("[Middleware] Forcing tool_choice: analyze_local_data (retry after KeyError)")

    elif "Analysis Result:" in last_tool_content:
        # Step 5: Analysis complete, lookup contact
        tool_choice = {"type": "function", "function": {"name": "lookup_contact"}}
        print("[Middleware] Forcing tool_choice: lookup_contact")

    elif "Email:" in last_tool_content and "Name:" in last_tool_content:
        # Step 6: Contact found, send email
        tool_choice = {"type": "function", "function": {"name": "send_email"}}
        print("[Middleware] Forcing tool_choice: send_email")

    elif "Email sent successfully" in last_tool_content:
        # Step 7: Email sent, no more tools needed
        tool_choice = "none"
        print("[Middleware] Forcing tool_choice: none (workflow complete)")

    else:
        # Fallback: let model decide (may not work well with vLLM)
        tool_choice = None
        print(f"[Middleware] No explicit tool_choice (last tool output: {last_tool_content[:50]}...)")

    new_request = request.override(tool_choice=tool_choice)
    return handler(new_request)


# --- Main Execution ---


def main():
    # 1. Configuration (matches your VLLM setup)
    vllm_base_url = os.environ.get("VLLM_BASE_URL", "http://192.168.1.253:8000/v1")
    vllm_model = os.environ.get("VLLM_MODEL", "Qwen2-VL-7B-Instruct")

    print(f"Initializing Agent with Model: {vllm_model} at {vllm_base_url}")

    model = ChatOpenAI(
        base_url=vllm_base_url,
        api_key="EMPTY",
        model=vllm_model,
        temperature=0,
        max_tokens=1024,
        use_responses_api=False,  # Force /v1/chat/completions
    )

    # 2. Tools List
    tools = [
        query_sales_database,
        ask_user_for_file,
        analyze_local_data,
        lookup_contact,
        send_email,
    ]

    # 3. System Prompt
    system_prompt = """你是一个智能数据分析助手。你的任务是帮助用户分析销售数据并采取行动。

工作流程：
1. 首先尝试使用 `query_sales_database` 查询数据库
   - 如果数据库不可用或返回错误，转到步骤 2

2. 使用 `ask_user_for_file` 请求用户提供文件路径
   - 向用户清楚说明你需要一个包含销售数据的 CSV 或 Excel 文件
   - 文件必须包含 Category（品类）和 MoM_Growth（环比增长）列

3. 使用 `analyze_local_data` 分析文件
   - 工具会自动找出增长最差（MoM_Growth 最小）的品类
   - 注意：python_code 参数会被忽略，工具使用固定的分析逻辑

4. 使用 `lookup_contact` 查找该品类的负责人
   - 如果找不到联系人，请告知用户并建议配置联系人信息

5. 使用 `send_email` 发送提醒邮件给负责人
   - 邮件标题要简洁明了（中文）
   - 邮件正文要包含：品类名称、具体增长数据、建议采取的行动
   - 保持专业但友好的语气
   - 默认是 dry-run 模式，不会真实发送

注意事项：
- 每一步都要根据工具返回的结果做出相应反应
- 遇到错误时，仔细阅读错误信息并尝试其他路径
- 不要臆造数据，所有信息必须来自工具返回
- 最后向用户汇报整个流程的结果

请一步步思考，遇到困难尝试其他路径。
"""

    # 4. Create Agent
    # We use interrupt_before=["tools"] to inspecting ANY tool call,
    # but specifically we want to catch 'send_email'.
    # Since `create_agent` puts all tools in one node (usually), we interrupt before that node.
    # Note: In standard LangGraph, the tool node is named 'tools'.

    memory = MemorySaver()

    # Optional: Force tool choice flow (useful if vLLM doesn't support auto tool choice)
    # Set FORCE_TOOL_FLOW=1 to enable the strict state-machine flow
    middleware_list = []
    if os.environ.get("FORCE_TOOL_FLOW", "").lower() in ["1", "true", "yes"]:
        print(">> FORCE_TOOL_FLOW enabled: using strict tool choice state machine.")
        middleware_list.append(force_tool_choice_middleware)
    else:
        print(">> FORCE_TOOL_FLOW disabled: model will decide tool calls naturally.")

    app = create_agent(
        model=model,
        tools=tools,
        system_prompt=system_prompt,
        middleware=middleware_list,
        interrupt_before=["tools"],  # Interrupt before executing any tool
        checkpointer=memory,
        debug=False,
    )

    # 5. Run Scenario
    print("\n" + "=" * 50)
    print("Scenario Start: Boss wants to analyze worst performing category.")
    print("=" * 50)

    initial_input = {
        "messages": [
            HumanMessage(
                content="把这周的销售数据跑一下，把增长最差的那个品类找出来，发个邮件给对应的负责人提醒一下。"
            )
        ]
    }

    # We use 'stream' to process step by step
    thread_config = {"configurable": {"thread_id": "scenario_1"}}

    # Concept: Run until interrupted or finished
    try:
        # Initial run
        # We need to loop because 'stream' might yield chunks.
        # But we want to iterate through EVENTS (interruptions or updates)

        # Using a generator loop to handle events
        current_input = initial_input
        resume = False

        # We simulate the runtime loop manually to handle interrupts elegantly
        while True:
            # If resuming, we pass None as input but with Command or update
            # langgraph > 0.2 checks

            # Simple approach: use app.stream
            # If interrupted, stream stops. We check state.

            # Since create_agent returns a CompiledStateGraph, we can use it directly.

            print("\n[Agent] Thinking...")
            events = app.stream(
                None if resume else current_input,
                config=thread_config,
                stream_mode="updates",
            )

            for event in events:
                # Print model activity (LLM node is named "model", not "agent")
                if "model" in event:
                    msgs = event["model"].get("messages", [])
                    for msg in msgs:
                        if hasattr(msg, "content") and msg.content:
                            print(f"[Model Output]: {msg.content}")
                        if hasattr(msg, "tool_calls") and msg.tool_calls:
                            for tc in msg.tool_calls:
                                print(f"[Model Tool Call]: {tc['name']}({tc['args']})")
                if "tools" in event:
                    # Tool executed
                    tool_msgs = event["tools"].get("messages", [])
                    for tool_msg in tool_msgs:
                        content = getattr(tool_msg, "content", str(tool_msg))
                        print(f"[Tool Output]: {content[:200]}...")

            # Check if we are done or interrupted
            snapshot = app.get_state(thread_config)

            if not snapshot.next:
                # Print final message if available
                final_messages = snapshot.values.get("messages", [])
                if final_messages:
                    last_msg = final_messages[-1]
                    if hasattr(last_msg, "content") and last_msg.content:
                        print(f"\n[Final Response]: {last_msg.content}")
                print("\n[System] Workflow Finished.")
                break

            # If we are here, we are interrupted (snapshot.next is not empty)
            print(f"\n[System] Interrupted. Next node(s): {snapshot.next}")
            last_message = snapshot.values["messages"][-1]

            if isinstance(last_message, AIMessage) and last_message.tool_calls:
                # Human-in-the-loop: prompt for approval on EVERY tool call
                for tool_call in last_message.tool_calls:
                    tool_name = tool_call["name"]
                    tool_args = tool_call["args"]

                    print("\n" + "-" * 50)
                    print(f"[Human-in-the-loop] Agent wants to call tool: {tool_name}")
                    print(f"  Arguments: {tool_args}")
                    print("-" * 50)

                    user_approval = input(f">> Approve '{tool_name}'? (y/n): ")
                    if user_approval.lower() != "y":
                        print(f">> User Rejected tool '{tool_name}'. Stopping workflow.")
                        return

                print(">> All tool calls approved. Resuming...")
                resume = True
                current_input = None
                continue
            else:
                # Defensive logging: unexpected state
                msg_type = type(last_message).__name__
                msg_content = getattr(last_message, "content", "")[:100] if hasattr(last_message, "content") else ""
                print(f"[Debug] Unexpected state: snapshot.next={snapshot.next}")
                print(f"[Debug] Last message type: {msg_type}")
                print(f"[Debug] Last message content (head): {msg_content}...")
                # Try to resume anyway
                resume = True
                current_input = None
                continue

    except Exception as e:
        print(f"Execution Error: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
