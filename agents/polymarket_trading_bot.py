#!/usr/bin/env python3
"""
polymarket_trading_bot.py - Multi-Agent Polymarket Trading Bot

Based on s09 (Agent Teams) + s10 (Team Protocols).

4 persistent agents coordinated through JSONL mailboxes:

    Lead (orchestrator)
      ├── scanner     -- polls Polymarket API, finds opportunities
      ├── strategist  -- evaluates signals, sizes positions, decides trades
      ├── monitor     -- tracks open positions, P&L, risk thresholds
      └── maintainer  -- executes orders, confirms fills, handles errors

    Message flow:
    ┌──────────┐  opportunity   ┌─────────────┐  trade_decision  ┌─────────────┐
    │ scanner  │ ─────────────> │ strategist  │ ───────────────> │ maintainer  │
    └──────────┘                └─────────────┘                  └─────────────┘
                                  ^                                     │
                                  │ risk_alert                          │ position_update
                                ┌─┴───────────┐                        │
                                │  monitor    │ <──────────────────────┘
                                └─────────────┘

    .trading/
      config.json           <- team roster + statuses
      inbox/
        scanner.jsonl
        strategist.jsonl
        monitor.jsonl
        maintainer.jsonl
        lead.jsonl
      state/
        positions.json      <- shared position state
        portfolio.json      <- portfolio summary

Usage:
    python agents/polymarket_trading_bot.py

    Commands:
      /team     - show team roster
      /inbox    - check lead inbox
      /pos      - show current positions
      /port     - show portfolio summary
      q/exit    - quit
"""

import json
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv(override=True)
if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

WORKDIR = Path.cwd()
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]

TRADING_DIR = WORKDIR / ".trading"
INBOX_DIR = TRADING_DIR / "inbox"
STATE_DIR = TRADING_DIR / "state"

SYSTEM = (
    f"You are the lead orchestrator of a Polymarket trading bot at {WORKDIR}. "
    "You manage 4 teammates: scanner, strategist, monitor, maintainer. "
    "Spawn them with specific prompts, coordinate via inboxes, "
    "and review trade plans before execution. "
    "Use plan_approval to approve/reject strategist trade plans."
)

VALID_MSG_TYPES = {
    "message",
    "broadcast",
    "opportunity",       # scanner -> strategist
    "risk_alert",        # monitor -> strategist
    "trade_decision",    # strategist -> maintainer
    "position_update",   # maintainer -> monitor
    "plan_approval_request",
    "plan_approval_response",
    "shutdown_request",
    "shutdown_response",
}

# -- Request trackers --
plan_requests = {}
shutdown_requests = {}
_tracker_lock = threading.Lock()


# ============================================================
# Shared State: positions + portfolio (file-based, thread-safe)
# ============================================================
_state_lock = threading.Lock()


def _read_state(filename: str) -> dict:
    path = STATE_DIR / filename
    if path.exists():
        return json.loads(path.read_text())
    return {}


def _write_state(filename: str, data: dict):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    (STATE_DIR / filename).write_text(json.dumps(data, indent=2))


def get_positions() -> dict:
    with _state_lock:
        return _read_state("positions.json")


def update_position(market_id: str, position: dict) -> str:
    with _state_lock:
        positions = _read_state("positions.json")
        if position.get("shares", 0) == 0:
            positions.pop(market_id, None)
        else:
            positions[market_id] = position
        _write_state("positions.json", positions)
    return f"Position updated: {market_id}"


def get_portfolio() -> dict:
    with _state_lock:
        return _read_state("portfolio.json")


def update_portfolio(data: dict) -> str:
    with _state_lock:
        _write_state("portfolio.json", data)
    return "Portfolio updated"


# ============================================================
# MessageBus: JSONL inbox per agent (from s09)
# ============================================================
class MessageBus:
    def __init__(self, inbox_dir: Path):
        self.dir = inbox_dir
        self.dir.mkdir(parents=True, exist_ok=True)

    def send(self, sender: str, to: str, content: str,
             msg_type: str = "message", extra: dict = None) -> str:
        if msg_type not in VALID_MSG_TYPES:
            return f"Error: Invalid type '{msg_type}'. Valid: {VALID_MSG_TYPES}"
        msg = {
            "type": msg_type,
            "from": sender,
            "content": content,
            "timestamp": time.time(),
        }
        if extra:
            msg.update(extra)
        inbox_path = self.dir / f"{to}.jsonl"
        with open(inbox_path, "a") as f:
            f.write(json.dumps(msg) + "\n")
        return f"Sent {msg_type} to {to}"

    def read_inbox(self, name: str) -> list:
        inbox_path = self.dir / f"{name}.jsonl"
        if not inbox_path.exists():
            return []
        messages = []
        for line in inbox_path.read_text().strip().splitlines():
            if line:
                messages.append(json.loads(line))
        inbox_path.write_text("")  # drain
        return messages

    def broadcast(self, sender: str, content: str, teammates: list) -> str:
        count = 0
        for name in teammates:
            if name != sender:
                self.send(sender, name, content, "broadcast")
                count += 1
        return f"Broadcast to {count} teammates"


BUS = MessageBus(INBOX_DIR)


# ============================================================
# TeammateManager: persistent agents with trading-specific tools
# ============================================================
class TeammateManager:
    def __init__(self, team_dir: Path):
        self.dir = team_dir
        self.dir.mkdir(exist_ok=True)
        self.config_path = self.dir / "config.json"
        self.config = self._load_config()
        self.threads = {}

    def _load_config(self) -> dict:
        if self.config_path.exists():
            return json.loads(self.config_path.read_text())
        return {"team_name": "polymarket_bot", "members": []}

    def _save_config(self):
        self.config_path.write_text(json.dumps(self.config, indent=2))

    def _find_member(self, name: str) -> dict:
        for m in self.config["members"]:
            if m["name"] == name:
                return m
        return None

    def spawn(self, name: str, role: str, prompt: str) -> str:
        member = self._find_member(name)
        if member:
            if member["status"] not in ("idle", "shutdown"):
                return f"Error: '{name}' is currently {member['status']}"
            member["status"] = "working"
            member["role"] = role
        else:
            member = {"name": name, "role": role, "status": "working"}
            self.config["members"].append(member)
        self._save_config()
        thread = threading.Thread(
            target=self._teammate_loop,
            args=(name, role, prompt),
            daemon=True,
        )
        self.threads[name] = thread
        thread.start()
        return f"Spawned '{name}' (role: {role})"

    def _teammate_loop(self, name: str, role: str, prompt: str):
        sys_prompt = self._system_prompt(name, role)
        messages = [{"role": "user", "content": prompt}]
        tools = self._tools_for_role(role)
        should_exit = False

        for _ in range(200):  # higher limit for long-running trading agents
            # Check inbox before each iteration
            inbox = BUS.read_inbox(name)
            for msg in inbox:
                messages.append({"role": "user", "content": json.dumps(msg)})

            if should_exit:
                break

            try:
                response = client.messages.create(
                    model=MODEL,
                    system=sys_prompt,
                    messages=messages,
                    tools=tools,
                    max_tokens=8000,
                )
            except Exception as e:
                print(f"  [{name}] Error: {e}")
                break

            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason != "tool_use":
                # Agent finished its current task, go idle but stay alive
                # In a real bot, you'd sleep then re-check inbox
                break

            results = []
            for block in response.content:
                if block.type == "tool_use":
                    output = self._exec(name, role, block.name, block.input)
                    print(f"  [{name}] {block.name}: {str(output)[:120]}")
                    results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": str(output),
                    })
                    if block.name == "shutdown_response" and block.input.get("approve"):
                        should_exit = True
            messages.append({"role": "user", "content": results})

        member = self._find_member(name)
        if member:
            member["status"] = "shutdown" if should_exit else "idle"
            self._save_config()

    def _system_prompt(self, name: str, role: str) -> str:
        prompts = {
            "market_scanner": (
                f"You are '{name}', a Polymarket market scanner. "
                "Your job: poll markets, identify mispriced opportunities, "
                "and send structured opportunity signals to the strategist. "
                "Use send_message with msg_type='opportunity' to alert the strategist. "
                "Include: market_id, question, current_price, your_estimated_fair_value, edge, volume."
            ),
            "trade_strategist": (
                f"You are '{name}', a trading strategist. "
                "You receive opportunity signals from the scanner and risk alerts from the monitor. "
                "Evaluate each signal: check edge, correlation with existing positions, portfolio exposure. "
                "Use get_positions and get_portfolio to assess current state. "
                "When you decide to trade, submit a plan via plan_approval, then "
                "send trade_decision to the maintainer with: market_id, side (YES/NO), shares, max_price. "
                "NEVER send a trade_decision without plan approval from lead."
            ),
            "position_monitor": (
                f"You are '{name}', a position monitor. "
                "Track all open positions via get_positions. "
                "Check for: P&L thresholds, exposure limits, market movements. "
                "Send risk_alert to the strategist when thresholds are breached. "
                "Include: market_id, current_price, unrealized_pnl, reason."
            ),
            "order_executor": (
                f"You are '{name}', an order executor (maintainer). "
                "You receive trade_decision messages from the strategist. "
                "Execute orders via the Polymarket API (use bash + curl). "
                "After execution, update positions via update_position and "
                "send position_update to the monitor. "
                "Include: market_id, side, shares, fill_price, status."
            ),
        }
        return prompts.get(role, f"You are '{name}', role: {role}.")

    def _exec(self, sender: str, role: str, tool_name: str, args: dict) -> str:
        # Base tools
        if tool_name == "bash":
            return _run_bash(args["command"])
        if tool_name == "read_file":
            return _run_read(args["path"])
        if tool_name == "write_file":
            return _run_write(args["path"], args["content"])

        # Communication tools
        if tool_name == "send_message":
            return BUS.send(
                sender, args["to"], args["content"],
                args.get("msg_type", "message"),
            )
        if tool_name == "read_inbox":
            return json.dumps(BUS.read_inbox(sender), indent=2)

        # Trading state tools
        if tool_name == "get_positions":
            return json.dumps(get_positions(), indent=2)
        if tool_name == "get_portfolio":
            return json.dumps(get_portfolio(), indent=2)
        if tool_name == "update_position":
            return update_position(args["market_id"], args["position"])
        if tool_name == "update_portfolio":
            return update_portfolio(args["data"])

        # Protocol tools
        if tool_name == "plan_approval":
            req_id = str(uuid.uuid4())[:8]
            with _tracker_lock:
                plan_requests[req_id] = {
                    "from": sender, "plan": args["plan"], "status": "pending",
                }
            BUS.send(
                sender, "lead", args["plan"], "plan_approval_request",
                {"request_id": req_id, "plan": args["plan"]},
            )
            return f"Plan submitted (request_id={req_id}). Waiting for lead approval."

        if tool_name == "shutdown_response":
            req_id = args["request_id"]
            approve = args["approve"]
            with _tracker_lock:
                if req_id in shutdown_requests:
                    shutdown_requests[req_id]["status"] = "approved" if approve else "rejected"
            BUS.send(
                sender, "lead", args.get("reason", ""),
                "shutdown_response", {"request_id": req_id, "approve": approve},
            )
            return f"Shutdown {'approved' if approve else 'rejected'}"

        return f"Unknown tool: {tool_name}"

    def _tools_for_role(self, role: str) -> list:
        """Each role gets base tools + role-specific tools."""
        base = [
            {"name": "bash", "description": "Run a shell command (e.g., curl for Polymarket API).",
             "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
            {"name": "read_file", "description": "Read file contents.",
             "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
            {"name": "write_file", "description": "Write content to file.",
             "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
            {"name": "send_message", "description": "Send message to a teammate inbox.",
             "input_schema": {"type": "object", "properties": {
                 "to": {"type": "string", "description": "Teammate name: scanner, strategist, monitor, maintainer, or lead"},
                 "content": {"type": "string"},
                 "msg_type": {"type": "string", "enum": list(VALID_MSG_TYPES)},
             }, "required": ["to", "content"]}},
            {"name": "read_inbox", "description": "Read and drain your inbox.",
             "input_schema": {"type": "object", "properties": {}}},
            {"name": "shutdown_response", "description": "Respond to a shutdown request.",
             "input_schema": {"type": "object", "properties": {
                 "request_id": {"type": "string"},
                 "approve": {"type": "boolean"},
                 "reason": {"type": "string"},
             }, "required": ["request_id", "approve"]}},
        ]

        # Role-specific tools
        if role == "market_scanner":
            # Scanner just needs base tools -- it polls via bash/curl
            pass

        elif role == "trade_strategist":
            base += [
                {"name": "get_positions", "description": "Get all current open positions.",
                 "input_schema": {"type": "object", "properties": {}}},
                {"name": "get_portfolio", "description": "Get portfolio summary (balance, exposure, P&L).",
                 "input_schema": {"type": "object", "properties": {}}},
                {"name": "plan_approval", "description": "Submit a trade plan for lead approval before executing.",
                 "input_schema": {"type": "object", "properties": {"plan": {"type": "string"}}, "required": ["plan"]}},
            ]

        elif role == "position_monitor":
            base += [
                {"name": "get_positions", "description": "Get all current open positions.",
                 "input_schema": {"type": "object", "properties": {}}},
                {"name": "get_portfolio", "description": "Get portfolio summary.",
                 "input_schema": {"type": "object", "properties": {}}},
            ]

        elif role == "order_executor":
            base += [
                {"name": "get_positions", "description": "Get current positions.",
                 "input_schema": {"type": "object", "properties": {}}},
                {"name": "update_position", "description": "Update a position after order fill.",
                 "input_schema": {"type": "object", "properties": {
                     "market_id": {"type": "string"},
                     "position": {"type": "object", "description": "Position data: {side, shares, avg_price, market_question}"},
                 }, "required": ["market_id", "position"]}},
                {"name": "update_portfolio", "description": "Update portfolio summary.",
                 "input_schema": {"type": "object", "properties": {
                     "data": {"type": "object", "description": "Portfolio data: {balance, total_exposure, unrealized_pnl}"},
                 }, "required": ["data"]}},
            ]

        return base

    def list_all(self) -> str:
        if not self.config["members"]:
            return "No teammates."
        lines = [f"Team: {self.config['team_name']}"]
        for m in self.config["members"]:
            lines.append(f"  {m['name']} ({m['role']}): {m['status']}")
        return "\n".join(lines)

    def member_names(self) -> list:
        return [m["name"] for m in self.config["members"]]


TEAM = TeammateManager(TRADING_DIR)


# ============================================================
# Base tool implementations
# ============================================================
def _safe_path(p: str) -> Path:
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path


def _run_bash(command: str) -> str:
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        r = subprocess.run(
            command, shell=True, cwd=WORKDIR,
            capture_output=True, text=True, timeout=120,
        )
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"


def _run_read(path: str) -> str:
    try:
        return _safe_path(path).read_text()[:50000]
    except Exception as e:
        return f"Error: {e}"


def _run_write(path: str, content: str) -> str:
    try:
        fp = _safe_path(path)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content)
        return f"Wrote {len(content)} bytes"
    except Exception as e:
        return f"Error: {e}"


# ============================================================
# Lead protocol handlers
# ============================================================
def handle_shutdown_request(teammate: str) -> str:
    req_id = str(uuid.uuid4())[:8]
    with _tracker_lock:
        shutdown_requests[req_id] = {"target": teammate, "status": "pending"}
    BUS.send(
        "lead", teammate, "Please shut down gracefully.",
        "shutdown_request", {"request_id": req_id},
    )
    return f"Shutdown request {req_id} sent to '{teammate}' (status: pending)"


def handle_plan_review(request_id: str, approve: bool, feedback: str = "") -> str:
    with _tracker_lock:
        req = plan_requests.get(request_id)
    if not req:
        return f"Error: Unknown plan request_id '{request_id}'"
    with _tracker_lock:
        req["status"] = "approved" if approve else "rejected"
    BUS.send(
        "lead", req["from"], feedback, "plan_approval_response",
        {"request_id": request_id, "approve": approve, "feedback": feedback},
    )
    return f"Plan {req['status']} for '{req['from']}'"


# ============================================================
# Lead tool dispatch (12 tools)
# ============================================================
TOOL_HANDLERS = {
    "bash":              lambda **kw: _run_bash(kw["command"]),
    "read_file":         lambda **kw: _run_read(kw["path"]),
    "write_file":        lambda **kw: _run_write(kw["path"], kw["content"]),
    "spawn_teammate":    lambda **kw: TEAM.spawn(kw["name"], kw["role"], kw["prompt"]),
    "list_teammates":    lambda **kw: TEAM.list_all(),
    "send_message":      lambda **kw: BUS.send("lead", kw["to"], kw["content"], kw.get("msg_type", "message")),
    "read_inbox":        lambda **kw: json.dumps(BUS.read_inbox("lead"), indent=2),
    "broadcast":         lambda **kw: BUS.broadcast("lead", kw["content"], TEAM.member_names()),
    "get_positions":     lambda **kw: json.dumps(get_positions(), indent=2),
    "get_portfolio":     lambda **kw: json.dumps(get_portfolio(), indent=2),
    "shutdown_request":  lambda **kw: handle_shutdown_request(kw["teammate"]),
    "plan_approval":     lambda **kw: handle_plan_review(kw["request_id"], kw["approve"], kw.get("feedback", "")),
}

TOOLS = [
    {"name": "bash", "description": "Run a shell command.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "read_file", "description": "Read file contents.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "write_file", "description": "Write content to file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "spawn_teammate", "description": "Spawn a persistent trading agent.",
     "input_schema": {"type": "object", "properties": {
         "name": {"type": "string", "description": "Agent name: scanner, strategist, monitor, or maintainer"},
         "role": {"type": "string", "description": "Role: market_scanner, trade_strategist, position_monitor, or order_executor"},
         "prompt": {"type": "string", "description": "Initial task prompt for the agent"},
     }, "required": ["name", "role", "prompt"]}},
    {"name": "list_teammates", "description": "List all trading agents with status.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "send_message", "description": "Send a message to a trading agent.",
     "input_schema": {"type": "object", "properties": {
         "to": {"type": "string"},
         "content": {"type": "string"},
         "msg_type": {"type": "string", "enum": list(VALID_MSG_TYPES)},
     }, "required": ["to", "content"]}},
    {"name": "read_inbox", "description": "Read and drain the lead's inbox.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "broadcast", "description": "Send a message to all trading agents.",
     "input_schema": {"type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"]}},
    {"name": "get_positions", "description": "View all current open positions.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_portfolio", "description": "View portfolio summary.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "shutdown_request", "description": "Request a trading agent to shut down gracefully.",
     "input_schema": {"type": "object", "properties": {"teammate": {"type": "string"}}, "required": ["teammate"]}},
    {"name": "plan_approval", "description": "Approve or reject a strategist's trade plan.",
     "input_schema": {"type": "object", "properties": {
         "request_id": {"type": "string"},
         "approve": {"type": "boolean"},
         "feedback": {"type": "string"},
     }, "required": ["request_id", "approve"]}},
]


# ============================================================
# Lead agent loop
# ============================================================
def agent_loop(messages: list):
    while True:
        inbox = BUS.read_inbox("lead")
        if inbox:
            messages.append({
                "role": "user",
                "content": f"<inbox>{json.dumps(inbox, indent=2)}</inbox>",
            })
        response = client.messages.create(
            model=MODEL,
            system=SYSTEM,
            messages=messages,
            tools=TOOLS,
            max_tokens=8000,
        )
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "tool_use":
            return
        results = []
        for block in response.content:
            if block.type == "tool_use":
                handler = TOOL_HANDLERS.get(block.name)
                try:
                    output = handler(**block.input) if handler else f"Unknown tool: {block.name}"
                except Exception as e:
                    output = f"Error: {e}"
                print(f"> {block.name}:")
                print(str(output)[:200])
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": str(output),
                })
        messages.append({"role": "user", "content": results})


# ============================================================
# Main REPL
# ============================================================
if __name__ == "__main__":
    # Initialize state directory
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    if not (STATE_DIR / "positions.json").exists():
        _write_state("positions.json", {})
    if not (STATE_DIR / "portfolio.json").exists():
        _write_state("portfolio.json", {"balance": 1000.0, "total_exposure": 0.0, "unrealized_pnl": 0.0})

    print("Polymarket Trading Bot (based on s09 Agent Teams)")
    print("Commands: /team /inbox /pos /port | q to quit")
    print()

    history = []
    while True:
        try:
            query = input("\033[33mtrading >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit", ""):
            break
        if query.strip() == "/team":
            print(TEAM.list_all())
            continue
        if query.strip() == "/inbox":
            print(json.dumps(BUS.read_inbox("lead"), indent=2))
            continue
        if query.strip() == "/pos":
            print(json.dumps(get_positions(), indent=2))
            continue
        if query.strip() == "/port":
            print(json.dumps(get_portfolio(), indent=2))
            continue
        history.append({"role": "user", "content": query})
        agent_loop(history)
        response_content = history[-1]["content"]
        if isinstance(response_content, list):
            for block in response_content:
                if hasattr(block, "text"):
                    print(block.text)
        print()
