import json
import sys
from typing import Any, Dict

try:
    from .core import PsiSeamAnalyzer
except ImportError:
    from core import PsiSeamAnalyzer  # type: ignore

# Multi-session registry keyed by session_id
_SESSIONS: Dict[str, PsiSeamAnalyzer] = {}


def _get_analyzer(session_id: str, profile: str = "STANDARD") -> PsiSeamAnalyzer:
    if session_id not in _SESSIONS:
        _SESSIONS[session_id] = PsiSeamAnalyzer(profile=profile)
    return _SESSIONS[session_id]


TOOLS = [
    {
        "name": "psiseam_evaluate_gate",
        "description": (
            "Evaluate live LLM agent telemetry using the Psi = M * R^2 quadratic state-evolution law "
            "to determine whether working memory should preserve flow, expand aperture, cut an episode "
            "boundary, or trigger a Layer 5 Seam quarantine reset."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": "Unique agent session identifier (defaults to 'default').",
                },
                "profile": {
                    "type": "string",
                    "enum": ["TIGHT", "STANDARD", "WIDE"],
                    "description": "Kernel boundary tightness profile (defaults to 'STANDARD').",
                },
                "tokens_per_sec": {
                    "type": "number",
                    "description": "Generation throughput in tokens/sec (maps to Momentum M).",
                },
                "mean_token_prob": {
                    "type": "number",
                    "description": "Average token probability/confidence in [0, 1] (maps to Balance B).",
                },
                "token_entropy": {
                    "type": "number",
                    "description": "Predictive surprise/entropy of generated tokens (maps to Change C).",
                },
                "reasoning_variance": {
                    "type": "number",
                    "description": "Variance across reasoning steps (defaults to 0.05).",
                },
                "task_shift": {
                    "type": "boolean",
                    "description": "True when the agent pivots to a new sub-goal (defaults to false).",
                },
                "seam_perturbation": {
                    "type": "number",
                    "description": "Optional drift perturbation applied to the 0.0001 Seam (defaults to 0.0).",
                },
            },
            "required": ["tokens_per_sec", "mean_token_prob", "token_entropy"],
        },
    },
    {
        "name": "psiseam_reset_session",
        "description": "Reset a PsiSeam session back to 0.3333 equilibrium parity and 0.0001 Seam seed.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": "Session identifier to reset (defaults to 'default').",
                },
                "profile": {
                    "type": "string",
                    "enum": ["TIGHT", "STANDARD", "WIDE"],
                    "description": "Kernel profile for the fresh session (defaults to 'STANDARD').",
                },
            },
        },
    },
]


def _handle_tool_call(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    session_id = str(args.get("session_id", "default"))
    profile = str(args.get("profile", "STANDARD"))

    if name == "psiseam_reset_session":
        _SESSIONS[session_id] = PsiSeamAnalyzer(profile=profile)
        return {
            "status": "reset",
            "session_id": session_id,
            "profile": profile,
            "weights": {"E": 0.3333, "B": 0.3333, "C": 0.3333, "O": 0.0001},
            "psi": 0.3333,
        }

    if name == "psiseam_evaluate_gate":
        analyzer = _get_analyzer(session_id, profile=profile)
        report = analyzer.process_llm_step(
            tokens_per_sec=float(args.get("tokens_per_sec", 60.0)),
            mean_token_prob=float(args.get("mean_token_prob", 0.85)),
            token_entropy=float(args.get("token_entropy", 0.90)),
            reasoning_variance=float(args.get("reasoning_variance", 0.05)),
            task_shift=bool(args.get("task_shift", False)),
            seam_perturbation=float(args.get("seam_perturbation", 0.0)),
        )
        report["session_id"] = session_id
        return report

    raise ValueError(f"Unknown tool: {name}")


def _send_response(msg_id: Any, result: Dict[str, Any]) -> None:
    payload = {"jsonrpc": "2.0", "id": msg_id, "result": result}
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _send_error(msg_id: Any, code: int, message: str) -> None:
    payload = {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def main() -> None:
    """Stdio JSON-RPC entry point registered for `psiseam-mcp`."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            sys.stderr.write(f"[psiseam-mcp] JSON parse error: {exc}\n")
            sys.stderr.flush()
            continue

        msg_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        # Notifications do not expect a JSON-RPC response
        if msg_id is None:
            continue

        try:
            if method == "initialize":
                _send_response(
                    msg_id,
                    {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "psiseam-mcp", "version": "0.1.0"},
                    },
                )
            elif method == "ping":
                _send_response(msg_id, {})
            elif method == "tools/list":
                _send_response(msg_id, {"tools": TOOLS})
            elif method == "tools/call":
                tool_name = params.get("name", "")
                tool_args = params.get("arguments") or {}
                result_data = _handle_tool_call(tool_name, tool_args)
                _send_response(
                    msg_id,
                    {
                        "content": [{"type": "text", "text": json.dumps(result_data, indent=2)}],
                        "isError": False,
                    },
                )
            else:
                _send_error(msg_id, -32601, f"Method not found: {method}")
        except Exception as exc:
            _send_error(msg_id, -32603, str(exc))


if __name__ == "__main__":
    main()
