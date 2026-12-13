"""Direct HTTPS client for Google's remote Colab MCP endpoint.

Talks JSON-RPC to ``https://colaboratory.googleapis.com/mcp`` with ordinary
Google OAuth credentials, so it needs neither a Claude connector nor a
connection to the runtime itself: Google relays code to the runtime's kernel,
and the client only ever reaches ``colaboratory.googleapis.com``. (The Colab
CLI's own Jupyter websocket to ``*.prod.r.colab.dev`` failed from Claude's
cloud container on 2026-12-13; this route did not need it.)

Requirements: ``google-auth`` and ``requests``, and credentials whose scopes
include ``https://www.googleapis.com/auth/colaboratory``. By default the
client reads ``$GOOGLE_APPLICATION_CREDENTIALS``, else
``~/.config/colab-cli/adc.json`` (the file the Colab CLI's ADC mode uses),
else the standard ADC chain. Every call that reaches Colab's backend also
needs a quota project: a Google Cloud project of yours with the Colab API
(``colaboratory.googleapis.com``) enabled, passed as ``--quota-project`` or
``$COLAB_QUOTA_PROJECT``. Without one, ``initialize`` and ``tools/list``
work, but every tool call answers HTTP 403.

    python tools/colab/colab_http.py tools
    python tools/colab/colab_http.py call list_runtimes
    python tools/colab/colab_http.py call execute_code '{"runtime": "runtimes/ID", "code": "print(1)"}'

A transcript of every request and response can be appended to a JSONL file
(``--log``). Runtime proxy tokens and the quota project's ID are redacted
from it; nothing else is.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
import warnings
from typing import Any, Optional

ENDPOINT = "https://colaboratory.googleapis.com/mcp"
PROTOCOL_VERSION = "2025-06-18"
SCOPES = [
    "https://www.googleapis.com/auth/colaboratory",
    "https://www.googleapis.com/auth/userinfo.email",
]
REDACTED = "<redacted>"


def _redact(obj: Any, secrets: tuple[str, ...]) -> Any:
    """Copy of ``obj`` with runtime tokens and the given strings masked."""
    if isinstance(obj, dict):
        return {
            k: (REDACTED if k == "token" else _redact(v, secrets))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_redact(v, secrets) for v in obj]
    if isinstance(obj, str):
        if "\"token\"" in obj:  # tool results also carry their JSON as text
            try:
                return json.dumps(_redact(json.loads(obj), secrets), indent=2)
            except ValueError:
                pass
        for s in secrets:
            if s:
                obj = obj.replace(s, "<quota-project>")
    return obj


class ToolResult:
    """Outcome of one ``tools/call``: the HTTP exchange and what it carried."""

    def __init__(self, tool, http_status, content_type, elapsed, sse_events,
                 message, transport_error=None):
        self.tool = tool
        self.http_status = http_status
        self.content_type = content_type
        self.elapsed = elapsed
        self.sse_events = sse_events
        self.message = message or {}
        self.transport_error = transport_error

    event_times: list = []

    @property
    def result(self) -> dict:
        return self.message.get("result") or {}

    @property
    def structured(self) -> dict:
        return self.result.get("structuredContent") or {}

    @property
    def is_error(self) -> bool:
        return bool((self.transport_error and not self.message) or "error" in self.message
                    or self.result.get("isError")
                    or (self.http_status or 0) >= 400)

    @property
    def error_text(self) -> str:
        if self.transport_error:
            return self.transport_error
        if "error" in self.message:
            return json.dumps(self.message["error"])
        texts = [c.get("text", "") for c in self.result.get("content", [])]
        return "\n".join(texts) if self.is_error else ""

    def summary(self) -> dict:
        return {"tool": self.tool, "http_status": self.http_status,
                "content_type": self.content_type,
                "elapsed_s": round(self.elapsed, 2),
                "sse_events": self.sse_events, "sse_event_times": self.event_times,
                "is_error": self.is_error,
                "error": self.error_text[:2000] or None}


class ColabHttp:
    def __init__(self, quota_project: Optional[str] = None,
                 credentials_file: Optional[str] = None,
                 log_path: Optional[str] = None):
        import google.auth
        from google.auth.transport.requests import AuthorizedSession

        path = (credentials_file or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
                or os.path.expanduser("~/.config/colab-cli/adc.json"))
        if os.path.exists(path):
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = path
        with warnings.catch_warnings():  # "no quota project" is set below
            warnings.simplefilter("ignore")
            creds, _ = google.auth.default(scopes=SCOPES)
        self.quota_project = quota_project or os.environ.get("COLAB_QUOTA_PROJECT")
        if self.quota_project:
            creds = creds.with_quota_project(self.quota_project)
        self.session = AuthorizedSession(creds)
        self.log_path = log_path
        self._initialized = False

    # -- transport ---------------------------------------------------------

    def _log(self, record: dict) -> None:
        if self.log_path:
            record = _redact(record, (self.quota_project or "",))
            with open(self.log_path, "a") as f:
                f.write(json.dumps(record) + "\n")

    def rpc(self, method: str, params: Optional[dict] = None,
            notify: bool = False, timeout: float = 900.0) -> dict:
        """POST one JSON-RPC message and read the reply as it streams.

        Returns a dict: ``status``, ``content_type``, ``message`` (the reply
        with this request's id, else the last message), ``events`` (each SSE
        message with its arrival time in seconds after the POST), and
        ``transport_error`` when the connection failed or ended early; what
        arrived before the failure is kept.
        """
        body: dict = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        if not notify:
            body["id"] = uuid.uuid4().hex
        headers = {"Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream",
                   "MCP-Protocol-Version": PROTOCOL_VERSION}
        t0 = time.time()
        self._log({"t": t0, "dir": "request", "body": body})
        out: dict = {"status": None, "content_type": None, "message": None,
                     "events": None, "transport_error": None}
        try:
            r = self.session.post(ENDPOINT, json=body, headers=headers,
                                  timeout=timeout, stream=True)
            out["status"] = r.status_code
            out["content_type"] = ctype = r.headers.get("content-type", "")
            if ctype.startswith("text/event-stream"):
                out["events"] = events = []
                for line in r.iter_lines(decode_unicode=True):
                    if line and line.startswith("data:") and line[5:].strip():
                        events.append({"t": round(time.time() - t0, 3),
                                       "message": json.loads(line[5:])})
            else:
                text = r.text
                if text.strip():
                    try:
                        out["message"] = json.loads(text)
                    except ValueError:
                        out["message"] = {"error": {"non_json_body": text[:2000]}}
        except Exception as exc:  # connection reset, read timeout, ...
            out["transport_error"] = f"{type(exc).__name__}: {exc}"
        if out["events"]:
            msgs = [e["message"] for e in out["events"]]
            replies = [m for m in msgs if m.get("id") == body.get("id")]
            out["message"] = (replies or msgs)[-1]
        self._log({"t": time.time(), "dir": "response", "elapsed_s": time.time() - t0,
                   "http_status": out["status"], "content_type": out["content_type"],
                   "transport_error": out["transport_error"],
                   "sse_event_times": [e["t"] for e in out["events"] or []],
                   "sse_methods": [e["message"].get("method", "reply")
                                   for e in out["events"] or []],
                   "body": out["message"]})
        return out

    def initialize(self) -> dict:
        msg = self.rpc("initialize", {
            "protocolVersion": PROTOCOL_VERSION, "capabilities": {},
            "clientInfo": {"name": "palintropos-colab-http", "version": "1"}})
        self.rpc("notifications/initialized", notify=True)
        self._initialized = True
        return (msg["message"] or {}).get("result", {})

    def list_tools(self) -> list:
        if not self._initialized:
            self.initialize()
        msg = self.rpc("tools/list", {})["message"]
        return (msg or {}).get("result", {}).get("tools", [])

    def call(self, tool: str, arguments: Optional[dict] = None,
             timeout: float = 900.0, progress_token: Optional[str] = None) -> ToolResult:
        """Call one tool. Transport failures are returned, not raised.

        With ``progress_token`` the request asks the server for
        ``notifications/progress`` events on the response stream.
        """
        if not self._initialized:
            self.initialize()
        params: dict = {"name": tool, "arguments": arguments or {}}
        if progress_token:
            params["_meta"] = {"progressToken": progress_token}
        t0 = time.time()
        o = self.rpc("tools/call", params, timeout=timeout)
        res = ToolResult(tool, o["status"], o["content_type"], time.time() - t0,
                         None if o["events"] is None else len(o["events"]),
                         o["message"], o["transport_error"])
        res.event_times = [e["t"] for e in o["events"] or []]
        return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--quota-project", help="Cloud project with the Colab API enabled "
                   "(default: $COLAB_QUOTA_PROJECT)")
    p.add_argument("--credentials", help="authorized_user or service-account JSON")
    p.add_argument("--log", help="append a redacted JSONL transcript here")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tools", help="list the endpoint's tools")
    c = sub.add_parser("call", help="call one tool")
    c.add_argument("tool")
    c.add_argument("arguments", nargs="?", default="{}", help="JSON object")
    c.add_argument("--timeout", type=float, default=900.0)
    a = p.parse_args(argv)
    client = ColabHttp(a.quota_project, a.credentials, a.log)
    if a.cmd == "tools":
        for t in client.list_tools():
            print(f"{t['name']}: {t.get('description', '').splitlines()[0]}")
        return 0
    res = client.call(a.tool, json.loads(a.arguments), timeout=a.timeout)
    out = res.structured or res.result or res.message
    print(json.dumps(_redact(out, (client.quota_project or "",)), indent=1))
    if res.is_error:
        print(json.dumps(res.summary()), file=sys.stderr)
    return 1 if res.is_error else 0


if __name__ == "__main__":
    sys.exit(main())
