#!/usr/bin/env python3
"""
web_harness.py — browser front-end for simple_harness.py.

Launched by `simple_harness.py --web`, which hands over the parsed args and the
system prompt. The agent loop is NOT reimplemented here: `run_turn()` drives
everything through a `Sink`, so this module only supplies a `WebSink` that turns
sink callbacks into Server-Sent Events, plus a small stdlib HTTP server and one
HTML page.

Security: the agent can run bash as your user, so the server binds to
127.0.0.1 by default and bash is confirmed unless you explicitly auto-approve.
Do not expose this port.
"""

import json
import os
import queue
import socket
import sys
import threading
import time
import urllib.parse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import simple_harness as sh

CONFIRM_TIMEOUT = 300.0   # seconds to wait for a human before auto-denying


# ---------------------------------------------------------------------------
# event bus
# ---------------------------------------------------------------------------

class Bus:
    """Fan-out of JSON-serialisable events to every connected SSE client.

    Deltas go to live subscribers only. Everything else is also appended to
    `items`, the replayable/renderable conversation log served by /state.
    """

    def __init__(self):
        self._subs = []          # list of queue.Queue
        self._lock = threading.Lock()
        self.items = []          # replayable log
        self._seq = 0

    def subscribe(self):
        q = queue.Queue(maxsize=1000)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q):
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def publish(self, event, data):
        """Broadcast to live subscribers. Returns the event id assigned."""
        with self._lock:
            self._seq += 1
            sid = self._seq
            subs = list(self._subs)
        payload = {"event": event, "id": sid, "data": data}
        for q in subs:
            try:
                q.put_nowait(payload)
            except queue.Full:
                pass        # a stuck client must not block the agent
        return sid

    def record(self, item):
        """Append a replayable item to the conversation log."""
        with self._lock:
            self.items.append(item)
        return item

    def snapshot_items(self):
        with self._lock:
            return list(self.items)

    def clear_items(self):
        with self._lock:
            self.items = []


# ---------------------------------------------------------------------------
# the sink the agent loop talks to
# ---------------------------------------------------------------------------

class WebSink(sh.Sink):
    """Turns harness callbacks into bus events.

    `confirm()` blocks the calling (agent) thread until the browser answers,
    because run_turn() expects a boolean and calls it synchronously.
    """

    def __init__(self, session):
        self.session = session
        self.bus = session.bus
        self._last_tool_args = None
        self._cur_reasoning = []

    def info(self, msg):
        text = str(msg)
        self.bus.record({"type": "info", "text": text})
        self.bus.publish("info", {"text": text})

    def delta(self, kind, text):
        # Honour the Stop button by aborting post_chat's streaming loop.
        if self.session.stop_requested:
            raise sh.StopRequest()
        if kind == "reasoning":
            self._cur_reasoning.append(text)
        self.bus.publish("delta", {"kind": kind, "text": text})

    def message(self, kind, text):
        # Authoritative text for the reply just streamed. Recorded so a
        # refresh restores both the reasoning and final text.
        reasoning = "".join(self._cur_reasoning).strip()
        self._cur_reasoning = []
        if text.strip() or reasoning:
            item = {
                "type": "assistant",
                "text": text,
                "reasoning": reasoning,
                "stats": self.session.last_stats,
            }
            self.bus.record(item)
        self.bus.publish("assistant", {
            "text": text,
            "reasoning": reasoning,
            "stats": self.session.last_stats,
        })

    def stats(self, d):
        self.session.last_stats = d
        self.bus.publish("stats", d)

    def tool_start(self, name, args):
        if self.session.stop_requested:
            raise sh.StopRequest()
        self._last_tool_args = args
        self.bus.publish("tool_start", {"name": name, "args": args})

    def tool_result(self, name, result):
        item = {
            "type": "tool",
            "name": name,
            "args": self._last_tool_args,
            "result": str(result),
        }
        self._last_tool_args = None
        self.bus.record(item)
        self.bus.publish("tool_result", item)

    def confirm(self, name, prompt):
        """Block until the browser answers (or we time out and deny)."""
        if self.session.stop_requested:
            raise sh.StopRequest()
        if not self.session.wants_confirm(name):
            return True
        pending = self.session.new_pending(name, prompt)
        ok = pending.wait(CONFIRM_TIMEOUT)
        # Ensure timed-out entries don't linger in /state.
        self.session.remove_pending(pending.cid)
        self.bus.publish("confirm_resolved", {"id": pending.cid, "allow": bool(ok)})
        if self.session.stop_requested:
            raise sh.StopRequest()
        return bool(ok)

    def done(self, ok):
        self.bus.publish("done", {"ok": bool(ok)})


# ---------------------------------------------------------------------------
# pending confirmation
# ---------------------------------------------------------------------------

class Pending:
    def __init__(self, cid, name, prompt):
        self.cid = cid
        self.name = name
        self.prompt = prompt
        self.event = threading.Event()
        self.allow = False

    def resolve(self, allow):
        self.allow = bool(allow)
        self.event.set()

    def wait(self, timeout):
        # Return the user's decision (False on deny OR timeout).
        if not self.event.wait(timeout):
            return False
        return self.allow


# ---------------------------------------------------------------------------
# session: history, stats, and the serialized agent thread
# ---------------------------------------------------------------------------

class Session:
    def __init__(self, args, system, host, port):
        self.args = args
        self.system = system
        self.host = host
        self.port = port
        self.bus = Bus()
        self.history = [{"role": "system", "content": system}]
        self.stats = sh.Stats()
        self.last_stats = None
        self.lock = threading.Lock()         # guards turn lifecycle & history
        self._pending_lock = threading.Lock() # guards pending confirmations
        self.busy = False
        self.stop_requested = False
        self.pending = OrderedDict()         # cid -> Pending
        self._cid = 0
        self.confirm_bash = True             # UI toggle (safe default)
        self.confirm_all = False

    # -- confirmations ---------------------------------------------------

    def wants_confirm(self, name):
        if name == "bash" and self.confirm_bash:
            return True
        return self.confirm_all

    def new_pending(self, name, prompt):
        with self._pending_lock:
            self._cid += 1
            cid = f"c{self._cid}"
            p = Pending(cid, name, prompt)
            self.pending[cid] = p
        self.bus.publish("confirm", {"id": cid, "name": name, "prompt": str(prompt)})
        return p

    def remove_pending(self, cid):
        with self._pending_lock:
            self.pending.pop(cid, None)

    def resolve_pending(self, cid, allow):
        with self._pending_lock:
            p = self.pending.pop(cid, None)
        if p is None:
            return False
        p.resolve(allow)
        return True

    def deny_all_pending(self, why):
        with self._pending_lock:
            items = list(self.pending.values())
            self.pending.clear()
        for p in items:
            p.resolve(False)

    # -- running ---------------------------------------------------------

    def start_turn(self, text):
        """Append a user message and run one agent turn on a worker thread."""
        with self.lock:
            if self.busy:
                return False, "already running"
            self.history.append({"role": "user", "content": text})
            self.stats.turns += 1
            self.args._overflow_recovered = False
            self.busy = True
            self.stop_requested = False
        self.bus.record({"type": "user", "text": text})
        self.bus.publish("user", {"text": text})
        t = threading.Thread(target=self._worker, daemon=True)
        t.start()
        return True, ""

    def _worker(self):
        sink = WebSink(self)
        try:
            sh.run_turn(self.history, self.args, self.stats, sink)
        except sh.StopRequest:
            self.bus.record({"type": "info", "text": "stopped"})
            self.bus.publish("info", {"text": "stopped"})
            self.bus.publish("done", {"ok": False, "stopped": True})
        except Exception as e:  # noqa: BLE001 - keep the server alive
            msg = f"{type(e).__name__}: {e}"
            self.bus.record({"type": "error", "text": msg})
            self.bus.publish("error", {"text": msg})
            self.bus.publish("done", {"ok": False})
        finally:
            self.busy = False
            self.stop_requested = False
            self.deny_all_pending("turn ended")

    def request_stop(self):
        """Ask the current run to stop at its next streamed token or confirm."""
        with self.lock:
            if not self.busy:
                return False
            self.stop_requested = True
        self.deny_all_pending("stop requested")
        return True

    def reset(self):
        with self.lock:
            if self.busy:
                return False
            self.history = self.history[:1]     # keep the system prompt
            self.stats = sh.Stats()
            self.last_stats = None
            self.args._history_epoch = getattr(self.args, "_history_epoch", 0) + 1
            self.args._overflow_recovered = False
            sh._recorder(self.args).reset_lineage()
            sh._reset_pressure(self.args)
        self.bus.clear_items()
        self.bus.publish("reset", {})
        return True

    def run_command(self, raw):
        """Handle slash commands typed in the web UI."""
        s = raw.strip()
        cmd = s.split()[0].lower()
        parts = s.split(maxsplit=1)
        arg = parts[1].strip() if len(parts) > 1 else ""

        def emit_info(text):
            self.bus.record({"type": "info", "text": text})
            self.bus.publish("info", {"text": text})

        if cmd == "/reset":
            ok = self.reset()
            return ok, "" if ok else "already running"
        if cmd == "/help":
            emit_info(sh.HELP_TEXT)
            return True, ""
        if cmd == "/stats":
            emit_info(sh.format_stats(self.history, self.stats, self.args))
            return True, ""
        if cmd == "/transcript":
            rec = sh._recorder(self.args)
            if rec.enabled and rec.txt_path:
                emit_info(f"record: {rec.txt_path}")
            else:
                emit_info("recording disabled (--no-record) or broken"
                          + (f": {rec.record_error}" if rec.record_error else ""))
            return True, ""
        if cmd == "/pin":
            rec = sh._recorder(self.args)
            if not arg:
                if rec.pins:
                    emit_info("pinned lines:\n" + "\n".join(f"  - {p}" for p in rec.pins))
                else:
                    emit_info("no pins yet — usage: /pin <constraint>")
            else:
                rec.add_pin(arg)
                emit_info(f"pinned ({len(rec.pins)} total): {arg}")
            return True, ""
        if cmd == "/show":
            if not arg.isdigit():
                emit_info("usage: /show <record line>")
                return True, ""
            block, err = sh._recorder(self.args).read_block(int(arg))
            emit_info(err if err else block)
            return True, ""
        if cmd == "/s":
            if not arg:
                emit_info("usage: /s <query>")
                return True, ""
            res = sh.tool_search(arg)
            item = {"type": "tool", "name": "search", "args": {"query": arg}, "result": res}
            self.bus.record(item)
            self.bus.publish("tool_result", item)
            return True, ""
        if cmd == "/compact":
            with self.lock:
                if self.busy:
                    return False, "already running"
                sink = WebSink(self)
                sh._recorder(self.args).observe(self.history)
                did = sh._deterministic_compact(self.history, self.args, self.stats,
                                                sink, reason="manual")
                if not did:
                    emit_info("nothing to compact ("
                              + str(getattr(self.args, "_last_compact_error", "")) + ")")
            return True, ""
        return False, f"unknown command {cmd}"

    def snapshot(self):
        with self._pending_lock:
            pend = [
                {"id": p.cid, "name": p.name, "prompt": p.prompt}
                for p in self.pending.values()
            ]
        usable = sh._usable_window(self.args)[0]
        ctx = (sh.history_tokens(self.history) / usable) if (usable > 0 and len(self.history) > 1) else None
        return {
            "items": self.bus.snapshot_items(),
            "busy": self.busy,
            "stop_requested": self.stop_requested,
            "stats": {
                "requests": self.stats.requests,
                "prompt_tokens": self.stats.prompt_tokens,
                "gen_tokens": self.stats.gen_tokens,
                "turns": self.stats.turns,
                "ctx": ctx,
            },
            "pending": pend,
            "confirm_bash": self.confirm_bash,
            "confirm_all": self.confirm_all,
            "config": {
                "url": self.args.url,
                "model": self.args.model,
                "workdir": os.getcwd(),
                "max_steps": self.args.max_steps,
                "server": f"{self.host}:{self.port}",
                "version": sh.VERSION,
            },
        }


def make_sse_handler(session):
    """Build a BaseHTTPRequestHandler subclass bound to this session."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"   # needed for chunked SSE responses
        server_version = f"simple_harness/{sh.VERSION}"

        def log_message(self, fmt, *args):   # quiet by default
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _html(self, html):
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                return {}
            raw = self.rfile.read(n)
            try:
                return json.loads(raw.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                return {}

        def _sse_chunk(self, text):
            payload = text.encode("utf-8")
            self.wfile.write(b"%X\r\n" % len(payload) + payload + b"\r\n")
            self.wfile.flush()

        def _sse_event(self, event, data):
            body = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            self._sse_chunk(body)

        def handle_sse(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-transform")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            q = session.bus.subscribe()
            last_beat = time.time()
            try:
                self._sse_event("resync", {
                    "items": session.bus.snapshot_items(),
                    "busy": session.busy,
                })
                while True:
                    try:
                        payload = q.get(timeout=5.0)
                        self._sse_event(payload["event"], payload["data"])
                        last_beat = time.time()
                    except queue.Empty:
                        if time.time() - last_beat > 20:
                            self._sse_chunk(": keepalive\n\n")
                            last_beat = time.time()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                session.bus.unsubscribe(q)
                try:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except Exception:
                    pass

        def do_GET(self):
            path = urllib.parse.urlparse(self.path).path
            if path == "/":
                self._html(PAGE)
            elif path == "/events":
                self.handle_sse()
            elif path == "/state":
                self._json(session.snapshot())
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            path = urllib.parse.urlparse(self.path).path
            body = self._read_json()

            if path == "/chat":
                text = str(body.get("text", "")).strip()
                if not text:
                    self._json({"error": "empty message"}, 400)
                    return
                ok, why = session.start_turn(text)
                if not ok:
                    self._json({"error": why}, 409)
                    return
                self._json({"ok": True})

            elif path == "/command":
                text = str(body.get("text", "")).strip()
                if not text:
                    self._json({"error": "empty command"}, 400)
                    return
                ok, why = session.run_command(text)
                self._json({"ok": ok} if ok else {"error": why}, 200 if ok else 400)

            elif path == "/stop":
                self._json({"ok": session.request_stop()})

            elif path == "/confirm":
                cid = str(body.get("id", ""))
                allow = bool(body.get("allow"))
                self._json({"ok": session.resolve_pending(cid, allow)})

            elif path == "/reset":
                ok = session.reset()
                self._json({"ok": ok} if ok else {"error": "already running"},
                           200 if ok else 409)

            elif path == "/settings":
                if "confirm_bash" in body:
                    session.confirm_bash = bool(body["confirm_bash"])
                if "confirm_all" in body:
                    session.confirm_all = bool(body["confirm_all"])
                self._json({"ok": True, "confirm_bash": session.confirm_bash,
                            "confirm_all": session.confirm_all})

            else:
                self._json({"error": "not found"}, 404)

    return Handler


# ---------------------------------------------------------------------------
# server
# ---------------------------------------------------------------------------

def _free_port(host, port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def serve(args, system):
    host = getattr(args, "host", "127.0.0.1") or "127.0.0.1"
    port = getattr(args, "port", 8765)

    session = Session(args, system, host, port)
    handler = make_sse_handler(session)

    if not _free_port(host, port):
        print(f"[error] cannot bind {host}:{port} — is another --web running?",
              file=sys.stderr)
        return 1

    try:
        httpd = ThreadingHTTPServer((host, port), handler)
    except OSError as e:
        print(f"[error] cannot bind {host}:{port}: {e}", file=sys.stderr)
        return 1
    httpd.daemon_threads = True

    print(f"\033[1msimple_harness web\033[0m v{sh.VERSION}")
    print(f"  ui     : http://{host}:{port}")
    print(f"  server : {args.url}")
    print(f"  workdir: {os.getcwd()}")
    print(f"  bash   : {'confirm' if session.confirm_bash else 'auto-approve'}")
    print("  Ctrl-C to stop")
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\n  shutting down")
    finally:
        session.deny_all_pending("server shutting down")
        httpd.shutdown()
        httpd.server_close()
    return 0


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>simple_harness</title>
<style>
:root{
  --bg:#08090d; --bg2:#101218; --bg3:#181b24; --line:#252a36;
  --fg:#e2e6f0; --dim:#8892a6; --dim2:#5c6578;
  --accent:#6d8fff; --ok:#3dd68c; --warn:#f5be3d; --err:#f06b5e;
  --think:#7a8499;
  --glow-acc:rgba(109,143,255,.18);
  --glow-ok:rgba(61,214,140,.15);
  --glow-warn:rgba(245,190,61,.15);
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace;
  --radius:8px;
}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;background:var(--bg);color:var(--fg);
  font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  display:flex;flex-direction:column}

/* --- Header --- */
header{display:flex;align-items:center;gap:12px;padding:10px 20px;
  background:linear-gradient(180deg,rgba(20,23,31,.95),rgba(16,18,24,.98));
  border-bottom:1px solid var(--line);flex:0 0 auto;
  backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px)}
header h1{font-size:15px;margin:0;font-weight:700;letter-spacing:.3px;
  background:linear-gradient(135deg,var(--accent),#a78bfa);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  background-clip:text}
header .sub{color:var(--dim);font-size:12px;font-family:var(--mono);
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.spacer{flex:1}

/* --- Status dot with glow --- */
.dot{width:10px;height:10px;border-radius:50%;background:var(--ok);
  box-shadow:0 0 8px var(--glow-ok),0 0 2px var(--ok)}
.dot.off{background:var(--err);box-shadow:0 0 8px rgba(240,107,94,.25),0 0 2px var(--err)}
.dot.busy{background:var(--warn);box-shadow:0 0 8px var(--glow-warn),0 0 2px var(--warn);
  animation:pulse 1.4s ease-in-out infinite}
@keyframes pulse{50%{opacity:.3;transform:scale(.85)}}

/* --- Stats --- */
.stat{font:11px/1 var(--mono);color:var(--dim);white-space:nowrap}

/* --- Toggles --- */
.tgl{display:flex;align-items:center;gap:6px;font-size:11px;color:var(--dim);
  cursor:pointer;user-select:none;white-space:nowrap;padding:3px 8px;
  border-radius:4px;transition:background .2s}
.tgl:hover{background:rgba(255,255,255,.04)}
.tgl input{accent-color:var(--accent);cursor:pointer;margin:0}

/* --- Log area --- */
#log{flex:1;overflow-y:auto;padding:20px 24px 8px;scroll-behavior:smooth}
.wrap{max-width:960px;margin:0 auto}

/* --- Message rows --- */
.row{margin:0 0 18px;animation:fadeUp .25s ease-out both}
@keyframes fadeUp{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:translateY(0)}}
.who{font:600 11px/1 var(--mono);text-transform:uppercase;letter-spacing:.8px;
  color:var(--dim);margin:0 0 6px;display:flex;align-items:center;gap:6px}
.row.user .who{background:linear-gradient(90deg,rgba(109,143,255,.2),transparent);
  padding:2px 8px;border-radius:3px;width:fit-content}
.row.assistant .who{color:var(--accent)}

/* --- Bubbles --- */
.bubble{white-space:pre-wrap;word-wrap:break-word;padding:10px 14px;
  font-family:var(--mono);font-size:13px}
.row.user .bubble{background:linear-gradient(135deg,rgba(109,143,255,.08),rgba(109,143,255,.03));
  border:1px solid rgba(109,143,255,.2);border-radius:10px;
  border-left:3px solid var(--accent)}
.row.assistant .bubble{padding:0;border:0;font-family:inherit;font-size:14px}
.row.error .bubble{color:var(--err);font-family:var(--mono);font-size:13px;
  background:rgba(240,107,94,.06);border:1px solid rgba(240,107,94,.15);
  border-radius:10px;padding:10px 14px}

/* --- Thinking (reasoning) block --- */
.think{border:1px solid var(--line);border-radius:var(--radius);overflow:hidden;
  margin:0 0 10px;background:rgba(106,116,132,.04)}
.think>summary{cursor:pointer;font:600 11px/1 var(--mono);color:var(--think);
  text-transform:uppercase;letter-spacing:.7px;list-style:none;
  padding:8px 12px;user-select:none;background:rgba(106,116,132,.04);
  border-bottom:1px solid var(--line)}
.think>summary::-webkit-details-marker{display:none}
.think>summary::before{content:"\25B8 ";display:inline-block;transition:transform .15s}
.think[open]>summary::before{transform:rotate(90deg)}
.think .body{color:var(--think);font-size:12px;white-space:pre-wrap;
  max-height:340px;overflow:auto;padding:8px 12px;
  font-family:var(--mono);line-height:1.5}

/* --- Code blocks --- */
.codeblk{margin:10px 0;border:1px solid var(--line);border-radius:var(--radius);
  overflow:hidden;background:rgba(11,14,19,.6);
  box-shadow:0 2px 8px rgba(0,0,0,.15);transition:border-color .2s}
.codeblk:hover{border-color:rgba(109,143,255,.2)}
.codehead{display:flex;align-items:center;justify-content:space-between;
  padding:5px 10px;background:rgba(28,31,40,.8);border-bottom:1px solid var(--line)}
.codehead span{font:11px/1 var(--mono);color:var(--accent);font-weight:600}
.codeblk pre{margin:0;padding:12px 14px;overflow-x:auto}
.codeblk code{font:12.5px/1.6 var(--mono);color:#d1d5e0;background:none;padding:0}
.copy{background:none;border:1px solid var(--line);color:var(--dim);
  font:10px/1 var(--mono);padding:3px 8px;border-radius:4px;cursor:pointer;
  transition:all .15s}
.copy:hover{color:var(--accent);border-color:var(--accent);background:rgba(109,143,255,.08)}
code.ic{font:12.5px var(--mono);background:rgba(109,143,255,.1);padding:1px 6px;
  border-radius:4px;color:#c0d4f7;border:1px solid rgba(109,143,255,.12)}

/* --- Tool blocks --- */
.tool{margin:0 0 14px;border:1px solid var(--line);border-radius:var(--radius);
  background:rgba(26,30,38,.5);overflow:hidden;
  box-shadow:0 2px 6px rgba(0,0,0,.1);transition:border-color .2s}
.tool:hover{border-color:rgba(61,214,140,.2)}
.tool .bar{display:flex;align-items:center;gap:8px;padding:8px 12px;
  cursor:pointer;user-select:none;transition:background .15s}
.tool .bar:hover{background:rgba(61,214,140,.04)}
.tool .nm{font:700 12px var(--mono);color:var(--ok)}
.tool .hint{font:11px var(--mono);color:var(--dim);overflow:hidden;
  text-overflow:ellipsis;white-space:nowrap;flex:1}
.tool .chev{color:var(--dim2);font-size:10px;transition:transform .15s}
.tool.open .chev{transform:rotate(90deg)}
.tool .body{display:none;border-top:1px solid var(--line)}
.tool.open .body{display:block}
.tool pre{margin:0;padding:10px 12px;white-space:pre-wrap;word-break:break-word;
  font:12px/1.5 var(--mono);color:var(--fg);max-height:420px;overflow:auto}
.tool pre.args{color:var(--dim);background:rgba(0,0,0,.2);border-bottom:1px solid var(--line)}
.tool .lbl{font:600 10px/1 var(--mono);text-transform:uppercase;
  color:var(--dim2);padding:8px 12px 4px;letter-spacing:.6px}
.tool.pending .nm{color:var(--warn)}

/* --- Info / Messages --- */
.info{color:var(--dim);font:12px/1.5 var(--mono);margin:0 0 12px;
  padding:8px 14px;border-left:3px solid var(--line);border-radius:0 var(--radius) var(--radius) 0;
  background:rgba(106,116,132,.04);white-space:pre-wrap;word-break:break-word}
.info.err{color:var(--err);background:rgba(240,107,94,.05);
  border-left-color:var(--err)}
.meta{font:10px var(--mono);color:var(--dim2);margin-top:6px;opacity:.75}

/* --- Composer (input area) --- */
#composer{flex:0 0 auto;background:linear-gradient(0deg,rgba(16,18,24,.98),rgba(20,23,31,.9));
  border-top:1px solid var(--line);padding:14px 24px;
  backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px)}
.cwrap{max-width:960px;margin:0 auto}
#input{width:100%;background:var(--bg3);border:1px solid var(--line);
  border-radius:var(--radius);color:var(--fg);font:13px/1.5 var(--mono);
  padding:10px 14px;resize:vertical;min-height:56px;outline:none;
  transition:border-color .2s,box-shadow .2s}
#input:focus{border-color:var(--accent);box-shadow:0 0 0 3px var(--glow-acc)}
#input:disabled{opacity:.4}
.cbar{display:flex;align-items:center;gap:10px;margin-top:8px}
.hintline{font:11px var(--mono);color:var(--dim2);flex:1}

/* --- Buttons --- */
button.btn{background:var(--bg3);border:1px solid var(--line);color:var(--fg);
  font:600 12px/1 inherit;font-family:inherit;padding:7px 16px;
  border-radius:var(--radius);cursor:pointer;transition:all .15s}
button.btn:hover:not(:disabled){background:rgba(255,255,255,.04);border-color:var(--dim2)}
button.btn:disabled{opacity:.35;cursor:not-allowed}
button.primary{background:linear-gradient(135deg,var(--accent),#7b9fff);
  border:1px solid transparent;color:#0a1020;font-weight:600;
  box-shadow:0 2px 8px rgba(109,143,255,.2)}
button.primary:hover:not(:disabled){background:linear-gradient(135deg,#7b9fff,var(--accent));
  box-shadow:0 4px 14px rgba(109,143,255,.3)}
button.danger{background:transparent;border:1px solid var(--err);color:var(--err)}
button.danger:hover:not(:disabled){background:rgba(240,107,94,.08)}

/* --- Confirmation bar --- */
#confirmbar{flex:0 0 auto;display:none;background:linear-gradient(90deg,rgba(245,190,61,.08),rgba(245,190,61,.02));
  border-top:1px solid rgba(245,190,61,.25);padding:12px 24px}
#confirmbar .cwrap{display:flex;align-items:center;gap:14px;max-width:960px;margin:0 auto}
#confirmbar .txt{flex:1;min-width:0}
#confirmbar .t{font:700 12px var(--mono);color:var(--warn);
  text-transform:uppercase;letter-spacing:.8px}
#confirmbar .cmd{font:12.5px var(--mono);color:var(--fg);white-space:pre-wrap;
  word-break:break-word;max-height:110px;overflow:auto;margin-top:4px}

/* --- Scrollbar --- */
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:rgba(28,31,40,.7);border-radius:5px;
  border:2px solid transparent;background-clip:padding-box}
::-webkit-scrollbar-thumb:hover{background:rgba(45,50,62,.8);border:2px solid transparent;
  background-clip:padding-box}
*{scrollbar-width:thin;scrollbar-color:#1e2330 #0e1117}

@media(max-width:640px){
  header{flex-wrap:wrap;padding:8px 14px}
  header h1{font-size:14px}
  #log{padding:14px 12px 8px}
  #composer,#confirmbar{padding-left:12px;padding-right:12px}
  .wrap,.cwrap,#confirmbar .cwrap{max-width:100%}
}
</style>
</head>
<body>

<header>
  <span class="dot" id="dot"></span>
  <h1>simple_harness</h1>
  <span class="sub" id="sub">connecting…</span>
  <span class="spacer"></span>
  <span class="stat" id="stat"></span>
  <label class="tgl" title="Show the model's thinking tokens">
    <input type="checkbox" id="showthink" checked> think</label>
  <label class="tgl" title="Confirm bash commands before running">
    <input type="checkbox" id="confirmbash" checked> confirm bash</label>
  <button class="btn" id="resetbtn" title="Clear the conversation (system prompt stays)">reset</button>
</header>

<div id="log"><div class="wrap" id="wrap"></div></div>

<div id="confirmbar">
  <div class="cwrap">
    <div class="txt">
      <div class="t" id="cname">tool</div>
      <div class="cmd" id="ccmd"></div>
    </div>
    <button class="btn" id="deny">deny</button>
    <button class="btn primary" id="approve">approve</button>
  </div>
</div>

<div id="composer">
  <div class="cwrap">
    <textarea id="input" placeholder="Ask something…  (Enter sends, Shift+Enter newline, /help /reset /stats /compact /pin /transcript /show /s &lt;query&gt;)"></textarea>
    <div class="cbar">
      <span class="hintline" id="hint"></span>
      <button class="btn" id="stopbtn" disabled>stop</button>
      <button class="btn primary" id="sendbtn">send</button>
    </div>
  </div>
</div>

<script>
(function(){
"use strict";

var wrap = document.getElementById('wrap');
var logEl = document.getElementById('log');
var input = document.getElementById('input');
var sendBtn = document.getElementById('sendbtn');
var stopBtn = document.getElementById('stopbtn');
var resetBtn = document.getElementById('resetbtn');
var dot = document.getElementById('dot');
var sub = document.getElementById('sub');
var stat = document.getElementById('stat');
var hint = document.getElementById('hint');
var confirmbar = document.getElementById('confirmbar');
var confirmBashEl = document.getElementById('confirmbash');
var pending = [];

var busy = false;
var cur = null;
var showThink = true;
var resetArmed = false;
var resetTimer = null;

var MID = '  \u00b7  ';

/* ---------- rendering helpers ---------- */

function esc(s){
  return String(s).replace(/[&<>"]/g, function(c){
    return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c];
  });
}

// Escaped-first markdown: fenced code blocks + inline code + bold.
function rich(text){
  var parts = String(text).split('```'), out = '';
  for (var i = 0; i < parts.length; i++){
    if (i % 2 === 1){
      var body = parts[i], lang = '';
      var nl = body.indexOf('\n');
      if (nl >= 0){ lang = body.slice(0, nl).trim(); body = body.slice(nl + 1); }
      body = body.replace(/\n$/, '');
      out += '<div class="codeblk"><div class="codehead"><span>'
           + esc(lang || 'code') + '</span>'
           + '<button class="copy">copy</button></div><pre><code>'
           + esc(body) + '</code></pre></div>';
    } else {
      out += esc(parts[i])
        .replace(/`([^`\n]+)`/g, '<code class="ic">$1</code>')
        .replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
    }
  }
  return out;
}

function nearBottom(){
  return logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 140;
}
function stick(force){
  if (force || nearBottom()) logEl.scrollTop = logEl.scrollHeight;
}

function mk(tag, cls){
  var e = document.createElement(tag);
  if (cls) e.className = cls;
  return e;
}

function addUser(text){
  var r = mk('div', 'row user');
  var w = mk('div', 'who'); w.textContent = 'you';
  var b = mk('div', 'bubble'); b.textContent = text;
  r.appendChild(w); r.appendChild(b);
  wrap.appendChild(r);
  stick(true);
}

function addInfo(text, isErr){
  var d = mk('div', 'info' + (isErr ? ' err' : ''));
  d.textContent = text;
  wrap.appendChild(d);
  stick();
}

function addAssistant(text, st, reasoning){
  var row = mk('div', 'row assistant');
  var who = mk('div', 'who'); who.textContent = 'assistant';
  row.appendChild(who);
  if (reasoning){
    var box = document.createElement('details');
    box.className = 'think';
    box.open = showThink;
    var s = document.createElement('summary'); s.textContent = 'thinking';
    var tb = mk('div', 'body'); tb.textContent = reasoning;
    box.appendChild(s); box.appendChild(tb);
    row.appendChild(box);
  }
  if (text && text.trim()){
    var b = mk('div', 'bubble');
    b.innerHTML = rich(text);
    row.appendChild(b);
  }
  if (st) row.appendChild(metaFor(st));
  wrap.appendChild(row);
  stick();
}

function metaFor(st){
  var m = mk('div', 'meta');
  var ap = st.approx ? '~' : '';
  var bits = ['req ' + st.requests];
  if (st.ttft != null) bits.push('ttft ' + st.ttft + 's');
  if (st.elapsed != null) bits.push(st.elapsed + 's');
  bits.push(ap + st.prompt_tokens + ' prompt');
  bits.push(ap + st.gen_tokens + ' gen');
  if (typeof st.ctx === 'number') bits.push('ctx ' + Math.round(st.ctx * 100) + '%');
  m.textContent = bits.join(MID);
  return m;
}

function addTool(name, result, args){
  var t = mk('div', 'tool');
  var bar = mk('div', 'bar');
  var nm = mk('span', 'nm'); nm.textContent = name;
  var hs = mk('span', 'hint');
  var summary = args != null ? summarize(args) : String(result).split('\n')[0];
  hs.textContent = summary.length > 90 ? summary.slice(0, 90) + '…' : summary;
  var ch = mk('span', 'chev'); ch.textContent = '\u25B8';
  bar.appendChild(nm); bar.appendChild(hs); bar.appendChild(ch);
  var body = mk('div', 'body');
  if (args != null){
    var al = mk('div', 'lbl'); al.textContent = 'arguments';
    var apre = mk('pre', 'args');
    apre.textContent = typeof args === 'string' ? args : JSON.stringify(args, null, 2);
    body.appendChild(al); body.appendChild(apre);
  }
  var l = mk('div', 'lbl'); l.textContent = 'result';
  var pre = mk('pre'); pre.textContent = result;
  body.appendChild(l); body.appendChild(pre);
  t.appendChild(bar); t.appendChild(body);
  bar.addEventListener('click', function(){
    t.classList.toggle('open');
    ch.textContent = t.classList.contains('open') ? '\u25BE' : '\u25B8';
  });
  wrap.appendChild(t);
  stick();
  return t;
}

function pendingTool(name, prompt){
  var t = mk('div', 'tool pending');
  var bar = mk('div', 'bar');
  var nm = mk('span', 'nm'); nm.textContent = name;
  var hs = mk('span', 'hint'); hs.textContent = String(prompt);
  var ch = mk('span', 'chev'); ch.textContent = '\u2026';
  bar.appendChild(nm); bar.appendChild(hs); bar.appendChild(ch);
  wrap.appendChild(t);
  stick();
  return t;
}

/* ---------- streaming bubble ---------- */

function ensureBubble(){
  if (cur) return cur;
  var row = mk('div', 'row assistant');
  var who = mk('div', 'who'); who.textContent = 'assistant';
  var tcont = mk('div', 'bubble');
  var holder = mk('div');
  row.appendChild(who);
  row.appendChild(holder);
  wrap.appendChild(row);
  cur = { row: row, holder: holder, tcont: tcont, thinkBox: null,
          thinkBody: null, rawThink: '', rawText: '' };
  holder.appendChild(tcont);
  return cur;
}

function ensureThink(){
  var b = ensureBubble();
  if (b.thinkBox) return b;
  var box = document.createElement('details');
  box.className = 'think';
  var s = document.createElement('summary'); s.textContent = 'thinking';
  var body = document.createElement('div'); body.className = 'body';
  box.appendChild(s); box.appendChild(body);
  b.row.insertBefore(box, b.holder);
  b.thinkBox = box; b.thinkBody = body;
  box.open = showThink;
  return b;
}

function appendDelta(kind, text){
  var b = ensureBubble();
  if (kind === 'reasoning'){
    var tb = ensureThink();
    tb.rawThink += text;
    tb.thinkBody.textContent = tb.rawThink;
  } else {
    b.rawText += text;
    b.tcont.innerHTML = rich(b.rawText);
  }
  stick();
}

function finalizeAssistant(text, st){
  var hasText = text && text.trim();
  if (!cur){
    if (hasText) addAssistant(text, st);
    return;
  }
  cur.holder.innerHTML = '';
  if (hasText){
    var tcont = mk('div', 'bubble');
    tcont.innerHTML = rich(text);
    cur.holder.appendChild(tcont);
  }
  if (cur.thinkBox) cur.thinkBox.open = showThink;
  if (st && (hasText || cur.thinkBox)){
    cur.row.appendChild(metaFor(st));
  } else if (!hasText && !cur.thinkBox){
    cur.row.remove();
  }
  cur = null;
  stick();
}

function resetBubble(){ cur = null; }

/* ---------- state / controls ---------- */

function setBusy(v){
  busy = v;
  dot.className = 'dot' + (v ? ' busy' : '');
  stopBtn.disabled = !v;
  sendBtn.disabled = v;
  input.disabled = v;
  hint.textContent = v ? 'running… press stop or Esc to interrupt' : '';
  if (!v){ input.focus(); stick(); }
}

function renderState(s){
  setBusy(!!s.busy);
  var c = s.config;
  sub.textContent = c.url + MID + c.workdir + MID + 'max ' + c.max_steps + ' steps';
  var st = s.stats;
  var bits = [st.requests + ' req', st.prompt_tokens + ' prompt',
              st.gen_tokens + ' gen', st.turns + ' turns'];
  if (typeof st.ctx === 'number') bits.push('ctx ' + Math.round(st.ctx * 100) + '%');
  stat.textContent = bits.join(MID);
  confirmBashEl.checked = !!s.confirm_bash;
  pending = s.pending || [];
  renderConfirm();
}

function renderConfirm(){
  if (!pending.length){ confirmbar.style.display = 'none'; return; }
  var p = pending[pending.length - 1];
  confirmbar.style.display = 'block';
  document.getElementById('cname').textContent = 'approve ' + p.name + '?';
  document.getElementById('ccmd').textContent = p.prompt;
  document.getElementById('approve').disabled = false;
  document.getElementById('deny').disabled = false;
}

function post(url, obj){
  return fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(obj || {})
  }).then(function(r){
    return r.json().catch(function(){ return {}; }).then(function(data){
      if (!r.ok && data.error) addInfo(data.error, true);
      return data;
    });
  }).catch(function(e){
    addInfo('request failed: ' + e, true);
    return null;
  });
}

/* ---------- full re-render (used on load and on SSE resync) ---------- */

function renderAll(items){
  wrap.innerHTML = '';
  cur = null;
  for (var i = 0; i < items.length; i++){
    var it = items[i];
    if (it.type === 'user'){
      addUser(it.text);
    } else if (it.type === 'assistant'){
      addAssistant(it.text, it.stats, it.reasoning);
    } else if (it.type === 'tool'){
      addTool(it.name, it.result, it.args);
    } else if (it.type === 'info'){
      addInfo(it.text, false);
    } else if (it.type === 'error'){
      addInfo(it.text, true);
    }
  }
  stick(true);
}

function loadState(){
  return fetch('/state').then(function(r){ return r.json(); }).then(function(s){
    renderAll(s.items);
    renderState(s);
  }).catch(function(e){
    addInfo('cannot reach server: ' + e, true);
    dot.className = 'dot off';
    sub.textContent = 'disconnected';
  });
}

/* ---------- SSE ---------- */

var es = null;
function connect(){
  es = new EventSource('/events');

  es.addEventListener('resync', function(e){
    var d = JSON.parse(e.data);
    renderAll(d.items);
    setBusy(!!d.busy);
    if (d.busy) resetBubble();
  });

  es.addEventListener('user', function(e){
    var d = JSON.parse(e.data);
    resetBubble();
    if (d && d.text) addUser(d.text);
  });

  es.addEventListener('delta', function(e){
    var d = JSON.parse(e.data);
    appendDelta(d.kind, d.text);
  });

  es.addEventListener('assistant', function(e){
    var d = JSON.parse(e.data);
    finalizeAssistant(d.text, d.stats);
    if (d.stats) stat.textContent = statText(d.stats);
  });

  es.addEventListener('tool_start', function(e){
    var d = JSON.parse(e.data);
    cur = null;
    pendingTool(d.name, summarize(d.args));
  });

  es.addEventListener('tool_result', function(e){
    var d = JSON.parse(e.data);
    var old = wrap.querySelector('.tool.pending');
    if (old) old.remove();
    addTool(d.name, d.result, d.args);
    cur = null;
    stick();
  });

  es.addEventListener('stats', function(e){
    stat.textContent = statText(JSON.parse(e.data));
  });

  es.addEventListener('info', function(e){
    addInfo(JSON.parse(e.data).text, false);
  });

  es.addEventListener('error', function(e){
    if (e.data) addInfo(JSON.parse(e.data).text, true);
  });

  es.addEventListener('confirm', function(e){
    var d = JSON.parse(e.data);
    pending.push(d);
    renderConfirm();
  });

  es.addEventListener('confirm_resolved', function(e){
    var d = JSON.parse(e.data);
    pending = pending.filter(function(p){ return p.id !== d.id; });
    renderConfirm();
  });

  es.addEventListener('done', function(){
    setBusy(false);
    cur = null;
  });

  es.addEventListener('reset', function(){
    wrap.innerHTML = '';
    cur = null;
    pending = [];
    renderConfirm();
    loadState();
  });

  es.onerror = function(){
    if (es.readyState === EventSource.CLOSED){
      dot.className = 'dot off';
    }
  };
  es.onopen = function(){ dot.className = 'dot' + (busy ? ' busy' : ''); };
}

function statText(st){
  if (!st) return '';
  var ap = st.approx ? '~' : '';
  var bits = [st.requests + ' req', ap + st.prompt_tokens + ' prompt',
              ap + st.gen_tokens + ' gen'];
  if (st.elapsed) bits.push(st.elapsed + 's');
  if (typeof st.ctx === 'number') bits.push('ctx ' + Math.round(st.ctx * 100) + '%');
  return bits.join(MID);
}

function summarize(a){
  if (!a || typeof a !== 'object') return String(a == null ? '' : a);
  if (a.path != null) return String(a.path);
  if (a.cmd != null) return String(a.cmd);
  if (a.query != null) return String(a.query);
  var ks = Object.keys(a);
  if (!ks.length) return '(no arguments)';
  return ks.slice(0, 3).map(function(k){
    var v = String(a[k]);
    return k + '=' + (v.length > 40 ? v.slice(0, 40) + '…' : v);
  }).join('  ');
}

/* ---------- input ---------- */

function send(){
  var text = input.value.trim();
  if (!text || busy) return;

  if (text.charAt(0) === '/'){
    input.value = '';
    post('/command', { text: text });
    return;
  }

  input.value = '';
  resetBubble();
  setBusy(true);
  post('/chat', { text: text }).then(function(res){
    if (!res || res.error) setBusy(false);
  });
}

sendBtn.addEventListener('click', send);

input.addEventListener('keydown', function(e){
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing){
    e.preventDefault();
    send();
  }
});

stopBtn.addEventListener('click', function(){
  stopBtn.disabled = true;
  post('/stop', {});
});

// Two-click inline confirmation (no browser confirm() dialog).
resetBtn.addEventListener('click', function(){
  if (busy) return;
  if (!resetArmed){
    resetArmed = true;
    resetBtn.textContent = 'confirm reset?';
    resetBtn.classList.add('danger');
    resetTimer = setTimeout(function(){
      resetArmed = false;
      resetBtn.textContent = 'reset';
      resetBtn.classList.remove('danger');
    }, 3000);
    return;
  }
  clearTimeout(resetTimer);
  resetArmed = false;
  resetBtn.textContent = 'reset';
  resetBtn.classList.remove('danger');
  post('/reset', {});
});

function resolveCurrentConfirm(allow){
  var p = pending[pending.length - 1];
  if (!p) return;
  document.getElementById('approve').disabled = true;
  document.getElementById('deny').disabled = true;
  post('/confirm', { id: p.id, allow: allow });
}

document.getElementById('approve').addEventListener('click', function(){
  resolveCurrentConfirm(true);
});

document.getElementById('deny').addEventListener('click', function(){
  resolveCurrentConfirm(false);
});

document.addEventListener('click', function(e){
  var b = e.target;
  if (b.classList && b.classList.contains('copy')){
    var code = b.closest('.codeblk').querySelector('code');
    navigator.clipboard.writeText(code.textContent).then(function(){
      b.textContent = 'copied';
      setTimeout(function(){ b.textContent = 'copy'; }, 1200);
    });
  }
});

document.getElementById('showthink').addEventListener('change', function(){
  showThink = this.checked;
  var boxes = wrap.querySelectorAll('.think');
  for (var i = 0; i < boxes.length; i++) boxes[i].open = showThink;
});

confirmBashEl.addEventListener('change', function(){
  post('/settings', { confirm_bash: this.checked });
});

document.addEventListener('keydown', function(e){
  if (e.key === 'Escape' && busy){
    e.preventDefault();
    post('/stop', {});
  }
});

loadState().then(connect);

})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit("web_harness.py is a module — run: python3 simple_harness.py --web")