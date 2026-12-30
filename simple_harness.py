#!/usr/bin/env python3
"""
simple_harness.py v3.1 — a minimal single-model agent for a llama.cpp server,
using Qwen3's NATIVE tool calling.

One model does everything: chat, planning, tool calls. Tools are declared to
the server via the OpenAI `tools` parameter; llama.cpp's Qwen3 chat template
emits tool calls and the server returns them as structured `tool_calls`
deltas. The harness runs them locally and feeds results back as
`role: "tool"` messages, in a loop, until the model gives a final answer or
the step budget runs out.

Requires a llama-server with tool support (built into recent llama.cpp
releases; Qwen3 works out of the box with its bundled chat template). Any
OpenAI-compatible endpoint that supports `tools` will work too.

Tools: read, ls, write, replace_lines, edit, bash, search.
Commands: /help /reset /stats /exit /s <query> /compact /pin <text>
          /transcript /show <record line>

Usage:
    python3 simple_harness.py                              # http://127.0.0.1:8080
    python3 simple_harness.py --url http://192.168.1.175:8081
    python3 simple_harness.py --workdir ~/code/flappy --ask-bash
    python3 simple_harness.py --no-think                   # disable Qwen3 thinking
    python3 simple_harness.py --web                        # browser UI on :8765

CONTEXT COMPACTION — v3.0, truncation-first and model-free
-----------------------------------------------------------
v2 compacted by asking a (second) model to summarize the old history. v3
replaces that with a layered pipeline where each tier trades fidelity for
space, the tiers fire in order, everything below the last tier is
deterministic, and every tier keeps a recovery path to the original bytes:

  Tier 0 — structural elision (no model calls). Old tool RESULT bodies
      collapse to a short preview ("[Tool result truncated: <first 200
      chars>... (N chars total; full text: record line L)]") while the last
      few stay verbatim. Assistant tool_calls are NEVER elided — orphaning a
      call from its result breaks the protocol; only result bodies collapse,
      so the conversation's shape (user intent, tool_call_ids, turn
      structure) survives.

  Tier 1 — progressive pressure (still model-free). Nothing runs below ~60%
      of the usable window; as the conversation grows the ladder keeps fewer
      tool results verbatim, compacts the arguments of already-executed
      calls, then collapses old ASSISTANT prose, then old USER prose. The
      pinned assignment, the latest assistant note and the last user message
      are never elided. Adaptive keep-recent sizing (a fraction of the
      window, clamped) replaces the static "keep 4 messages" rule.

  Tier 2 — hard compaction (one local operation, zero model calls). At the
      trigger (n_ctx - reserve) the older history is replaced by a SESSION
      BRIEFING rebuilt from the ledger: the pinned TASK (extracted forward
      from the FIRST real user turn, never the newest), the ordered verbatim
      user messages (so supersessions — "actually use July 31" — stay
      visible next to what they supersede), a deduplicated modified-files
      list, a counted action tally with PROGRESSING / OSCILLATING / STALLED
      / RESOLVED status and [REVERT] / [THRASH] warnings, the latest
      assistant note, pending user requests, and THE RECORD directive.
      Each pass DISCARDS the previous marker and rebuilds from originals —
      a compaction never compacts a compaction, so drift cannot compound.

  Tier 3 — optional handoff (ONE model call, only when --summary-url is
      set). A handoff narrative for the segment being dropped is added to
      the briefing, framed as a handoff to the next agent instance (not an
      abstract recap) and required to keep identifiers verbatim. Any
      failure — server down, empty reply, token-cap exhaustion — degrades
      silently to the deterministic Tier 2 briefing.

THE RECORD is what makes the lossy tiers safe: every message is appended
VERBATIM to ~/.simple_harness/sessions/<ts>-<pid>/transcript.txt (one block
per message, grep/read friendly) and transcript.jsonl (exact machine copy)
BEFORE any elision can touch it, and the briefing carries an explicit
directive to look things up there ("the full transcript is at <path>; use
grep/read to recover any detail" — agents do not search unless told to).
"""
import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

# --- ANSI Terminal Colors ---
C_RESET = "\033[0m"
C_BOLD = "\033[1m"
C_GREEN = "\033[92m"
C_CYAN = "\033[96m"
C_YELLOW = "\033[93m"
C_MAGENTA = "\033[95m"
C_RED = "\033[91m"
C_DIM = "\033[2m"


def c(text, color_code):
    """Wrap text in ANSI color codes."""
    return f"{color_code}{text}{C_RESET}"


VERSION = "3.1"
DEFAULT_URL = os.environ.get("LLAMA_URL", "http://localhost:8080")
SEARXNG_URL = os.environ.get("SEARXNG_URL", "http://localhost:3000")
DEFAULT_API_KEY = (
    os.environ.get("GEMINI_API_KEY")
    or os.environ.get("OPENAI_API_KEY")
    or ""
)

TOOL_RESULT_BUDGET = 6000     # max chars of one tool result kept in history
READ_MAX_LINES = 200
READ_CHAR_BUDGET = 8000
HISTORY_BUDGET = 200_000      # total conversation chars kept before eliding
BASH_TIMEOUT = 120            # seconds per bash command

# --- Context compaction v3.0: truncation-first, model-optional --------------
_COMPACTION_HEADROOM = 0.25
_OMISSION_MARKER = "[earlier tool output omitted from context.]\n"
_CHAR_TOKEN_RATIO = 3.5
_MIN_COMPACT_TOKENS = 2_000
_DEFAULT_CTX_TOKENS = 128_000
_RESERVE_TOKENS = 16_384
_KEEP_RECENT_TOKENS = 20_000
_TOOL_RESULT_MAX_CHARS = 2_000
_OVERFLOW_RE = re.compile(r"exceeds the available context size", re.IGNORECASE)

# --- Tier 1: the pressure ladder (fractions of the usable window) ------------
_PRESSURE_IDLE = 0.60   # elide tool results beyond the last (k+1)
_PRESSURE_T0 = 0.75     # beyond the last k + compact completed call args
_PRESSURE_T1 = 0.85     # beyond the last k-1 + elide old ASSISTANT prose
_PRESSURE_T2 = 0.93     # + elide old USER prose (never the pinned assignment)
_KEEP_TOOL_RESULTS = 3
_TOOL_PREVIEW_CHARS = 200
_PROSE_PREVIEW_CHARS = 200
_PROSE_TAIL_PROTECT = 6
_ELIDE_MIN_SAVINGS = 240
_PRESSURE_NOTICE_EVERY = 8

# --- Tier 2: the deterministic briefing --------------------------------------
_KEEP_FRACTION = 0.25
_KEEP_MIN_TOKENS = 2_000
_KEEP_MAX_TOKENS = 20_000
_BRIEFING_TOTAL_CHARS = 10_000
_TASK_MAX_CHARS = 1_600
_PIN_MAX_CHARS = 600
_USERMSG_MAX_CHARS = 400
_NOTE_MAX_CHARS = 1_200
_RECENT_ACTIONS = 12
_FILES_MAX = 18
_USERMSG_KEEP = 50

_COMPACT_MARKER = ("SESSION BRIEFING (context was compacted; trust this over "
                   "any memory of it — it was rebuilt from the verbatim "
                   "record, not from an earlier summary):\n")
_ELIDE_TOOL_HEAD = "[Tool result truncated: "
_ELIDE_PROSE_HEAD = "[earlier message elided: "

# --- Tier 3: the optional model-written handoff (only with --summary-url) ----
_SUMMARY_THINK_BUDGET_DEFAULT = 3072

HANDOFF_PROMPT = """You are handing off to the NEXT INSTANCE of yourself, \
which will continue this coding session seeing only your handoff, a short \
deterministic briefing, and the most recent messages. Write the handoff that \
instance needs to keep working without redoing anything, in plain text:

1. TASK: the user's current goal, stated precisely.
2. DONE: actions already taken (files read/edited/created, commands run) \
and their outcomes.
3. KEY FACTS: exact file paths, function names, line numbers, error \
strings, decisions and their rationale — anything needed to avoid redoing \
work. Quote identifiers VERBATIM; they compress poorly and are unrecoverable \
if paraphrased.
4. NEXT: what remains to be done, and the immediate next step.

Output only the handoff text. Do not call any tools."""

# Think tags assembled from parts so literals are never swallowed by display.
T_OPEN = "<" + "think" + ">"
T_CLOSE = "</" + "think" + ">"
SYSTEM_PROMPT = """You are a coding agent running on the user's computer. \
Use the available tools to explore and modify files. When you have enough \
information, answer directly instead of calling more tools."""

HELP_TEXT = """tools the model can call (they run on YOUR machine, in the workdir):
  read(path, start_line=1, max_lines=200)  show a file, numbered
  ls(path=".")                              list a directory
  write(path, content)                      create or overwrite a file
  replace_lines(path, start_line, end_line, content)  replace a line range
  edit(path, old, new)                     replace one exact unique snippet
  bash(cmd)                                run a shell command
  search(query, max_results=5)             search the web via SearXNG

commands: /reset (clear history)  /stats  /help  /exit  /s <query>
          /compact   (force the deterministic compaction now)
          /pin <text>  (keep a constraint verbatim across compactions)
          /transcript  (print where the full session record lives)
          /show <line>  (print the full record block at a "record line N"
                         pointer — recover anything elided, instantly)

tool calling is NATIVE: tools are declared via the OpenAI `tools` parameter,
the model calls them with structured tool_calls, and results go back as
role:"tool" messages. The conversation is held by this client only (llama.cpp
servers are stateless).

compaction is truncation-first and model-free: as the context fills, old
tool results and old prose collapse to short previews (the pressure ladder),
and at the threshold the older history is replaced by a SESSION BRIEFING
rebuilt from the ledger (pinned task, verbatim user messages, modified
files, action tally, status, latest note, pending asks). Nothing is lost:
everything elided stays in the on-disk record, and the briefing tells you
exactly how to grep/read it back. --summary-url optionally adds one
model-written handoff section on top."""


# ----------------------------------------------------------------------------
# tool schemas — sent to the server with every request
# ----------------------------------------------------------------------------

def _fn(name, description, parameters, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": parameters,
                       "required": required}}}


TOOLS = [
    _fn("read", "Show a file, numbered, one page at a time. "
                "Use start_line/max_lines to page through long files.",
        {"path": {"type": "string", "description": "path to the file"},
         "start_line": {"type": "integer", "description": "1-based first line (default 1)"},
         "max_lines": {"type": "integer", "description": "max lines to show (default 200)"}},
        ["path"]),
    _fn("ls", "List a directory.",
        {"path": {"type": "string", "description": "directory to list (default '.')"}},
        []),
    _fn("write", "Create or overwrite a file with the given content.",
        {"path": {"type": "string", "description": "path to the file"},
         "content": {"type": "string", "description": "full file content"}},
        ["path", "content"]),
    _fn("replace_lines", "Replace a range of lines in a file (line numbers from read).",
        {"path": {"type": "string"},
         "start_line": {"type": "integer", "description": "1-based first line to replace"},
         "end_line": {"type": "integer", "description": "1-based last line to replace (inclusive)"},
         "content": {"type": "string", "description": "replacement text"}},
        ["path", "start_line", "end_line"]),
    _fn("edit", "Replace one exact, unique snippet in a file. "
                "old must match the file content exactly and appear exactly once.",
        {"path": {"type": "string"},
         "old": {"type": "string", "description": "exact text to replace"},
         "new": {"type": "string", "description": "replacement text"}},
        ["path", "old", "new"]),
    _fn("bash", "Run a shell command and return its stdout/stderr and exit code.",
        {"cmd": {"type": "string", "description": "the shell command to run"}},
        ["cmd"]),
    _fn("search", "Search the web via a SearXNG instance.",
        {"query": {"type": "string", "description": "search query"},
         "max_results": {"type": "integer", "description": "max results (default 5)"}},
        ["query"]),
]


# ----------------------------------------------------------------------------
# events -- every user-visible thing goes through a Sink, so one agent loop can
# drive either the terminal REPL or a web front-end (web_harness.py).
# ----------------------------------------------------------------------------

class StopRequest(Exception):
    """Raised from a post_chat on_delta callback to abort a streaming request."""


class Sink:
    """Base sink -- ignores everything. Subclass and override what you need."""

    def info(self, msg):
        """A harness status line: progress, warnings, notices."""

    def delta(self, kind, text):
        """One streamed piece of a reply; kind is 'content' or 'reasoning'."""

    def message(self, kind, text):
        """A complete assistant message, emitted after streaming finishes."""

    def tool_start(self, name, args):
        """The model is about to call tool `name` with `args` (a dict)."""

    def tool_result(self, name, result):
        """The result of a tool call: the string that goes back to the model."""

    def stats(self, d):
        """Per-request stats dict (see _emit_stats)."""

    def confirm(self, name, prompt):
        """Ask the user before running tool `name`. Blocking; True proceeds."""
        return False

    def done(self, ok):
        """The turn ended. ok=False means stopped, or the step budget ran out."""


class StdoutSink(Sink):
    """Terminal sink for the REPL: print as we go, confirm on stdin."""

    def __init__(self, show_think=True, ask_bash=False):
        self.show_think = show_think
        self.ask_bash = ask_bash
        self._need_nl = False

    def _finish_line(self):
        if self._need_nl:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self._need_nl = False

    def info(self, msg):
        self._finish_line()
        print(f"  {c(msg, C_DIM)}")

    def delta(self, kind, text):
        if kind == "reasoning":
            if not self.show_think:
                return
            sys.stdout.write(c(text, C_DIM))
            sys.stdout.flush()
            self._need_nl = not text.endswith("\n")
        else:
            sys.stdout.write(text)
            sys.stdout.flush()
            self._need_nl = not text.endswith("\n")

    def message(self, kind, text):
        # Content already streamed live via delta(); just ensure a clean line break.
        self._finish_line()

    def tool_start(self, name, args):
        self._finish_line()
        summary = _confirm_prompt(name, args)
        if len(summary) > 100:
            summary = summary[:100] + "..."
        print(f"  {c(f'[{name}]', C_GREEN)} {c(summary, C_DIM)}")

    def tool_result(self, name, result):
        first = str(result or "").splitlines()[0] if result else "(empty)"
        if len(first) > 100:
            first = first[:100] + "..."
        color = C_RED if not _result_ok(result) else C_DIM
        print(f"    -> {c(first, color)}")

    def stats(self, d):
        self._finish_line()
        ap = "~" if d.get("approx") else ""
        ctx = d.get("ctx")
        ctx_s = f", ctx {ctx:.0%}" if isinstance(ctx, float) else ""
        print(c(f"  [req {d.get('requests')}] ttft {d.get('ttft') or 'n/a'}, "
                f"{d.get('elapsed')}s total, {ap}{d.get('prompt_tokens')} prompt "
                f"tok, {ap}{d.get('gen_tokens')} gen tok{ctx_s}", C_DIM))

    def confirm(self, name, prompt):
        if name != "bash" or not self.ask_bash:
            return True
        self._finish_line()
        try:
            ans = input(f"  {c(name, C_YELLOW)}: {prompt}\n  run? (y/n): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        return ans == "y"


def normalize_url(url: str) -> str:
    u = url.rstrip("/")
    if u.endswith("/chat/completions"):
        return u
    if u.endswith("/v1") or u.endswith("/openai"):
        return u + "/chat/completions"
    return u + "/v1/chat/completions"


# ----------------------------------------------------------------------------
# tool implementations (all return strings; errors are strings too, so the
# model can read them and correct itself on the next call)
# ----------------------------------------------------------------------------

def clip(s: str, budget: int) -> str:
    if len(s) <= budget:
        return s
    head, tail = int(budget * 0.7), int(budget * 0.2)
    return (s[:head] + f"\n... [clipped {len(s) - head - tail} chars] ...\n"
            + s[-tail:])


def tool_read(path, start_line=1, max_lines=READ_MAX_LINES):
    start_line = int(start_line or 1)
    max_lines = int(max_lines or READ_MAX_LINES)
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    n = len(lines)
    if n == 0:
        return f"[{path}]: (empty file, 0 lines)"
    if not (1 <= start_line <= n):
        return f"read {path} failed: start_line must be 1..{n}"
    end = min(start_line + max_lines - 1, n)
    out = "".join(f"{i:6d} | {ln}"
                  for i, ln in enumerate(lines[start_line - 1:end], start_line))
    if len(out) > READ_CHAR_BUDGET:
        head = int(READ_CHAR_BUDGET * 0.9)
        out = (out[:head]
               + f"\n... [read clipped at {len(out) - head} chars. "
                 f"{path} has {n} lines; the next page starts at line "
                 f"{end + 1} -- call read again with start_line={end + 1}]\n")
    return out


def tool_ls(path="."):
    try:
        items = sorted(os.listdir(path))
    except OSError as e:
        return f"ls {path} failed: {e}"
    lines = [f"[{path}]:"]
    for name in items:
        full = os.path.join(path, name)
        tag = "/" if os.path.isdir(full) else ""
        lines.append(f"  {name}{tag}")
    if not lines[1:]:
        lines.append("  (empty)")
    return "\n".join(lines)


def tool_write(path, content=""):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"write {path} ok ({len(content)} bytes)"


def _diff_header(old, new):
    d = difflib.unified_diff(old, new, lineterm="")
    out = []
    for i, line in enumerate(d):
        if i < 3:
            continue
        out.append(line.rstrip())
        if len(out) >= 10:
            break
    return "\n".join(out)


def tool_edit(path, old, new):
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    count = text.count(old)
    if count == 0:
        cands = []
        for i, line in enumerate(text.splitlines(), 1):
            for keyword in old.split():
                if len(keyword) > 4 and keyword.lower() in line.lower():
                    cands.append(f"{i}: {line.strip()[:90]}")
                    break
            if len(cands) >= 5:
                break
        hint = ("similar lines:\n" + "\n".join(cands)) if cands else \
               "no similar line found; call read on the file first"
        return f"edit {path} failed: old text not found. {hint}"
    if count > 1:
        return (f"edit {path} failed: old text appears {count} times. "
                "Add surrounding lines so it is unique.")
    new_text = text.replace(old, new, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(new_text)
    return (f"edit {path} ok (1 replacement)\n"
            + _diff_header(text.splitlines(True), new_text.splitlines(True)))


def tool_replace_lines(path, start_line, end_line, content=""):
    start_line, end_line = int(start_line), int(end_line)
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    n = len(lines)
    if not (1 <= start_line <= end_line <= n):
        return (f"replace_lines {path} failed: need 1 <= start_line <= "
                f"end_line <= {n} (line numbers come from read)")
    new = content if content == "" or content.endswith("\n") else content + "\n"
    insert = [] if content == "" else [new]
    out = lines[:start_line - 1] + insert + lines[end_line:]
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(out)
    return (f"replace_lines {path} ok: lines {start_line}-{end_line} replaced\n"
            + _diff_header(lines, out))


def tool_bash(cmd, timeout=BASH_TIMEOUT):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"bash timeout after {timeout}s: {cmd[:120]}"
    out = (p.stdout or "")
    if p.stderr:
        out += "\n[stderr]\n" + p.stderr
    return f"bash (exit {p.returncode}): {cmd}\n" + clip(out, TOOL_RESULT_BUDGET)


def tool_search(query, engine="general", max_results=5):
    """Search the web via a SearXNG instance."""
    base = SEARXNG_URL.rstrip("/")
    url = f"{base}/search?q={urllib.parse.quote(query)}&format=json"
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            data = json.loads(resp.read().decode())
    except Exception as e:
        return f"search failed: {e}"
    results = data.get("results", [])[:max_results]
    if not results:
        return f"no results for '{query}'"
    lines = [f"Search results for '{query}':"]
    for i, r in enumerate(results, 1):
        lines.append(f"  {i}. {r.get('title', '(no title)')}")
        lines.append(f"     {r.get('content', '(no snippet)')}")
        if r.get("url"):
            lines.append(f"     {r['url']}")
    return "\n".join(lines)


def _ls_or_error(path):
    try:
        entries = sorted(os.listdir(path))[:40]
    except OSError as e:
        return f"ls {path} failed: {e}"
    if not entries:
        return f"[{path}]: (empty — no files here)"
    return f"[{path}]: " + ", ".join(entries)


def run_tool(name, a):
    """Dispatch one tool call. Every result is clipped to TOOL_RESULT_BUDGET
    so no single output can blow up the context, and every exception becomes
    a string the model can read instead of killing the turn."""
    if not isinstance(a, dict):
        a = {}
    try:
        if name == "read":
            p = a["path"]
            try:
                result = tool_read(p, a.get("start_line", 1),
                                   a.get("max_lines", READ_MAX_LINES))
            except FileNotFoundError:
                listing = _ls_or_error(os.path.dirname(p) or ".")
                result = (f"read {p} failed: no such file. "
                          f"Check the spelling against the listing below, "
                          f"or call read on a file you have actually seen. "
                          f"If the file genuinely does not exist yet, create "
                          f"it with write.\n\n{listing}")
        elif name == "ls":
            result = tool_ls(a.get("path", ".") or ".")
        elif name == "write":
            result = tool_write(a["path"], a.get("content", ""))
        elif name == "replace_lines":
            result = tool_replace_lines(a["path"], a["start_line"],
                                        a["end_line"], a.get("content", ""))
        elif name == "edit":
            result = tool_edit(a["path"], a["old"], a["new"])
        elif name == "bash":
            result = tool_bash(a["cmd"])
        elif name == "search":
            result = tool_search(a.get("query", ""), a.get("engine", "general"),
                                 a.get("max_results", 5))
        else:
            result = ("unknown tool %r. available: read, ls, write, "
                      "replace_lines, edit, bash, search" % name)
    except KeyError as e:
        result = f"{name} is missing a required argument: {e}"
    except Exception as e:  # noqa: BLE001 - the model must be able to read this
        result = f"{name} failed: {e.__class__.__name__}: {e}"
    return clip(str(result), TOOL_RESULT_BUDGET)


# ----------------------------------------------------------------------------
# native tool-call argument handling
# ----------------------------------------------------------------------------

def parse_arguments(raw, name):
    """Parse a streamed tool-call arguments string.

    Returns (args_dict, error_string). error_string is None on success."""
    s = (raw or "").strip()
    if not s:
        return {}, None
    dec = json.JSONDecoder()
    try:                                    # strict JSON, trailing prose ignored
        obj, _ = dec.raw_decode(s)
        if isinstance(obj, dict):
            return obj, None
    except json.JSONDecodeError:
        pass
    start = s.find("{")                     # first balanced {...} anywhere
    if start >= 0:
        depth, in_str, quote, esc = 0, False, "", False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == quote:
                    in_str = False
                continue
            if ch in "\"'":
                in_str, quote = True, ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(s[start:i + 1])
                        if isinstance(obj, dict):
                            return obj, None
                    except json.JSONDecodeError:
                        pass
                    break
    return None, (f"{name} failed: invalid arguments (expected a single JSON "
                  f'object, e.g. {name} {{"path": "."}}). Got: {s[:300]!r}')


def strip_inline_think(text):
    """Remove a leading think block if the server did not split it out.
    Returns (clean_text, hidden_char_count, hidden_text)."""
    if T_OPEN not in text:
        return text, 0, ""
    i = text.find(T_OPEN)
    hidden_len = i
    rest = text[i + len(T_OPEN):]
    j = rest.find(T_CLOSE)
    if j >= 0:
        hidden = rest[:j]
        hidden_len += j + len(T_CLOSE)
        text = text[:i] + rest[j + len(T_CLOSE):]
    else:
        return text, 0, ""
    return text.strip("\n"), hidden_len, hidden


# ----------------------------------------------------------------------------
# the request
# ----------------------------------------------------------------------------

def _open_streaming(url, payload, timeout, api_key=None):
    """Helper to open a streaming HTTP POST request."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", errors="replace")[:1000]
        except Exception:
            body = ""
        raise RuntimeError(
            f"HTTP {e.code}: {e.reason}\nserver body: {body}") from e


def post_chat(url, messages, *, model=None, api_key=None, temperature=None,
              max_tokens=None, show_think=True, timeout=600.0, on_delta=None,
              quiet=False, tools=None, chat_template_kwargs=None):
    """POST a streaming chat request with native tools declared. Returns a
    Reply with .content, .reasoning, .finish_reason, .usage, .ttft, .elapsed
    and .tool_calls (a list of {"id", "name", "arguments"} reassembled from
    the streamed delta.tool_calls fragments)."""
    messages = _strip_private(messages)
    is_gemini = "generativelanguage.googleapis.com" in url
    payload = {
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if not is_gemini:
        payload["cache_prompt"] = True          # llama.cpp reuses its KV cache
    if model:
        payload["model"] = model
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens:
        payload["max_tokens"] = max_tokens
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if chat_template_kwargs is not None and not is_gemini:
        payload["chat_template_kwargs"] = chat_template_kwargs

    t0 = time.time()
    first = threading.Event()

    def tick():
        waited = 0
        while not first.wait(5.0):
            waited += 5
            sys.stderr.write(f"\r  ... waiting for first token ({waited}s)")
            sys.stderr.flush()

    if not quiet:
        ticker = threading.Thread(target=tick, daemon=True)
        ticker.start()

    class Reply:
        content = ""
        reasoning = ""
        finish_reason = None
        usage = None
        ttft = None
        elapsed = None
        tool_calls = None

    reply = Reply()
    tool_slots = {}

    try:
        resp = _open_streaming(url, payload, timeout, api_key=api_key)
        with resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if isinstance(chunk.get("usage"), dict):
                    reply.usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta") or {}
                ct = delta.get("content") or ""
                rt = delta.get("reasoning_content") or ""
                fr = choice.get("finish_reason")
                if fr:
                    reply.finish_reason = fr
                tcs = delta.get("tool_calls") or []
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    idx = tc.get("index", 0)
                    slot = tool_slots.setdefault(
                        idx, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]
                if (ct or rt or tcs) and reply.ttft is None:
                    reply.ttft = time.time() - t0
                    first.set()
                    if not quiet:
                        sys.stderr.write("\r" + " " * 48 + "\r")
                        sys.stderr.flush()
                if ct:
                    reply.content += ct
                if rt:
                    reply.reasoning += rt
                if on_delta is not None:
                    if ct:
                        on_delta("content", ct)
                    if rt:
                        on_delta("reasoning", rt)
                elif not quiet and rt:
                    if show_think:
                        sys.stdout.write(rt)
                        sys.stdout.flush()
                    else:
                        sys.stderr.write(
                            f"\r  [thinking... {len(reply.reasoning)} chars]")
                        sys.stderr.flush()
    except RuntimeError:
        raise
    except OSError as e:
        raise RuntimeError(f"connection dropped mid-stream: {e}") from e
    finally:
        first.set()
        reply.elapsed = time.time() - t0
        if tool_slots:
            reply.tool_calls = [tool_slots[i]
                                for i in sorted(tool_slots) if tool_slots[i]["name"]]
        if reply.reasoning and not show_think and not quiet:
            sys.stderr.write("\r" + " " * 48 + "\r")
            sys.stderr.flush()
    return reply


# ----------------------------------------------------------------------------
# history management
# ----------------------------------------------------------------------------

class Stats:
    def __init__(self):
        self.requests = 0
        self.prompt_tokens = 0
        self.gen_tokens = 0
        self.turns = 0
        self.start = time.time()


def est_tokens(s):
    """Char-based fallback estimate only (~3.5 chars per token)."""
    return max(1, int(len(s) / _CHAR_TOKEN_RATIO))


def _msg_chars(m):
    """Chars of one message, counting tool-call arguments."""
    n = len(str(m.get("content") or ""))
    for tc in m.get("tool_calls") or []:
        n += len((tc.get("function") or {}).get("arguments", ""))
    return n


def est_message_tokens(m):
    """Token estimate for one history message."""
    return max(1, int(_msg_chars(m) / _CHAR_TOKEN_RATIO))


def measured_prompt_tokens(history):
    """Measured context tokens for the history: use the newest assistant
    message's reported usage.prompt_tokens as the base, then add char-based
    estimates for messages after it and subtract post-base elisions."""
    for i in range(len(history) - 1, -1, -1):
        m = history[i]
        if m.get("role") != "assistant":
            continue
        base = m.get("usage_prompt_tokens")
        if isinstance(base, int) and base > 0:
            after = sum(est_message_tokens(history[j]) for j in range(i + 1, len(history)))
            seq_i = m.get("_seq") or 0
            adj = 0
            for mm in history[:i + 1]:
                if isinstance(mm, dict) and mm.get("_elided_after", 0) >= seq_i > 0:
                    adj += mm.get("_elided_chars", 0)
            return max(1, base + after - int(adj / _CHAR_TOKEN_RATIO))
    return None


def history_tokens(history):
    """Total context tokens for the history: measured base when available,
    otherwise pure char estimates."""
    measured = measured_prompt_tokens(history)
    if measured is not None:
        return measured
    return sum(est_message_tokens(m) for m in history)


def _token_overhead(history):
    """Measured-vs-estimated token divergence (tools schema, chat-template
    wrappers, tokenizer ratio)."""
    measured = measured_prompt_tokens(history)
    if measured is None:
        return 0
    est = sum(est_message_tokens(m) for m in history)
    return max(0, measured - est)


def _emit_stats(stats, reply, msgs, sink, label="", args=None):
    """Update counters and emit them as a stats event."""
    stats.requests += 1
    u = reply.usage or {}
    pt, ct = u.get("prompt_tokens"), u.get("completion_tokens")
    if pt is None or ct is None:
        pt = est_tokens(json.dumps(msgs, ensure_ascii=False))
        ct = est_tokens(reply.content + reply.reasoning)
        approx = True
    else:
        approx = False
    stats.prompt_tokens += pt
    stats.gen_tokens += ct
    if sink is None:
        return
    ctx = None
    if args is not None:
        usable = _usable_window(args)[0]
        if usable > 0:
            ctx = history_tokens(msgs) / usable
    sink.stats({
        "requests": stats.requests,
        "prompt_tokens": pt,
        "gen_tokens": ct,
        "approx": approx,
        "ctx": ctx,
        "ttft": round(reply.ttft, 1) if reply.ttft is not None else None,
        "elapsed": round(reply.elapsed, 1) if reply.elapsed else None,
        "finish_reason": reply.finish_reason,
        "label": label,
    })


def _history_chars(history):
    total = 0
    for m in history:
        content = m.get("content")
        if content:
            total += len(str(content))
        for tc in m.get("tool_calls") or []:
            total += len((tc.get("function") or {}).get("arguments", ""))
    return total


def _serialize_head(msgs):
    """Serialize older messages into plain text for the summary request."""
    parts = []
    for m in msgs:
        role = m.get("role")
        content = str(m.get("content") or "").strip()
        if role == "user":
            parts.append(f"[User]: {content}")
        elif role == "assistant":
            if content:
                parts.append(f"[Assistant]: {content}")
            calls = m.get("tool_calls") or []
            if calls:
                lines = []
                for tc in calls:
                    fn = tc.get("function") or {}
                    lines.append(f"- {fn.get('name', '?')} "
                                 f"{str(fn.get('arguments', ''))[:200]}")
                parts.append("[Assistant tool calls]:\n" + "\n".join(lines))
        elif role == "tool":
            parts.append("[Tool result]: "
                         + clip(content, _TOOL_RESULT_MAX_CHARS))
    return "\n\n".join(parts)


def _scaled_reserve(n_ctx, args=None):
    """Reserve subtracted from n_ctx for the compaction trigger and keep budget."""
    fixed = min(_RESERVE_TOKENS, max(4096, n_ctx // 8))
    reply = max(2000, getattr(args, "max_tokens", None) or 2000)
    return fixed + reply


def select_cut(history, args=None,
               keep_recent_tokens=_KEEP_RECENT_TOKENS, token_overhead=0):
    """Find the index to cut the history at without orphaning tool-call groups."""
    total = sum(est_message_tokens(m) for m in history)
    if args is not None:
        n_ctx = server_ctx_tokens(args)
        reserve = _scaled_reserve(n_ctx, args)
        keep_recent_tokens = min(keep_recent_tokens,
                                 max(2000, (n_ctx - reserve) // 2))
    keep_budget = keep_recent_tokens - max(0, int(token_overhead))
    if keep_budget < 500:
        keep_budget = min(500, keep_recent_tokens)
    if total <= keep_budget:
        return None

    acc = 0
    cut = None
    for i in range(len(history) - 1, 0, -1):
        acc += est_message_tokens(history[i])
        if acc >= keep_budget:
            cut = i
            break
    if cut is None:
        cut = 1

    def _tail_start(j):
        m = history[j]
        role = m.get("role")
        return role == "user" or role == "assistant"

    def _is_marker(m):
        return str(m.get("content") or "").startswith(_COMPACT_MARKER)

    while cut > 1 and (not _tail_start(cut) or _is_marker(history[cut])):
        cut -= 1
    for j in range(cut, len(history)):
        if _tail_start(j) and not _is_marker(history[j]):
            return j
    for j in range(1, len(history)):
        if _tail_start(j) and not _is_marker(history[j]):
            return j
    return None


def _summary_chat_kwargs(args):
    if getattr(args, "summary_no_think", False):
        return {"enable_thinking": False}
    return None


def _summary_ctx_tokens(args):
    """The context window that bounds a summary request."""
    explicit = getattr(args, "summary_ctx_tokens", None)
    if explicit:
        return explicit
    surl = getattr(args, "summary_url", None)
    if surl and surl != args.url:
        cached = getattr(args, "_summary_ctx", None)
        if cached:
            return cached
        base = str(surl).split("/v1")[0].rstrip("/")
        for path in ("/props", "/v1/props"):
            try:
                with urllib.request.urlopen(base + path, timeout=3) as r:
                    data = json.loads(r.read().decode("utf-8", "replace"))
                n = data.get("n_ctx") if isinstance(data, dict) else None
                if not (isinstance(n, int) and n > 0):
                    n = None
                    for v in (data.values() if isinstance(data, dict) else []):
                        if isinstance(v, dict) \
                                and isinstance(v.get("n_ctx"), int) \
                                and v["n_ctx"] > 0:
                            n = v["n_ctx"]
                            break
                if isinstance(n, int) and n > 0:
                    args._summary_ctx = n
                    return n
            except Exception:  # noqa: BLE001 - probe is best-effort
                continue
    return max(2048, server_ctx_tokens(args)
               - getattr(args, "_ctx_in_use", 0) - 512)


def _summary_max_tokens(args, base_tokens):
    budget = getattr(args, "summary_think_budget", None)
    if budget is None:
        budget = _SUMMARY_THINK_BUDGET_DEFAULT
    return base_tokens + max(0, int(budget))


def _extract_summary(reply, args, sink, label):
    """Extract summary text out of a reply from a possibly reasoning-only model."""
    content, _hl, _ht = strip_inline_think((reply.content or "").strip())
    content = content.strip()
    reasoning = (reply.reasoning or "").strip()
    if content:
        if reply.finish_reason == "length":
            return "", False, (f"{label}: output hit the token limit "
                               "(truncated); discarding")
        return content, True, ""
    budget = getattr(args, "summary_think_budget", None)
    if budget is None:
        budget = _SUMMARY_THINK_BUDGET_DEFAULT
    if reply.finish_reason == "length":
        return "", False, (f"{label}: empty answer — the summary model spent "
                           f"the whole token cap on thinking ({len(reasoning)} "
                           f"chars of reasoning, finish_reason=length). It is "
                           "a reasoning model (e.g. LFM2.5): raise "
                           f"--summary-think-budget (currently {budget})")
    if reasoning:
        if sink is not None:
            sink.info(f"{label}: empty content but {len(reasoning)} chars of "
                      "reasoning; using the reasoning text as the summary "
                      "(reasoning-only model, no final-answer turn)")
        return reasoning, True, ""
    return "", False, (f"{label}: empty reply with no reasoning "
                       f"(finish_reason={reply.finish_reason}); the summary "
                       "model/server is not answering — check its chat "
                       "template (llama-server: start it with --jinja) or "
                       "pass --summary-model <name> if it is a gateway that "
                       "requires one")


# ----------------------------------------------------------------------------
# v3.0 compaction machinery — THE RECORD, THE LEDGER, the pressure ladder,
# the deterministic briefing, and the optional model-written handoff
# ----------------------------------------------------------------------------

def _strip_private(messages):
    """Copy messages for the wire, dropping harness-private keys."""
    out = []
    for m in messages:
        if isinstance(m, dict) and any(k.startswith("_")
                                       or k == "usage_prompt_tokens"
                                       for k in m):
            m = {k: v for k, v in m.items()
                 if not k.startswith("_") and k != "usage_prompt_tokens"}
        out.append(m)
    return out


def _newest_usage_seq(history):
    """_seq of the newest assistant message carrying a measured usage base."""
    for i in range(len(history) - 1, -1, -1):
        m = history[i]
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        if isinstance(m.get("usage_prompt_tokens"), int) \
                and m["usage_prompt_tokens"] > 0:
            return m.get("_seq") or 0
    return 0


_INJECTED_PREFIXES = ("Your last reply was empty.",)


def _is_injected_user(text):
    return any(str(text or "").startswith(p) for p in _INJECTED_PREFIXES)


def _result_ok(content):
    """Did a tool result succeed?"""
    txt = str(content or "")
    head = txt.splitlines()[0] if txt else ""
    if " was skipped by the user" in txt:
        return False
    if head.startswith("bash (exit "):
        try:
            return int(head.split("exit ")[1].split(")")[0]) == 0
        except (IndexError, ValueError):
            return True
    if " failed" in head or head.startswith("bash timeout"):
        return False
    if " is missing a required argument" in head:
        return False
    if txt.startswith("unknown tool"):
        return False
    return True


def _action_line(name, args):
    """One-line summary of a tool call for the tally / recent-actions list."""
    if not isinstance(args, dict):
        return ""
    if name == "bash":
        return str(args.get("cmd", ""))[:90]
    if name == "search":
        return str(args.get("query", ""))[:60]
    if "path" in args:
        extra = ""
        if name == "write":
            extra = f" ({len(str(args.get('content') or ''))} chars)"
        return str(args["path"]) + extra
    return ", ".join(f"{k}={str(v)[:40]}" for k, v in list(args.items())[:2])


_TESTY_RE = re.compile(r"\b(pytest|unittest|npm test|jest|go test|"
                       r"cargo (test|check)|tsc|ripgrep|lint|"
                       r"make (test|check)|--check)\b", re.IGNORECASE)


class Recorder:
    """THE RECORD + THE LEDGER.

    Every message entering history is appended verbatim to transcript.txt and
    transcript.jsonl before any elision can touch it, and the incremental
    ledger tracks task, pins, user messages, modified files, tool tally,
    thrash/revert status, latest note, and pending asks.
    """

    def __init__(self, session_dir=None, enabled=True):
        self.enabled = enabled
        self.session_dir = session_dir
        self.txt_path = None
        self.jsonl_path = None
        self.pins_path = None
        self.record_error = None
        self.seq = 0
        self.watermark = 1
        self.txt_lines = 0
        self.line_map = {}
        # --- ledger ---
        self.assignment = None
        self.pins = []
        self.user_msgs = []
        self.tally = {}
        self.files = {}
        self.recent = []
        self.edits = {}
        self.reverts = []
        self.results = []
        self.result_streak = []
        self.last_note = None
        self.pending = []
        self.last_file_op_seq = 0
        self.compactions = 0
        self._pending_calls = {}
        if enabled:
            self._open(session_dir)

    def _open(self, session_dir):
        base = session_dir or os.path.join(
            os.path.expanduser("~"), ".simple_harness", "sessions")
        try:
            self.session_dir = os.path.join(
                base, time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}")
            os.makedirs(self.session_dir, exist_ok=True)
            self.txt_path = os.path.join(self.session_dir, "transcript.txt")
            self.jsonl_path = os.path.join(self.session_dir, "transcript.jsonl")
            self.pins_path = os.path.join(self.session_dir, "pins.txt")
        except OSError as e:  # noqa: BLE001 - recording must never kill runs
            self.enabled = False
            self.record_error = str(e)

    def observe(self, history):
        """Record any not-yet-seen history messages (each gets a _seq)."""
        for i in range(1, len(history)):
            m = history[i]
            if not isinstance(m, dict) or "_seq" in m:
                continue
            if m.get("role") == "system":
                continue
            self._record(m)
        self.watermark = len(history)

    def _record(self, m):
        self.seq += 1
        m["_seq"] = self.seq
        role = m.get("role")
        content = str(m.get("content") or "")
        calls = m.get("tool_calls") or []
        if self.enabled:
            rec = {"seq": self.seq, "t": round(time.time(), 3), "role": role,
                   "content": content}
            if m.get("tool_call_id"):
                rec["tool_call_id"] = m.get("tool_call_id")
            if calls:
                rec["tool_calls"] = calls
            block = self._render_txt(self.seq, m, content, calls)
            try:
                with open(self.jsonl_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                with open(self.txt_path, "a", encoding="utf-8") as f:
                    f.write(block)
                self.line_map[self.seq] = self.txt_lines + 1
                self.txt_lines += block.count("\n")
            except OSError as e:  # noqa: BLE001
                self.enabled = False
                self.record_error = str(e)
        self._update_ledger(self.seq, role, content, calls, m)

    @staticmethod
    def _render_txt(seq, m, content, calls):
        head = f"=== #{seq} {m.get('role')}"
        if m.get("tool_call_id"):
            head += f" (id={m.get('tool_call_id')})"
        head += " ===\n"
        parts = [head]
        if content:
            parts.append(content.rstrip("\n") + "\n")
        for tc in calls:
            fn = (tc or {}).get("function") or {}
            parts.append(f"[tool_call {tc.get('id', '?')}] "
                         f"{fn.get('name', '?')} {fn.get('arguments', '')}\n")
        return "".join(parts)

    def _tally(self, name, attempts=0, failures=0):
        slot = self.tally.setdefault(name, [0, 0])
        slot[0] += attempts
        slot[1] += failures

    def _update_ledger(self, seq, role, content, calls, m):
        if role == "user":
            if _is_injected_user(content):
                return
            self.user_msgs.append((seq, content))
            if len(self.user_msgs) > _USERMSG_KEEP:
                self.user_msgs = self.user_msgs[-_USERMSG_KEEP:]
            if self.assignment is None and content.strip():
                self.assignment = (seq, content)
            self.pending.append((seq, content))
            return
        if role == "assistant":
            if content.strip() and not calls:
                self.last_note = (seq, content)
                self.pending = []
            for tc in calls:
                fn = (tc or {}).get("function") or {}
                name = fn.get("name") or "?"
                args, _err = parse_arguments(fn.get("arguments") or "", name)
                self._tally(name, attempts=1)
                self.recent.append({"id": tc.get("id"), "seq": seq,
                                    "tool": name,
                                    "line": _action_line(name, args),
                                    "ok": None})
                if len(self.recent) > _RECENT_ACTIONS:
                    self.recent = self.recent[-_RECENT_ACTIONS:]
                path = None
                if name in ("write", "edit", "replace_lines") \
                        and isinstance(args, dict):
                    path = str(args.get("path") or "?")
                    slot = self.files.setdefault(
                        path, {"write": 0, "edit": 0, "replace": 0,
                               "last": ""})
                    slot[{"replace_lines": "replace"}.get(name, name)] += 1
                    self.last_file_op_seq = seq
                    if name == "edit":
                        h_old = hash(args.get("old") or "")
                        h_new = hash(args.get("new") or "")
                        ring = self.edits.setdefault(path, [])
                        if any(o == h_new and n == h_old for (o, n) in ring):
                            if path not in self.reverts:
                                self.reverts.append(path)
                        ring.append((h_old, h_new))
                        if len(ring) > 12:
                            ring.pop(0)
                self._pending_calls[tc.get("id")] = (name, args, path)
            return
        if role == "tool":
            ok = _result_ok(content)
            self.result_streak.append(ok)
            if len(self.result_streak) > 8:
                self.result_streak = self.result_streak[-8:]
            head = content.splitlines()[0][:160] if content else ""
            self.results.append((seq, ok, head))
            if len(self.results) > 40:
                self.results = self.results[-40:]
            for a in reversed(self.recent):
                if a["id"] == m.get("tool_call_id"):
                    a["ok"] = ok
                    break
            pend = self._pending_calls.pop(m.get("tool_call_id"), None)
            if pend is not None:
                name, _args, path = pend
                if not ok:
                    self._tally(name, failures=1)
                if path and path in self.files:
                    self.files[path]["last"] = head

    def _resolved(self):
        if not self.last_file_op_seq:
            return False
        seen_pass = False
        for seq, ok, head in self.results:
            if seq <= self.last_file_op_seq:
                continue
            if not ok:
                return False
            if head.startswith("bash (exit 0)") and _TESTY_RE.search(head):
                seen_pass = True
        return seen_pass

    def status(self):
        warnings = []
        for path in self.reverts:
            warnings.append(f"[REVERT {path}]")
        for path, ring in self.edits.items():
            n = self.files.get(path, {}).get("edit", 0)
            if n >= 4:
                warnings.append(f"[THRASH {path} x{n}]")
            seen = {}
            for pair in ring:
                seen[pair] = seen.get(pair, 0) + 1
            if any(cnt >= 2 for cnt in seen.values()):
                warnings.append(f"[REPEAT-EDIT {path}]")
        if len(self.result_streak) >= 3 and not any(self.result_streak[-3:]):
            return "STALLED", warnings
        if self._resolved():
            return "RESOLVED", warnings
        if warnings:
            return "OSCILLATING", warnings
        return "PROGRESSING", warnings

    def add_pin(self, text):
        t = " ".join(str(text).split())
        if not t:
            return list(self.pins)
        if len(t) > _PIN_MAX_CHARS:
            t = t[:_PIN_MAX_CHARS] + "..."
        self.pins.append(t)
        if self.enabled:
            try:
                with open(self.pins_path, "a", encoding="utf-8") as f:
                    f.write(t + "\n")
            except OSError:  # noqa: BLE001
                pass
        return list(self.pins)

    def reset_lineage(self):
        """Start a new lineage on /reset; the on-disk record stays append-only."""
        self.assignment = None
        self.user_msgs = []
        self.pending = []
        self.last_note = None
        self.files = {}
        self.tally = {}
        self.recent = []
        self.edits = {}
        self.reverts = []
        self.results = []
        self.result_streak = []
        self.last_file_op_seq = 0
        self._pending_calls = {}
        self.note_event("reset", "history cleared by /reset; the ledger "
                                 "re-anchors on the next user message")

    def note_event(self, kind, detail=""):
        if not self.enabled:
            return
        block = f"\n--- {kind}: {detail} ---\n"
        try:
            with open(self.txt_path, "a", encoding="utf-8") as f:
                f.write(block)
            with open(self.jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"event": kind, "detail": detail,
                                    "t": round(time.time(), 3)},
                                   ensure_ascii=False) + "\n")
            self.txt_lines += block.count("\n")
        except OSError:  # noqa: BLE001
            pass

    def read_block(self, ln):
        """Return (text, error) for the record block containing 1-based line `ln`."""
        if not self.enabled or not self.txt_path:
            return "", "recording disabled (--no-record) — nothing to show"
        try:
            with open(self.txt_path, encoding="utf-8") as f:
                lines = f.read().splitlines()
        except OSError as e:
            return "", f"cannot read the record: {e}"
        if not 1 <= ln <= len(lines):
            return "", f"line {ln} is outside the record (1..{len(lines)})"

        def _is_head(line):
            return line.startswith("=== #") or line.startswith("--- ")

        start = ln - 1
        while start > 0 and not _is_head(lines[start]):
            start -= 1
        end = start + 1
        while end < len(lines) and not _is_head(lines[end]):
            end += 1
        return "\n".join(lines[start:end]).rstrip(), ""

    def render_range(self, seqs, tool_cap=_TOOL_RESULT_MAX_CHARS):
        if not self.enabled or not seqs:
            return ""
        want = set(int(s) for s in seqs)
        recs = []
        try:
            with open(self.jsonl_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("seq") in want:
                        recs.append(rec)
        except OSError:
            return ""
        return _serialize_head(recs)


def _recorder(args):
    r = getattr(args, "_recorder", None)
    if r is None:
        r = Recorder(session_dir=getattr(args, "transcript_dir", None),
                     enabled=not getattr(args, "no_record", False))
        args._recorder = r
    return r


# ----------------------------------------------------------------------------
# Tiers 0 + 1: structural elision and the pressure ladder (model-free)
# ----------------------------------------------------------------------------

def _elide_tool_results(history, keep_last, recorder):
    """Tier 0: collapse old tool RESULT bodies to previews; keep the last
    `keep_last` verbatim, and never touch the live (last) tool-call group."""
    tool_idx = [i for i, m in enumerate(history)
                if isinstance(m, dict) and m.get("role") == "tool"]
    if not tool_idx:
        return 0
    last_grp = max((i for i, m in enumerate(history)
                    if isinstance(m, dict) and m.get("role") == "assistant"
                    and m.get("tool_calls")), default=None)
    if last_grp is None:
        targets = tool_idx
    else:
        targets = [i for i in tool_idx if i < last_grp]
    if keep_last > 0:
        targets = targets[:-keep_last]
    base_seq = _newest_usage_seq(history)
    n = 0
    for i in targets:
        m = history[i]
        content = str(m.get("content") or "")
        if not content.strip() \
                or content.startswith(_ELIDE_TOOL_HEAD) \
                or content == _OMISSION_MARKER:
            continue
        est_new = (len(_ELIDE_TOOL_HEAD)
                   + min(len(content), _TOOL_PREVIEW_CHARS) + 72)
        if len(content) - est_new < _ELIDE_MIN_SAVINGS:
            continue
        seq = m.get("_seq")
        ln = recorder.line_map.get(seq) if recorder else None
        preview = " ".join(content[:_TOOL_PREVIEW_CHARS].split())
        ref = f"; full text: record line {ln}" if ln else ""
        new = (f"{_ELIDE_TOOL_HEAD}{preview}... ({len(content)} chars"
               f" total{ref})]")
        m["_full_content"] = m.get("_full_content", content)
        m["_elided_chars"] = m.get("_elided_chars", 0) + len(content) - len(new)
        m["_elided_after"] = base_seq
        m["content"] = new
        n += 1
    return n


def _elide_prose(history, recorder, user):
    """Tier 1: collapse old prose (assistant notes or user messages) to a
    one-line preview, protecting pinned assignment, last user, latest note,
    and recent tail."""
    first_user = None
    last_user = None
    for i, m in enumerate(history):
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        if _is_injected_user(m.get("content")):
            continue
        if first_user is None:
            first_user = i
        last_user = i
    note_idx = None
    if not user:
        for i in range(len(history) - 1, 0, -1):
            m = history[i]
            if isinstance(m, dict) and m.get("role") == "assistant" \
                    and not m.get("tool_calls") \
                    and str(m.get("content") or "").strip():
                note_idx = i
                break
    floor = max(1, len(history) - _PROSE_TAIL_PROTECT)
    base_seq = _newest_usage_seq(history)
    n = 0
    for i in range(1, len(history)):
        if i >= floor or i in (first_user, last_user, note_idx):
            continue
        m = history[i]
        if not isinstance(m, dict) or m.get("role") != ("user" if user
                                                       else "assistant"):
            continue
        content = str(m.get("content") or "")
        if not content.strip() or content.startswith(_ELIDE_PROSE_HEAD) \
                or content.startswith(_COMPACT_MARKER) \
                or content == _OMISSION_MARKER:
            continue
        est_new = (len(_ELIDE_PROSE_HEAD)
                   + min(len(content), _PROSE_PREVIEW_CHARS) + 72)
        if len(content) - est_new < _ELIDE_MIN_SAVINGS:
            continue
        seq = m.get("_seq")
        ln = recorder.line_map.get(seq) if recorder else None
        preview = " ".join(content[:_PROSE_PREVIEW_CHARS].split())
        ref = f"; full text: record line {ln}" if ln else ""
        new = (f"{_ELIDE_PROSE_HEAD}{preview}... ({len(content)} chars"
               f" total{ref})]")
        m["_full_content"] = m.get("_full_content", content)
        m["_elided_chars"] = m.get("_elided_chars", 0) + len(content) - len(new)
        m["_elided_after"] = base_seq
        m["content"] = new
        n += 1
    return n


def _usable_window(args):
    n_ctx = server_ctx_tokens(args)
    reserve = _scaled_reserve(n_ctx, args)
    if n_ctx <= reserve:
        n_ctx = max(n_ctx, _MIN_COMPACT_TOKENS + reserve)
    return n_ctx - reserve, n_ctx, reserve


def _adaptive_keep_tokens(args):
    usable, _n, _r = _usable_window(args)
    return int(max(_KEEP_MIN_TOKENS,
                   min(_KEEP_MAX_TOKENS, usable * _KEEP_FRACTION)))


_PRESSURE_BANDS = ((_PRESSURE_IDLE, "60"), (_PRESSURE_T0, "75"),
                   (_PRESSURE_T1, "85"), (_PRESSURE_T2, "93"))


def _pressure_band(p):
    band, name = 0, "idle"
    for i, (thr, nm) in enumerate(_PRESSURE_BANDS):
        if p < thr:
            break
        band, name = i + 1, nm
    return band, name


def _pressure_state(args):
    st = getattr(args, "_pressure_log", None)
    if st is None:
        st = {"band": 0, "announced": 0, "quiet": 0, "cycle": 0}
        args._pressure_log = st
    return st


def _reset_pressure(args):
    _pressure_state(args).update(band=0, announced=0, quiet=0, cycle=0)


def _note_pressure(args, p, n_elided, actions, sink):
    band, band_name = _pressure_band(p)
    st = _pressure_state(args)
    escalated = band > st["announced"]
    if n_elided:
        st["quiet"] += n_elided
        st["cycle"] += n_elided
    st["band"] = band
    if sink is None or not actions:
        return
    if not escalated and st["quiet"] < _PRESSURE_NOTICE_EVERY:
        return
    if escalated:
        msg = (f"context pressure {p:.0%} of the usable window — pressure "
               f"ladder at the {band_name}% band: " + "; ".join(actions)
               + "; full texts stay in the record (/transcript, "
                 "/show <line>)")
    else:
        msg = (f"context pressure {p:.0%}: {st['quiet']} old item(s) elided "
               f"since the last notice ({st['cycle']} this fill cycle); "
               "full texts stay in the record (/transcript, /show <line>)")
    st["announced"] = max(st["announced"], band)
    st["quiet"] = 0
    sink.info(msg)


def apply_pressure(history, args, recorder, sink=None):
    """Tiers 0+1: deterministic, model-free reductions as the context fills."""
    usable, _n_ctx, _reserve = _usable_window(args)
    if usable <= 0 or len(history) < 3:
        return ""
    p = history_tokens(history) / usable
    k = getattr(args, "keep_tool_results", None) or _KEEP_TOOL_RESULTS
    actions = []
    counts = []
    keep = None
    if p >= _PRESSURE_T1:
        keep = max(1, k - 1)
    elif p >= _PRESSURE_T0:
        keep = k
    elif p >= _PRESSURE_IDLE:
        keep = k + 1
    if keep is not None:
        n = _elide_tool_results(history, keep, recorder)
        if n:
            counts.append(n)
            actions.append(f"{n} old tool result(s) elided (last {keep} kept)")
    if p >= _PRESSURE_T0:
        msgs, n_comp = _compact_completed_calls(history)
        if n_comp:
            history[:] = msgs
            counts.append(n_comp)
            actions.append(f"args of {n_comp} completed tool call(s) compacted")
    if p >= _PRESSURE_T1:
        n = _elide_prose(history, recorder, user=False)
        if n:
            counts.append(n)
            actions.append(f"{n} old assistant note(s) elided")
    if p >= _PRESSURE_T2:
        n = _elide_prose(history, recorder, user=True)
        if n:
            counts.append(n)
            actions.append(f"{n} old user message(s) elided")
    _note_pressure(args, p, sum(counts), actions, sink)
    return "; ".join(actions)


# ----------------------------------------------------------------------------
# Tier 2: the deterministic SESSION BRIEFING
# ----------------------------------------------------------------------------

def _quote(text, cap, recorder=None, seq=None):
    t = str(text or "").strip()
    ln = recorder.line_map.get(seq) if (recorder and seq) else None
    ref = f"  [record line {ln}]" if ln else ""
    if len(t) <= cap:
        return t + ref
    tail = f"; full text: record line {ln}" if ln else ""
    return t[:cap].rstrip() + f" [...clipped, {len(t)} chars total{tail}]"


def build_briefing(recorder, args, reason="", handoff=None, tail_note=None):
    """Build the deterministic SESSION BRIEFING from the ledger."""
    r = recorder
    usable, _n, _r = _usable_window(args)
    total_cap = int(min(_BRIEFING_TOTAL_CHARS,
                        max(2500, usable * _CHAR_TOKEN_RATIO * 0.45)))
    L = []
    A = L.append
    A(f"handed off at {time.strftime('%Y-%m-%d %H:%M:%S')}"
      + (f" ({reason})" if reason else "")
      + ". Rebuilt from the verbatim session record — not from an earlier"
        " summary. The full record is on disk; see THE RECORD at the end.")
    A("")
    A("TASK (pinned from the first user message of this session, verbatim):")
    if r.assignment:
        A(_quote(r.assignment[1], _TASK_MAX_CHARS, r, r.assignment[0]))
    else:
        A("(no user task recorded yet)")
    if r.pins:
        A("")
        A("USER PINS (manual /pin lines, verbatim, authoritative):")
        for pin in r.pins:
            A("- " + pin)
    if r.user_msgs:
        A("")
        A("USER MESSAGES (oldest first, verbatim; a later line SUPERSEDES an"
          " earlier one when they conflict):")
        for seq, text in r.user_msgs[-5:]:
            A(_quote(text, _USERMSG_MAX_CHARS, r, seq))
    if r.files:
        A("")
        A("MODIFIED FILES (deduplicated, most recent last):")
        items = list(r.files.items())[-_FILES_MAX:]
        for path, slot in items:
            ops = ", ".join(f"{k} x{slot[k]}"
                            for k in ("write", "edit", "replace")
                            if slot.get(k))
            last = f"; last: {slot['last']}" if slot.get("last") else ""
            A(f"- {path} ({ops}){last}")
        if len(r.files) > _FILES_MAX:
            A(f"- ... and {len(r.files) - _FILES_MAX} more (see the record)")
    status, warnings = r.status()
    A("")
    A("ACTION TALLY:")
    A(", ".join(f"{name} x{v[0]}" + (f" ({v[1]} failed)" if v[1] else "")
                for name, v in sorted(r.tally.items())) or "(no tool calls yet)")
    A(f"Status: {status}" + ("  " + " ".join(warnings) if warnings else ""))
    if r.recent:
        A("")
        A("RECENT ACTIONS (oldest first; #n is the record message id):")
        for a in r.recent:
            ok = "" if a["ok"] is None else (" ok" if a["ok"] else " FAILED")
            A(f"#{a['seq']} {a['tool']} {a['line']}{ok}")
    if r.last_note:
        A("")
        A("LATEST ASSISTANT NOTE (the previous instance's own words,"
          " verbatim):")
        A(_quote(r.last_note[1], _NOTE_MAX_CHARS, r, r.last_note[0]))
    if r.pending:
        A("")
        A("PENDING USER REQUESTS (unanswered — address these):")
        for seq, text in r.pending[-3:]:
            A("- " + _quote(text, _USERMSG_MAX_CHARS, r, seq))
    if tail_note:
        A("")
        A("NOTE: " + tail_note)
    if handoff:
        A("")
        A("HANDOFF (model-written; every section above is deterministic):")
        A(str(handoff).strip())
    A("")
    if r.enabled and r.txt_path:
        p = r.txt_path
        A("THE RECORD — the full verbatim transcript of this session:")
        A(p)
        A("Every message above — including everything elided from context —"
          " is in that file, one block per message with a '=== #N role ==='"
          " header line. When you are unsure about an earlier detail (an"
          " exact error string, an earlier version of a file, a decision, a"
          " URL), DO NOT guess and DO NOT re-derive it — look it up:")
        A(f"  bash(\"grep -n '<keyword>' '{p}'\")")
        A(f"  then read(\"{p}\", start_line=<the grep line>, max_lines=40)")
        A("The record is a READ-ONLY reference for recovery: never re-run a"
          " write/edit/bash from it unless the task calls for that action"
          " right now.")
    else:
        A("THE RECORD: session recording is disabled (--no-record) or broken"
          + (f" ({r.record_error})" if r.record_error else "")
          + " — content elided from context is NOT recoverable. Re-derive"
            " carefully or ask the user instead of guessing.")
    text = "\n".join(L)
    if len(text) > total_cap:
        text = clip(text, total_cap)
    return text


# ----------------------------------------------------------------------------
# Tier 3: the optional model-written handoff (only with --summary-url)
# ----------------------------------------------------------------------------

def _optional_handoff(history, cut, args, stats, sink):
    surl = getattr(args, "summary_url", None)
    if not surl:
        return None
    recorder = _recorder(args)
    if not recorder.enabled:
        return None
    seqs = [m.get("_seq") for m in history[1:cut]
            if isinstance(m, dict) and m.get("_seq")
            and not str(m.get("content") or "").startswith(_COMPACT_MARKER)]
    if not seqs:
        return None
    transcript = recorder.render_range(seqs)
    if not transcript.strip():
        return None
    budget = getattr(args, "compact_tokens", None) or 1500
    task = clip(recorder.assignment[1], _TASK_MAX_CHARS) \
        if recorder.assignment else "(unknown)"
    asks = "\n".join(f"- {clip(t, _USERMSG_MAX_CHARS)}"
                     for _s, t in recorder.user_msgs[-5:]) or "- (none)"
    prompt = ("[Task — pinned from the first user message]:\n" + task
              + "\n\n[User asks so far, oldest first]:\n" + asks
              + "\n\n[Conversation fragment being compacted away — the"
                " OLDER part of the same session]\n\n" + transcript
              + "\n\n---\n\n" + HANDOFF_PROMPT)
    summary_ctx = _summary_ctx_tokens(args)
    room = max(512, summary_ctx
               - _summary_max_tokens(args, budget) - 256)
    if len(prompt) > room * _CHAR_TOKEN_RATIO:
        prompt = ("[...older part trimmed to fit...]\n\n"
                  + prompt[-int(room * _CHAR_TOKEN_RATIO * 0.9):])
    req = [{"role": "user", "content": prompt}]
    try:
        reply = post_chat(surl, req,
                          model=getattr(args, "summary_model", None)
                          or args.model,
                          api_key=getattr(args, "api_key", None),
                          temperature=0.0,
                          max_tokens=_summary_max_tokens(args, budget),
                          show_think=False,
                          timeout=min(float(getattr(args, "timeout", 600)),
                                      120.0),
                          quiet=True,
                          chat_template_kwargs=_summary_chat_kwargs(args))
        _emit_stats(stats, reply, req, sink, label="handoff")
        text, ok, _why = _extract_summary(reply, args, sink, "handoff")
        if not ok:
            return None
        return clip(text, int(budget * _CHAR_TOKEN_RATIO))
    except Exception as e:  # noqa: BLE001 - enrichment must never block
        if sink is not None:
            sink.info(f"handoff enrichment failed ({e.__class__.__name__}:"
                      f" {e}); using the deterministic briefing alone")
        return None


# ----------------------------------------------------------------------------
# The hard compaction (Tier 2, plus Tier 3 when configured)
# ----------------------------------------------------------------------------

def _deterministic_compact(history, args, stats, sink=None,
                           reason="threshold", force=False):
    """Tier 2: hard compaction with zero model calls on the default path."""
    if len(history) < 3:
        args._last_compact_error = "history too short to compact (< 3 messages)"
        return False
    recorder = _recorder(args)
    recorder.observe(history)

    forced = force
    cut = None
    if not forced:
        cut = select_cut(history, args,
                         keep_recent_tokens=_adaptive_keep_tokens(args),
                         token_overhead=_token_overhead(history))
        if cut is None:
            args._last_compact_error = ("nothing to compact: the history is"
                                        " within the adaptive keep budget")
            return False
        if cut <= 1:
            forced = True
        elif reason == "overflow" and (
                cut >= len(history)
                or any(isinstance(history[i], dict)
                       and history[i].get("role") == "tool"
                       for i in range(cut, len(history)))):
            forced = True

    if forced:
        last_user = max((i for i, m in enumerate(history)
                         if isinstance(m, dict) and m.get("role") == "user"),
                        default=1)
        keep_question = history[last_user] if last_user >= 1 else None
        handoff = _optional_handoff(history, len(history), args, stats, sink)
        briefing = build_briefing(
            recorder, args, reason=reason, handoff=handoff,
            tail_note=("the recent tail was dropped while recovering from"
                       " context overflow — check RECENT ACTIONS and the"
                       " record before proceeding"))
        marker = {"role": "system", "content": _COMPACT_MARKER + briefing}
        new_history = [history[0], marker]
        if keep_question is not None:
            new_history.append(keep_question)
        n_dropped = len(history) - 1
    else:
        handoff = _optional_handoff(history, cut, args, stats, sink)
        briefing = build_briefing(recorder, args, reason=reason, handoff=handoff)
        if cut < len(history) and str(history[cut].get("content") or "") \
                .startswith(_COMPACT_MARKER):
            cut += 1
        n_dropped = cut - 1
        new_history = [history[0],
                       {"role": "system",
                        "content": _COMPACT_MARKER + briefing},
                       *history[cut:]]
    history[:] = new_history
    args._history_epoch = getattr(args, "_history_epoch", 0) + 1
    _reset_pressure(args)
    recorder.compactions += 1
    recorder.note_event("compaction",
                        f"{reason}; {n_dropped} message(s) replaced by the"
                        f" session briefing; the record keeps everything")
    if sink is not None:
        sink.info(f"context compacted ({reason}): deterministic briefing"
                  f" ({len(briefing)} chars), {max(0, len(history) - 2)}"
                  f" message(s) kept, {n_dropped} older message(s) live on"
                  " in the record")
    usable, _n_ctx, _reserve = _usable_window(args)
    if not forced and history_tokens(history) > usable:
        return _deterministic_compact(history, args, stats, sink,
                                      reason=reason + "+forced", force=True)
    return True


def maybe_model_compact(history, args, stats, sink=None, reason="threshold"):
    """v3.0 truncation-first compaction."""
    recorder = _recorder(args)
    recorder.observe(history)
    usable, _n_ctx, _reserve = _usable_window(args)
    apply_pressure(history, args, recorder, sink)
    current_tokens = history_tokens(history)
    if current_tokens <= usable:
        return False
    try:
        did = _deterministic_compact(history, args, stats, sink, reason=reason)
    except Exception as e:  # noqa: BLE001 - compaction must never kill the loop
        args._last_compact_error = f"{e.__class__.__name__}: {e}"
        if sink is not None:
            sink.info(f"compaction failed ({e}); falling back to trimming")
        did = False
    trigger_chars = int(min(usable * _CHAR_TOKEN_RATIO, HISTORY_BUDGET))
    if not did:
        if getattr(args, "_last_compact_error", None) is None:
            args._last_compact_error = (
                f"no compaction ran — measured {current_tokens} tokens vs"
                f" trigger {usable} (char estimate "
                f"{sum(est_message_tokens(m) for m in history)} tokens)")
        args._compact_failures = getattr(args, "_compact_failures", 0) + 1
        if args._compact_failures > 3:
            last = args._last_compact_error or "no reason recorded"
            if sink is not None:
                sink.info(f"compaction keeps failing; trimming history "
                          f"mechanically (last error: {last})")
            trim_history(history, sink, budget=trigger_chars)
            args._compact_failures = 0
    else:
        args._compact_failures = 0
        args._last_compact_error = None
    trim_history(history, sink, budget=trigger_chars)
    return did


def is_context_overflow(err):
    text = str(err)
    return "HTTP 413" in text or bool(_OVERFLOW_RE.search(text))


def is_recoverable_length(reply, n_ctx):
    u = reply.usage or {}
    if reply.finish_reason != "length":
        return False
    if u.get("completion_tokens"):
        return False
    pt = u.get("prompt_tokens")
    return bool(pt) and pt >= int(n_ctx * 0.99)


def overflow_recovery(history, args, stats, sink=None, reply=None, err=None):
    """Exactly one compact-and-retry attempt after a context overflow."""
    if getattr(args, "_overflow_recovered", False):
        if sink:
            sink.info(
                "context overflow recovery failed after one compact-and-retry "
                "attempt. Try reducing context or switching to a larger-context model.")
        return False
    args._overflow_recovered = True
    did = False
    try:
        did = _deterministic_compact(history, args, stats, sink,
                                     reason="overflow")
    except Exception as e:  # noqa: BLE001 - recovery must not kill the loop
        if sink:
            sink.info(f"overflow compaction failed: {e}")
        cur = e.__cause__ or e.__context__
        depth = 0
        while cur is not None and depth < 4:
            if sink:
                sink.info(f"  caused by: {cur}")
            cur, depth = cur.__cause__ or cur.__context__, depth + 1
    if not did:
        if sink:
            sink.info("overflow: nothing to compact — reduce context "
                      "or restart with a larger --ctx-size")
        return False
    return True


def _compact_completed_calls(messages):
    """Shrink large arguments of tool calls that have already run."""
    executed_ids = {m.get("tool_call_id") for m in messages
                    if m.get("role") == "tool" and m.get("tool_call_id")}
    compacted = 0
    out = list(messages)
    for idx, msg in enumerate(out):
        if msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls")
        if not calls:
            continue
        new_calls = []
        changed = False
        shrunk = 0
        for call in calls:
            if call.get("id") not in executed_ids:
                new_calls.append(call)
                continue
            fn = call.get("function", {})
            args = fn.get("arguments", "")
            if len(args) < 512:
                new_calls.append(call)
                continue
            try:
                parsed = json.loads(args)
            except (json.JSONDecodeError, TypeError):
                new_calls.append(call)
                continue
            summary = {}
            for key, val in parsed.items():
                if isinstance(val, str) and len(val) > 200:
                    summary[key] = f"<{len(val)} chars>"
                elif isinstance(val, (list, dict)):
                    summary[key] = f"<{len(str(val))} chars>"
                else:
                    summary[key] = val
            new_args = json.dumps(summary, ensure_ascii=False)
            new_calls.append({**call, "function": {**fn, "arguments": new_args}})
            changed = True
            compacted += 1
            shrunk += len(args) - len(new_args)
        if changed:
            nm = {**msg, "tool_calls": new_calls}
            if shrunk > 0:
                nm["_elided_chars"] = msg.get("_elided_chars", 0) + shrunk
                nm["_elided_after"] = _newest_usage_seq(messages)
            out[idx] = nm
    return out, compacted


def server_ctx_tokens(args):
    """Resolve the server's context window."""
    cached = getattr(args, "_ctx_tokens", None)
    if cached:
        return cached
    n_ctx = None
    base = str(getattr(args, "url", "")).split("/v1")[0].rstrip("/")
    for path in ("/props", "/v1/props"):
        try:
            with urllib.request.urlopen(base + path, timeout=3) as r:
                data = json.loads(r.read().decode("utf-8", "replace"))
            if isinstance(data.get("n_ctx"), int) and data["n_ctx"] > 0:
                n_ctx = data["n_ctx"]
                break
            if isinstance(data, dict):
                for v in data.values():
                    if isinstance(v, dict) and isinstance(v.get("n_ctx"), int):
                        n_ctx = v["n_ctx"]
                        break
            if n_ctx:
                break
        except Exception:  # noqa: BLE001 - props is best-effort
            continue
    if n_ctx is None and hasattr(args, "ctx_size") and getattr(args, "ctx_size"):
        try:
            n_ctx = int(getattr(args, "ctx_size"))
        except Exception:
            pass
    if n_ctx is None:
        try:
            with urllib.request.urlopen(base + "/v1/models", timeout=3) as r:
                data = json.loads(r.read().decode("utf-8", "replace"))
            for m in data.get("data") or []:
                meta = m.get("meta") or {}
                n_train = meta.get("n_ctx_train") or m.get("context_length")
                if isinstance(n_train, int) and n_train > 0:
                    n_ctx = n_train
                    break
        except Exception:
            pass
    if n_ctx is None:
        n_ctx = _DEFAULT_CTX_TOKENS
        args._ctx_source = "default"
    else:
        args._ctx_source = "measured"
    args._ctx_tokens = n_ctx
    return n_ctx


def trim_history(history, sink=None, budget=HISTORY_BUDGET):
    """Compact conversation history mechanically as a last-resort floor."""
    compacted, n_compacted = _compact_completed_calls(history)
    history[:] = compacted

    target_chars = int(budget * (1 - _COMPACTION_HEADROOM))
    trimmed = False
    while _history_chars(history) > target_chars:
        last_asst = max((i for i, m in enumerate(history)
                         if m.get("role") == "assistant"), default=-1)
        protected = {0} | set(range(max(1, last_asst), len(history)))
        target_idx = None
        for i in range(1, len(history)):
            if (i not in protected and history[i].get("role") == "tool"
                    and history[i].get("content") != _OMISSION_MARKER):
                target_idx = i
                break
        if target_idx is None:
            break
        history[target_idx]["content"] = _OMISSION_MARKER
        trimmed = True

    if trimmed and sink is not None:
        sink.info("context trimmed: older tool outputs omitted")
    if n_compacted > 0 and sink is not None:
        sink.info(f"tool call arguments compacted: {n_compacted} calls")
    return history


# ----------------------------------------------------------------------------
# agent loop — native tool calling
# ----------------------------------------------------------------------------

def _confirm_prompt(name, args_dict):
    """One-line description of what a tool call is about to do."""
    if name == "bash":
        return str((args_dict or {}).get("cmd", "?"))
    if not isinstance(args_dict, dict):
        return str(args_dict)
    if "path" in args_dict:
        return str(args_dict["path"])
    keys = ", ".join(f"{k}={v!r}" for k, v in list(args_dict.items())[:3])
    return keys or "(no arguments)"


def run_turn(history, args, stats, sink=None):
    """Run one turn: send to model, run any tool calls, repeat.

    Everything the user sees is emitted on `sink`, so the REPL, the web UI and
    tests all drive this same loop. Returns (ok, steps_used)."""
    if sink is None:
        sink = Sink()

    # Observe any new messages before compaction or requests so the record
    # always wins the race with elision, and run pre-send compaction in case
    # a large user prompt pushed the history over budget.
    maybe_model_compact(history, args, stats, sink)

    ctk = None
    if getattr(args, "no_think", False):
        ctk = {"enable_thinking": False}

    for step in range(args.max_steps):
        try:
            reply = post_chat(args.url, history, model=args.model,
                              api_key=getattr(args, "api_key", None),
                              temperature=args.temp, max_tokens=args.max_tokens,
                              show_think=args.show_think, timeout=args.timeout,
                              on_delta=lambda kind, text: sink.delta(kind, text),
                              quiet=True, tools=TOOLS, chat_template_kwargs=ctk)
        except RuntimeError as e:
            if not is_context_overflow(e):
                raise
            if not overflow_recovery(history, args, stats, sink, err=e):
                raise RuntimeError(
                    "Context overflow recovery failed after one "
                    "compact-and-retry attempt. Try reducing context or "
                    "switching to a larger-context model.") from e
            continue
        _emit_stats(stats, reply, history, sink, args=args)

        if is_recoverable_length(reply, server_ctx_tokens(args)):
            if not overflow_recovery(history, args, stats, sink, reply=reply):
                raise RuntimeError(
                    "Context overflow recovery failed after one "
                    "compact-and-retry attempt. Try reducing context or "
                    "switching to a larger-context model.")
            continue

        text, _hidden_len, _hidden = strip_inline_think(reply.content)
        sink.message("content", text)

        tool_calls = reply.tool_calls or []

        if tool_calls:
            assistant_msg = {
                "role": "assistant",
                "content": text or "",
                "tool_calls": [
                    {"id": tc["id"] or f"call_{step}_{i}",
                     "type": "function",
                     "function": {"name": tc["name"],
                                  "arguments": tc["arguments"]}}
                    for i, tc in enumerate(tool_calls)
                ],
            }
            u = reply.usage or {}
            pt = u.get("prompt_tokens")
            if isinstance(pt, int) and pt > 0:
                assistant_msg["usage_prompt_tokens"] = pt
                args._ctx_in_use = pt
            history.append(assistant_msg)
            for call in history[-1]["tool_calls"]:
                name = call["function"]["name"]
                cid = call["id"]
                parsed, err = parse_arguments(call["function"]["arguments"], name)

                if err is not None:
                    result = err
                    sink.tool_start(name, call["function"]["arguments"][:200])
                else:
                    sink.tool_start(name, parsed)
                    if sink.confirm(name, _confirm_prompt(name, parsed)):
                        result = run_tool(name, parsed)
                    else:
                        result = (f"{name} was skipped by the user. "
                                  f"Do not retry it.")
                sink.tool_result(name, result)
                history.append({"role": "tool", "tool_call_id": cid,
                                "content": result})
            maybe_model_compact(history, args, stats, sink)
            continue

        # --- No tool calls: final answer (or empty reply) ---
        if not text.strip():
            if step < args.max_steps - 1:
                sink.info("empty reply (finish_reason=%s); asking once more"
                          % reply.finish_reason)
                history.append({"role": "user",
                                "content": "Your last reply was empty. "
                                           "Please answer now."})
                maybe_model_compact(history, args, stats, sink)
                continue
            sink.info("empty reply; step budget exhausted")
            sink.done(False)
            return False, step + 1

        already = history and history[-1].get("role") == "assistant" \
            and not history[-1].get("tool_calls")
        if text.strip() and not already:
            msg = {"role": "assistant", "content": text}
            u = reply.usage or {}
            pt = u.get("prompt_tokens")
            if isinstance(pt, int) and pt > 0:
                msg["usage_prompt_tokens"] = pt
            history.append(msg)
        elif text.strip():
            history[-1]["content"] = text
            u = reply.usage or {}
            pt = u.get("prompt_tokens")
            if isinstance(pt, int) and pt > 0:
                history[-1]["usage_prompt_tokens"] = pt

        if reply.finish_reason == "length":
            sink.info("reply hit the token limit — it may be truncated; "
                      "ask me to continue if so")
        maybe_model_compact(history, args, stats, sink)
        sink.done(True)
        return True, step + 1

    sink.info("step budget exhausted before a final answer; "
              "ask me to continue")
    sink.done(False)
    return False, args.max_steps


# ----------------------------------------------------------------------------
# REPL
# ----------------------------------------------------------------------------

def probe_server(chat_url, label="status"):
    """Best-effort /models read so the banner states what the server runs."""
    base = chat_url.split("/chat/completions")[0]
    try:
        with urllib.request.urlopen(base + "/models", timeout=3) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        ids = ", ".join(str(m.get("id", "?")) for m in data.get("data", [])[:4])
        print(f"  {label}: connected — model(s): {ids or 'not reported'}")
    except Exception as e:  # noqa: BLE001 - probe must never be fatal
        print(f"  {label}: cannot reach the server yet "
              f"({e.__class__.__name__}); check the URL — "
              f"I will retry when you send a message.")


def probe_summary_server(args):
    """Startup check of the optional summary server."""
    surl = getattr(args, "summary_url", None)
    if not surl:
        return
    base = str(surl).split("/v1")[0].rstrip("/")
    try:
        with urllib.request.urlopen(base + "/models", timeout=3) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        ids = ", ".join(str(m.get("id", "?"))
                        for m in (data.get("data") or [])[:4]) or "not reported"
    except Exception as e:  # noqa: BLE001 - probe must never be fatal
        ids = f"unavailable ({e.__class__.__name__})"
    print(f"  summary   : {surl}")
    print(f"              model(s): {ids}, n_ctx={_summary_ctx_tokens(args)}")
    try:
        budget = getattr(args, "summary_think_budget", None)
        if budget is None:
            budget = _SUMMARY_THINK_BUDGET_DEFAULT
        reply = post_chat(
            surl,
            [{"role": "user", "content": "Reply with the single word: ok"}],
            model=getattr(args, "summary_model", None) or args.model,
            api_key=getattr(args, "api_key", None),
            temperature=0.0,
            max_tokens=16 + min(2048, max(0, int(budget))),
            show_think=False, timeout=min(getattr(args, "timeout", 600.0), 180.0),
            quiet=True, chat_template_kwargs=_summary_chat_kwargs(args))
        content, _hl, _ht = strip_inline_think((reply.content or "").strip())
        reasoning = (reply.reasoning or "").strip()
        if content:
            print(f"  summary ping: ok ({len(content)} chars of content, "
                  f"{len(reasoning)} chars of reasoning, "
                  f"finish_reason={reply.finish_reason})")
        elif reasoning:
            print(f"  summary ping: reached, but the ANSWER was empty while "
                  f"{len(reasoning)} chars arrived as reasoning "
                  f"(finish_reason={reply.finish_reason}). Raise "
                  "--summary-think-budget if this line reappears.")
        else:
            print(f"  summary ping: reached, but the reply was EMPTY "
                  f"(finish_reason={reply.finish_reason}). Check the model / "
                  "chat template (llama-server: start it with --jinja) or "
                  "pass --summary-model <name>.")
    except Exception as e:  # noqa: BLE001 - probe must never be fatal
        print(f"  summary ping: FAILED ({e.__class__.__name__}: {e}) — "
              "handoff enrichment will fail; the deterministic briefing is "
              "unaffected; check the URL and that the server is up.")


def format_stats(history, stats, args=None):
    """Build a human-readable stats summary shared by REPL and web UI."""
    extra = ""
    if args is not None:
        rec = _recorder(args)
        extra = f", compactions {rec.compactions}"
        if rec.enabled and rec.txt_path:
            extra += f", record {rec.txt_path}"
        usable = _usable_window(args)[0]
        if usable > 0 and len(history) > 1:
            p = history_tokens(history) / usable
            bn = _pressure_band(p)[1]
            pl = _pressure_state(args)
            extra += (f", ctx {p:.0%}"
                      + (f", ladder at the {bn}% band" if bn != "idle"
                         else " (ladder idle)")
                      + f", {pl['cycle']} item(s) elided to previews"
                        " since the last compaction")
    return (f"requests {stats.requests}, prompt tokens {stats.prompt_tokens}, "
            f"gen tokens {stats.gen_tokens}, turns {stats.turns}, "
            f"session {time.time() - stats.start:.0f}s" + extra)


def handle_command(s, history, stats, sink=None, args=None):
    """Slash commands. Returns False to exit."""
    cmd = s.split()[0].lower()
    if cmd in ("/exit", "/quit"):
        return False
    if cmd == "/compact" and args is not None:
        try:
            _recorder(args).observe(history)
            did = _deterministic_compact(history, args, stats, sink,
                                         reason="manual")
            if not did and sink is not None:
                sink.info("nothing to compact ("
                          + str(getattr(args, "_last_compact_error", ""))
                          + ")")
        except Exception as e:  # noqa: BLE001
            if sink is not None:
                sink.info(f"compaction failed: {e}")
        return True
    if cmd == "/pin" and args is not None:
        parts = s.split(maxsplit=1)
        text = parts[1].strip() if len(parts) > 1 else ""
        rec = _recorder(args)
        if not text:
            if rec.pins:
                print("pinned lines (kept verbatim across compactions):")
                for p in rec.pins:
                    print(f"  - {p}")
            else:
                print("no pins yet — usage: /pin <constraint to keep "
                      "verbatim across compactions>")
        else:
            rec.add_pin(text)
            print(f"pinned ({len(rec.pins)} total); pins survive compaction "
                  "verbatim and are never elided")
        return True
    if cmd == "/transcript" and args is not None:
        rec = _recorder(args)
        if rec.enabled and rec.txt_path:
            print(f"record: {rec.txt_path}")
            print("        (every message is kept verbatim; anything elided "
                  "or compacted away can be grepped back from there)")
        else:
            print("recording disabled (--no-record) or broken"
                  + (f": {rec.record_error}" if rec.record_error else ""))
        return True
    if cmd == "/show" and args is not None:
        rec = _recorder(args)
        parts = s.split()
        if len(parts) < 2 or not parts[1].isdigit():
            print("usage: /show <record line>  — print the full block at that"
                  " line (the number inside any 'record line N' pointer)")
            return True
        block, err = rec.read_block(int(parts[1]))
        print(err if err else block)
        return True
    if cmd == "/reset":
        history[:] = [history[0]]
        if args is not None:
            args._history_epoch = getattr(args, "_history_epoch", 0) + 1
            _recorder(args).reset_lineage()
            _reset_pressure(args)
        if sink is not None:
            sink.info("history cleared; the system prompt stays")
        else:
            print("[history cleared; the system prompt stays]")
        return True
    if cmd == "/stats":
        print(format_stats(history, stats, args))
        return True
    if cmd == "/help":
        print(HELP_TEXT)
        return True
    if cmd == "/s":
        parts = s.split(maxsplit=1)
        query = parts[1].strip() if len(parts) > 1 else ""
        if not query:
            print("usage: /s <query>  — searches your SearXNG instance")
            return True
        result = tool_search(query)
        print(f"\n  [search result ({len(result)} chars)]")
        print(f"  -> {result.splitlines()[0] if result.splitlines() else '...'}")
        print("\n" + result[:2000])
        return True
    print(f"unknown command {cmd} — /help /reset /stats /compact /pin "
          "/transcript /show /exit")
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="simple_harness.py",
        description="Minimal single-model agent harness for a llama.cpp "
                    "server, using native (Qwen3) tool calling.")
    ap.add_argument("--url", default=DEFAULT_URL,
                    help=f"server URL (default {DEFAULT_URL}); accepts bare "
                         f"host:port, .../v1, or the full chat-completions path")
    ap.add_argument("--model", default=None,
                    help="model name to send (llama.cpp ignores it; "
                         "some proxies require it)")
    ap.add_argument("--api-key", default=DEFAULT_API_KEY,
                    help="Bearer token for OpenAI-compatible APIs (defaults "
                         "to GEMINI_API_KEY or OPENAI_API_KEY)")
    ap.add_argument("--workdir", default=".",
                    help="directory the agent works in (default: current)")
    ap.add_argument("--max-steps", type=int, default=12,
                    help="tool calls allowed per user task (default 12)")
    ap.add_argument("--temp", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=600.0,
                    help="seconds per request (default 600)")
    ap.add_argument("--ask-bash", action="store_true",
                    help="confirm each bash command before running it")
    ap.add_argument("--no-think", action="store_true",
                    help="disable Qwen3 thinking via chat_template_kwargs")
    ap.add_argument("--hide-think", action="store_true",
                    help="hide thinking tokens in the terminal (they are still received)")
    ap.add_argument("--show-think", action="store_true",
                    help="(compatibility: thinking is shown by default)")
    ap.add_argument("--ctx-size", "--ctx", "-c", type=int, dest="ctx_size", default=None,
                    help="context window size (n_ctx) if the server doesn't report it")
    ap.add_argument("--summary-url", default=None,
                    help="OPTIONAL Tier-3 handoff enrichment server URL")
    ap.add_argument("--summary-model", default=None,
                    help="model name for the optional compaction-summary request")
    ap.add_argument("--summary-ctx-tokens", type=int, default=None,
                    help="context window (n_ctx) of the SUMMARY server")
    ap.add_argument("--summary-no-think", action="store_true",
                    help="disable thinking on the summary model via chat_template_kwargs")
    ap.add_argument("--summary-think-budget", type=int, default=3072,
                    help="extra max_tokens headroom per summary request (default 3072)")
    ap.add_argument("--compact-tokens", type=int, default=1500,
                    help="max tokens for the OPTIONAL model-written handoff (default 1500)")
    ap.add_argument("--keep-tool-results", type=int, default=None,
                    help="tool results kept verbatim by the pressure ladder (default 3)")
    ap.add_argument("--transcript-dir", default=None,
                    help="directory for session records (default ~/.simple_harness/sessions/)")
    ap.add_argument("--no-record", action="store_true",
                    help="disable the on-disk session record")
    # --- v3.0 deprecations: accepted so old launch scripts keep working ----
    ap.add_argument("--rolling-compact", action="store_true", help="(deprecated no-op)")
    ap.add_argument("--rolling-cap", type=int, default=None, help="(deprecated no-op)")
    ap.add_argument("--rolling-tail-msgs", type=int, default=None, help="(deprecated no-op)")
    ap.add_argument("--rolling-wait", type=int, default=None, help="(deprecated no-op)")
    ap.add_argument("--no-digest-chain", action="store_true", help="(deprecated no-op)")
    ap.add_argument("--async-compact", action="store_true", help="(deprecated no-op)")
    ap.add_argument("--async-compact-at", type=int, default=None, help="(deprecated no-op)")
    ap.add_argument("--system-file", default=None,
                    help="replace the built-in system prompt with a file")
    ap.add_argument("--web", action="store_true",
                    help="serve a browser UI instead of the terminal REPL")
    ap.add_argument("--host", default="127.0.0.1",
                    help="address for --web (default 127.0.0.1; do not expose)")
    ap.add_argument("--port", type=int, default=8765,
                    help="port for --web (default 8765)")
    args = ap.parse_args(argv)
    args.show_think = not args.hide_think

    args._recorder = Recorder(session_dir=args.transcript_dir,
                              enabled=not args.no_record)
    _dep = [f for f in ("rolling_compact", "async_compact")
            if getattr(args, f, False)]
    if _dep:
        print("  note: "
              + ", ".join("--" + f.replace("_", "-") for f in _dep)
              + " is a no-op in v3.0 — compaction is deterministic and needs"
                " no summary digester; --summary-url alone adds the optional"
                " model-written handoff")

    args.url = normalize_url(args.url)
    if args.summary_url:
        args.summary_url = normalize_url(args.summary_url)
    if args.system_file:
        with open(args.system_file, encoding="utf-8") as f:
            system = f.read()
    else:
        system = SYSTEM_PROMPT

    workdir = os.path.abspath(args.workdir)
    if not os.path.isdir(workdir):
        sys.exit(f"[error] workdir does not exist: {workdir}")
    os.chdir(workdir)

    if args.summary_url:
        if args.web:
            threading.Thread(target=probe_summary_server, args=(args,),
                             daemon=True, name="summary-probe").start()
        else:
            probe_summary_server(args)
    if args.web:
        import web_harness
        return web_harness.serve(args, system)

    print(c(f"simple_harness v{VERSION} — one model, native tool calling", C_BOLD))
    print(f"  {c('server', C_BOLD)} : {args.url}"
          + (f"  {c('(model', C_BOLD)} '{args.model}'{c(')', C_BOLD)}" if args.model else ""))
    probe_server(args.url)
    print(f"  workdir: {os.getcwd()}")
    print(f"  tools  : read, ls, write, replace_lines, edit, bash, search "
          f"(native function calls, max {args.max_steps} steps per task)")
    print("  commands: /help /reset /stats /exit /s <query> /compact /pin"
          " /transcript /show <line>")
    _n_ctx = server_ctx_tokens(args)
    _reserve = _scaled_reserve(_n_ctx, args)
    _trigger = max(0, _n_ctx - _reserve)
    _measured = getattr(args, "_ctx_source", "") == "measured"
    print(f"  compaction : truncation-first, model-free — pressure ladder from "
          f"{int(_PRESSURE_IDLE * 100)}% of the usable window, hard compact at "
          f"~{_trigger} tokens (n_ctx={_n_ctx} "
          f"{'measured via /props' if _measured else 'DEFAULT — server did not report it; pass --ctx-size'}; "
          f"reserve {_reserve})"
          + (f"; optional handoff via {args.summary_url}"
             if args.summary_url else ""))
    print("  bash runs commands as your user; --ask-bash confirms each one. "
          "History lives in this client only; /reset clears it.")
    if args._recorder.enabled and args._recorder.txt_path:
        print(f"  record    : {args._recorder.txt_path}")
        print("               (every message kept verbatim; anything elided or"
              " compacted away can be grepped back — /transcript)")

    history = [{"role": "system", "content": system}]
    stats = Stats()
    sink = StdoutSink(show_think=args.show_think, ask_bash=args.ask_bash)
    while True:
        try:
            line = input("\nuser> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        s = line.strip()
        if not s:
            continue
        if s.startswith("/"):
            args._overflow_recovered = False
            if not handle_command(s, history, stats, sink, args):
                break
            continue
        history.append({"role": "user", "content": s})
        stats.turns += 1
        args._overflow_recovered = False
        try:
            run_turn(history, args, stats, sink)
        except StopRequest:
            print("  [stopped]")
        except Exception as e:  # noqa: BLE001 - keep the REPL alive
            cur, depth = e, 0
            while cur is not None and depth < 5:
                print(f"  [error] {cur}")
                cur, depth = cur.__cause__ or cur.__context__, depth + 1
    print("bye")
    return 0


if __name__ == "__main__":
    sys.exit(main())