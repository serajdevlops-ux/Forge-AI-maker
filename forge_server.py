"""
forge_server.py — FORGE GUI server
Run:  python forge_server.py
Open: http://localhost:8000
"""
import os, sys, json, threading, time, glob, re

import forge as F

os.makedirs("agent_workspace", exist_ok=True)

BACKEND = F.get_text_backend()
if BACKEND is None:
    print("[!] no text backend loaded — chat will error until you train one")

AGENT_STATE = {
    "running": False,
    "goal": "",
    "steps": [],
    "done": False,
    "answer": "",
    "cancel": False,
}
AGENT_LOCK = threading.Lock()


def _run_agent_task(goal, max_steps=20):
    """Run an agent goal, streaming progress into AGENT_STATE."""
    global BACKEND
    with AGENT_LOCK:
        AGENT_STATE.update({
            "running": True, "goal": goal, "steps": [],
            "done": False, "answer": "", "cancel": False,
        })
    ws = F.CFG.get("agent_workspace", "agent_workspace")
    os.makedirs(ws, exist_ok=True)
    backend = BACKEND or F.get_text_backend()
    if backend is None:
        with AGENT_LOCK:
            AGENT_STATE.update({"running": False, "done": True,
                                "answer": "no backend loaded"})
        return
    runner = F.AgentRunner(backend, ws, max_steps=max_steps,
                           temperature=F.CFG.get("agent_temperature", 0.7))
    try:
        # run step by step so we can stream
        runner.history = []
        for step in range(1, max_steps + 1):
            with AGENT_LOCK:
                if AGENT_STATE["cancel"]:
                    AGENT_STATE.update({"running": False, "done": True,
                                        "answer": "cancelled"})
                    return
            prompt = runner._build_prompt(goal)
            try:
                raw = backend.generate(prompt, max_tokens=200,
                                       temperature=F.CFG.get("agent_temperature", 0.7))
            except Exception as e:
                raw = f"ERROR: {e}"
            tool, args = runner._parse(raw)
            if tool is None:
                step_info = {"step": step, "tool": "?", "args": {},
                             "result": f"unparseable: {raw[:200]}", "raw": raw[:400]}
                with AGENT_LOCK:
                    AGENT_STATE["steps"].append(step_info)
                runner.history.append(f"Step {step}: [unparseable]")
                continue
            result = F._exec_tool(runner.tools, tool, args)
            step_info = {"step": step, "tool": tool, "args": args,
                         "result": result[:1000], "raw": raw[:400]}
            with AGENT_LOCK:
                AGENT_STATE["steps"].append(step_info)
            runner.history.append(f"Step {step}: {tool}({json.dumps(args)}) -> {result}")
            if tool == "done":
                with AGENT_LOCK:
                    AGENT_STATE.update({"running": False, "done": True,
                                        "answer": args.get("answer", result)})
                return
        with AGENT_LOCK:
            AGENT_STATE.update({"running": False, "done": True,
                                "answer": "max steps reached"})
    except Exception as e:
        with AGENT_LOCK:
            AGENT_STATE.update({"running": False, "done": True,
                                "answer": f"error: {e}"})


def start():
    from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, data, code=200):
            body = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _html(self, text):
            body = text.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            n = int(self.headers.get("Content-Length", 0))
            if not n:
                return {}
            try:
                return json.loads(self.rfile.read(n))
            except Exception:
                return {}

        def do_OPTIONS(self):
            self.send_response(200)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._html(HTML)
                return
            if path == "/api/status":
                info = BACKEND.info() if BACKEND else {"backend": "none"}
                self._json({"backend": info, "settings": F.CFG,
                            "engine": F.ENGINE,
                            "has_chess": F.CHESS_LIB is not None})
                return
            if path == "/api/models":
                self._json({"models": [{"mode": m, "file": f, "path": p,
                                        "size": os.path.getsize(p)}
                                       for m, f, p in F.all_models()]})
                return
            if path == "/api/agent/state":
                with AGENT_LOCK:
                    self._json(dict(AGENT_STATE))
                return
            if path == "/api/trajectories":
                trajs = F.load_trajectories()
                self._json({"count": len(trajs),
                            "items": [{"task": t.get("task", ""),
                                       "done": t.get("result", {}).get("done", False)}
                                      for t in trajs[-20:]]})
                return
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            path = self.path.split("?")[0]
            body = self._read_json()
            if path == "/api/chat":
                msg = (body.get("message") or "").strip()
                if not msg:
                    return self._json({"error": "empty"}, 400)
                if BACKEND is None:
                    return self._json({"error": "no backend"}, 503)
                thought = None
                info = BACKEND.info()
                if info.get("has_think") and F.CFG.get("learning_think"):
                    thought = BACKEND.think(msg)
                prompt = f"User: {msg}\nBot:" if BACKEND.dialogue_mode else msg
                try:
                    reply = BACKEND.generate(prompt)
                except Exception as e:
                    return self._json({"error": str(e)}, 500)
                reply = F.filter_output(reply)
                self._json({"reply": reply, "thought": thought})
                return
            if path == "/api/settings":
                for k, v in body.items():
                    if k in F.CFG:
                        F.CFG[k] = v
                F.save_cfg()
                self._json({"ok": True})
                return
            if path == "/api/agent/goal":
                goal = (body.get("goal") or "").strip()
                if not goal:
                    return self._json({"error": "empty goal"}, 400)
                max_steps = int(body.get("max_steps", F.CFG.get("agent_max_steps", 20)))
                if AGENT_STATE.get("running"):
                    return self._json({"error": "already running"}, 409)
                t = threading.Thread(target=_run_agent_task,
                                     args=(goal, max_steps), daemon=True)
                t.start()
                self._json({"started": True})
                return
            if path == "/api/agent/cancel":
                with AGENT_LOCK:
                    AGENT_STATE["cancel"] = True
                self._json({"ok": True})
                return
            if path == "/api/agent/save":
                with AGENT_LOCK:
                    traj = {"task": AGENT_STATE["goal"],
                            "result": {"done": AGENT_STATE["done"],
                                       "answer": AGENT_STATE["answer"],
                                       "steps": len(AGENT_STATE["steps"]),
                                       "history": [f"Step {s['step']}: {s['tool']}({json.dumps(s['args'])}) -> {s['result']}"
                                                   for s in AGENT_STATE["steps"]]}}
                fn = F.save_trajectory(traj)
                self._json({"ok": True, "path": fn})
                return
            if path == "/api/train_agent":
                trajs = F.load_trajectories()
                if len(trajs) < 3:
                    return self._json({"error": f"only {len(trajs)} trajectories — need 3+"}, 400)
                steps = int(body.get("steps", 3000))
                def _job():
                    F.train_agent_trajectories(trajs, steps, "checkpoints/agent")
                threading.Thread(target=_job, daemon=True).start()
                self._json({"started": True, "trajectories": len(trajs)})
                return
            if path == "/api/save_goal":
                goal = (body.get("goal") or "").strip()
                if not goal:
                    return self._json({"error": "empty"}, 400)
                os.makedirs("goals", exist_ok=True)
                fn = os.path.join("goals", f"goal_{int(time.time()*1000)}.json")
                F.save_json(fn, {"goal": goal,
                                 "created": time.strftime("%Y-%m-%d %H:%M:%S")})
                self._json({"ok": True, "path": fn})
                return
            if path == "/api/tools":
                ws = F.CFG.get("agent_workspace", "agent_workspace")
                tools = F._make_tools(ws)
                self._json({"tools": {k: {"desc": v["desc"], "params": v["params"]}
                                      for k, v in tools.items()}})
                return
            self._json({"error": "not found"}, 404)

    port = int(os.environ.get("FORGE_PORT", "8000"))
    print(f"\n  🌐 FORGE GUI: http://localhost:{port}")
    print(f"  agent workspace: {F.CFG.get('agent_workspace')}")
    print(f"  Ctrl+C to stop\n")
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopping...")
        server.shutdown()


# ═══════════════════════════════════════════════════════════════════════════
# HTML (embedded)
# ═══════════════════════════════════════════════════════════════════════════
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>FORGE</title>
<style>
*{box-sizing:border-box;margin:0;padding:0;-webkit-tap-highlight-color:transparent}
:root{
  --bg:#0e0e11; --panel:#17171c; --panel-2:#1f1f26; --line:#2a2a33;
  --text:#e8e8ec; --muted:#8888a0; --accent:#e8a33d; --accent-2:#f0b855;
  --user:#2b4a7d; --bot:#22222b; --think:#1a2a1a; --think-line:#4a7a4a;
  --error:#c25a5a; --ok:#5ac28a;
}
html,body{height:100%;background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;overflow:hidden}
body{display:flex;flex-direction:column;font-size:15px;line-height:1.5}

/* ── header ─────────────────────────────────────────────── */
header{
  display:flex;align-items:center;gap:12px;padding:12px 18px;
  background:rgba(23,23,28,.92);backdrop-filter:blur(10px);
  border-bottom:1px solid var(--line);
  position:sticky;top:0;z-index:50;
  padding-top:max(12px,env(safe-area-inset-top));
}
.logo{font-size:20px;font-weight:700;letter-spacing:2px;color:var(--accent);user-select:none}
.logo span{color:var(--muted);font-weight:400;font-size:12px;letter-spacing:1px;margin-left:6px}
.pill{
  font-size:11px;padding:4px 10px;border-radius:99px;
  background:var(--panel-2);color:var(--muted);border:1px solid var(--line);
  font-family:ui-monospace,monospace;white-space:nowrap;
}
.pill.ok{border-color:#2d4a3a;color:var(--ok)}
.pill.err{border-color:#4a2d2d;color:var(--error)}
.spacer{flex:1}

nav{display:flex;gap:2px;background:var(--panel-2);padding:4px;border-radius:10px;border:1px solid var(--line)}
nav button{
  background:transparent;border:none;color:var(--muted);font-family:inherit;font-size:13px;
  padding:7px 14px;border-radius:7px;cursor:pointer;transition:all .15s;white-space:nowrap;
}
nav button:hover{color:var(--text)}
nav button.active{background:var(--accent);color:#111;font-weight:600}
@media (max-width:700px){
  nav{position:fixed;bottom:0;left:0;right:0;border-radius:0;border-left:none;border-right:none;border-bottom:none;padding:8px;padding-bottom:max(8px,env(safe-area-inset-bottom));justify-content:space-around;z-index:100}
  nav button{flex:1;font-size:12px;padding:8px 4px}
  main{padding-bottom:70px}
}

/* ── main ───────────────────────────────────────────────── */
main{flex:1;overflow:hidden;display:flex}
.panel{flex:1;display:none;flex-direction:column;overflow:hidden}
.panel.active{display:flex}

/* ── chat ───────────────────────────────────────────────── */
#chat-messages{flex:1;overflow-y:auto;padding:24px;display:flex;flex-direction:column;gap:14px;scroll-behavior:smooth}
.msg{max-width:min(700px,85%);padding:12px 16px;border-radius:14px;line-height:1.55;word-wrap:break-word;white-space:pre-wrap;animation:fadeIn .2s ease}
@keyframes fadeIn{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:translateY(0)}}
.msg.user{background:var(--user);align-self:flex-end;border-bottom-right-radius:4px}
.msg.bot{background:var(--bot);align-self:flex-start;border-bottom-left-radius:4px}
.msg.think{background:var(--think);border-left:3px solid var(--think-line);font-size:13px;color:#b0b8b0;align-self:flex-start;max-width:min(700px,85%)}
.msg.think::before{content:"💭 ";opacity:.6}
.msg .meta{font-size:11px;color:var(--muted);margin-top:6px}
.msg.typing::after{content:"▋";animation:blink 1s infinite;color:var(--accent);margin-left:2px}
@keyframes blink{50%{opacity:0}}

#chat-input-row{padding:14px 20px;padding-bottom:max(14px,env(safe-area-inset-bottom));background:var(--panel);border-top:1px solid var(--line);display:flex;gap:10px;align-items:flex-end}
#chat-input{flex:1;padding:12px 16px;background:var(--bg);border:1px solid var(--line);border-radius:12px;color:var(--text);font-family:inherit;font-size:15px;resize:none;max-height:160px;min-height:46px;transition:border-color .15s}
#chat-input:focus{outline:none;border-color:var(--accent)}
.btn{
  padding:12px 20px;background:var(--accent);color:#111;border:none;border-radius:12px;
  cursor:pointer;font-family:inherit;font-weight:600;font-size:14px;transition:all .15s;
  display:inline-flex;align-items:center;gap:6px;white-space:nowrap;
}
.btn:hover:not(:disabled){background:var(--accent-2);transform:translateY(-1px)}
.btn:disabled{opacity:.4;cursor:not-allowed;transform:none}
.btn.ghost{background:transparent;color:var(--muted);border:1px solid var(--line)}
.btn.ghost:hover:not(:disabled){color:var(--text);border-color:var(--muted)}
.btn.small{padding:8px 14px;font-size:13px;border-radius:9px}
.btn.danger{background:var(--error);color:#fff}

/* ── agent ──────────────────────────────────────────────── */
#agent-wrap{padding:24px;overflow-y:auto;flex:1;display:flex;flex-direction:column;gap:18px;max-width:900px;margin:0 auto;width:100%}
.goal-bar{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px}
.goal-bar h2{font-size:15px;color:var(--muted);margin-bottom:12px;font-weight:500;letter-spacing:.5px;text-transform:uppercase;font-size:11px}
.goal-input-row{display:flex;gap:10px}
#goal-input{flex:1;padding:12px 16px;background:var(--bg);border:1px solid var(--line);border-radius:10px;color:var(--text);font-family:inherit;font-size:15px}
#goal-input:focus{outline:none;border-color:var(--accent)}
.examples{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
.examples button{font-size:12px;padding:6px 12px;background:var(--panel-2);border:1px solid var(--line);color:var(--muted);border-radius:99px;cursor:pointer;font-family:inherit;transition:all .15s}
.examples button:hover{color:var(--accent);border-color:var(--accent)}
#agent-steps{display:flex;flex-direction:column;gap:10px}
.step{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px;animation:fadeIn .3s ease}
.step-header{display:flex;align-items:center;gap:10px;margin-bottom:10px}
.step-num{font-size:11px;font-weight:700;color:var(--accent);font-family:ui-monospace,monospace;background:var(--panel-2);padding:3px 8px;border-radius:6px;letter-spacing:1px}
.step-tool{font-family:ui-monospace,monospace;font-weight:600;font-size:13px}
.step-result{background:var(--bg);padding:10px 12px;border-radius:8px;font-family:ui-monospace,monospace;font-size:12px;color:#b0b8b0;white-space:pre-wrap;max-height:200px;overflow-y:auto;border:1px solid var(--line);word-break:break-word}
.step-args{font-size:12px;color:var(--muted);font-family:ui-monospace,monospace;margin-bottom:8px;word-break:break-word}
.agent-status{padding:14px 18px;border-radius:12px;background:var(--panel);border:1px solid var(--line);display:flex;align-items:center;gap:10px;font-size:14px}
.agent-status.running{border-color:var(--accent);background:rgba(232,163,61,.08)}
.agent-status.done{border-color:#2d4a3a;background:rgba(90,194,138,.08)}
.dot{width:8px;height:8px;border-radius:50%;background:var(--muted);flex-shrink:0}
.dot.pulse{background:var(--accent);animation:pulse 1.2s infinite}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.5;transform:scale(1.3)}}
.dot.ok{background:var(--ok)}
.final-answer{background:rgba(90,194,138,.08);border:1px solid #2d4a3a;border-radius:12px;padding:16px;margin-top:12px}
.final-answer h3{font-size:11px;color:var(--ok);text-transform:uppercase;letter-spacing:1px;margin-bottom:8px}
.final-answer p{font-size:15px;line-height:1.6;color:var(--text);white-space:pre-wrap}

/* ── generic lists / cards ──────────────────────────────── */
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px;transition:border-color .15s}
.card:hover{border-color:var(--muted)}
.card h4{font-size:14px;font-weight:600;margin-bottom:4px}
.card p{font-size:12px;color:var(--muted)}
.list{display:flex;flex-direction:column;gap:8px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}

/* ── scrollbar ──────────────────────────────────────────── */
::-webkit-scrollbar{width:8px;height:8px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--line);border-radius:4px}
::-webkit-scrollbar-thumb:hover{background:var(--muted)}

/* ── loading ────────────────────────────────────────────── */
.loading{display:flex;align-items:center;gap:8px;color:var(--muted);font-size:13px;padding:12px}
.spinner{width:14px;height:14px;border:2px solid var(--line);border-top-color:var(--accent);border-radius:50%;animation:spin .7s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}

@media (max-width:600px){
  #chat-messages{padding:16px}
  .msg{max-width:90%}
  #agent-wrap{padding:16px}
  .goal-input-row{flex-direction:column}
  .goal-input-row .btn{width:100%;justify-content:center}
  header{padding:10px 14px}
  .logo span{display:none}
  .pill.hide-mobile{display:none}
}
</style>
</head>
<body>

<header>
  <div class="logo">🔨 FORGE<span id="engine-label">pytorch</span></div>
  <span class="pill hide-mobile" id="model-pill">no model</span>
  <div class="spacer"></div>
  <nav>
    <button data-tab="chat" class="active">💬 Chat</button>
    <button data-tab="agent">🤖 Agent</button>
    <button data-tab="models">📁 Models</button>
    <button data-tab="settings">⚙️ Settings</button>
  </nav>
</header>

<main>

<!-- ══════════════ CHAT ══════════════ -->
<section class="panel active" id="panel-chat">
  <div id="chat-messages"></div>
  <div id="chat-input-row">
    <textarea id="chat-input" rows="1" placeholder="Type a message…"></textarea>
    <button class="btn" id="chat-send">Send</button>
  </div>
</section>

<!-- ══════════════ AGENT ══════════════ -->
<section class="panel" id="panel-agent">
  <div id="agent-wrap">
    <div class="goal-bar">
      <h2>Give the agent a goal</h2>
      <div class="goal-input-row">
        <input id="goal-input" placeholder="e.g. sort my emails into folders">
        <button class="btn" id="goal-start">Run →</button>
      </div>
      <div class="examples">
        <button data-goal="sort my emails into folders">sort my emails</button>
        <button data-goal="organize my downloads folder by file type">organize downloads</button>
        <button data-goal="find the largest files in the workspace">find largest files</button>
        <button data-goal="create a hello.txt with today's date">create hello.txt</button>
        <button data-goal="search the workspace for any TODO comments">search TODOs</button>
        <button data-goal="write a report.md summarizing the workspace">write report</button>
      </div>
    </div>

    <div class="agent-status" id="agent-status">
      <div class="dot"></div>
      <span>Idle — give it a goal above.</span>
      <div class="spacer"></div>
      <button class="btn ghost small" id="agent-cancel" style="display:none">Cancel</button>
      <button class="btn ghost small" id="agent-save" style="display:none">Save trajectory</button>
    </div>

    <div id="agent-steps"></div>
    <div id="agent-final"></div>
  </div>
</section>

<!-- ══════════════ MODELS ══════════════ -->
<section class="panel" id="panel-models">
  <div id="agent-wrap">
    <h2 style="font-size:13px;color:var(--muted);text-transform:uppercase;letter-spacing:1px;margin-bottom:8px">Trained models</h2>
    <div class="grid" id="models-grid"><div class="loading"><div class="spinner"></div>loading…</div></div>
  </div>
</section>

<!-- ══════════════ SETTINGS ══════════════ -->
<section class="panel" id="panel-settings">
  <div id="agent-wrap">
    <h2 style="font-size:13px;color:var(--muted);text-transform:uppercase;letter-spacing:1px;margin-bottom:8px">Settings</h2>
    <div class="list" id="settings-list"></div>
  </div>
</section>

</main>

<script>
// ── tab switching ─────────────────────────────────────────
document.querySelectorAll('nav button').forEach(b => {
  b.addEventListener('click', () => {
    document.querySelectorAll('nav button').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
    document.getElementById('panel-' + b.dataset.tab).classList.add('active');
    if (b.dataset.tab === 'models') loadModels();
    if (b.dataset.tab === 'settings') loadSettings();
    if (b.dataset.tab === 'agent') loadAgentState();
  });
});

// ── helpers ───────────────────────────────────────────────
async function api(path, opts = {}) {
  const r = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...opts,
  });
  if (!r.ok) throw new Error('HTTP ' + r.status + ' ' + r.statusText);
  return r.json();
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

// ── status pill ───────────────────────────────────────────
async function refreshStatus() {
  try {
    const d = await api('/api/status');
    const info = d.backend || {};
    const label = d.engine || '?';
    document.getElementById('engine-label').textContent = label;
    const pill = document.getElementById('model-pill');
    if (info.params && info.params > 0) {
      pill.textContent = info.params.toLocaleString() + ' params';
      pill.className = 'pill ok';
    } else if (info.backend && info.backend !== 'none') {
      pill.textContent = info.backend;
      pill.className = 'pill ok';
    } else {
      pill.textContent = 'no model';
      pill.className = 'pill err';
    }
  } catch (e) {
    document.getElementById('model-pill').textContent = 'offline';
    document.getElementById('model-pill').className = 'pill err';
  }
}

// ── chat ──────────────────────────────────────────────────
const chatMessages = document.getElementById('chat-messages');
const chatInput = document.getElementById('chat-input');
const chatSend = document.getElementById('chat-send');

function addMsg(role, text, extra = '') {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.innerHTML = esc(text) + (extra ? '<div class="meta">' + esc(extra) + '</div>' : '');
  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return div;
}

async function sendChat() {
  const msg = chatInput.value.trim();
  if (!msg) return;
  chatInput.value = '';
  chatInput.style.height = 'auto';
  addMsg('user', msg);
  chatSend.disabled = true;
  const typing = addMsg('bot', '', '');
  typing.classList.add('typing');
  typing.textContent = '';
  const t0 = performance.now();
  try {
    const d = await api('/api/chat', { method: 'POST', body: JSON.stringify({ message: msg }) });
    typing.remove();
    if (d.thought) addMsg('think', d.thought);
    const dt = ((performance.now() - t0) / 1000).toFixed(1) + 's';
    addMsg('bot', d.reply || '…', dt);
  } catch (e) {
    typing.remove();
    addMsg('bot', '⚠ ' + e.message);
  } finally {
    chatSend.disabled = false;
    chatInput.focus();
  }
}

chatSend.addEventListener('click', sendChat);
chatInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChat(); }
});
chatInput.addEventListener('input', () => {
  chatInput.style.height = 'auto';
  chatInput.style.height = Math.min(chatInput.scrollHeight, 160) + 'px';
});

// ── agent ─────────────────────────────────────────────────
const goalInput = document.getElementById('goal-input');
const goalStart = document.getElementById('goal-start');
const agentStatus = document.getElementById('agent-status');
const agentSteps = document.getElementById('agent-steps');
const agentFinal = document.getElementById('agent-final');
const agentCancel = document.getElementById('agent-cancel');
const agentSave = document.getElementById('agent-save');

document.querySelectorAll('.examples button').forEach(b => {
  b.addEventListener('click', () => { goalInput.value = b.dataset.goal; goalInput.focus(); });
});

function setStatus(kind, text) {
  const dot = agentStatus.querySelector('.dot');
  const span = agentStatus.querySelector('span');
  agentStatus.className = 'agent-status ' + kind;
  dot.className = 'dot ' + (kind === 'running' ? 'pulse' : kind === 'done' ? 'ok' : '');
  span.textContent = text;
}

function renderStep(s) {
  const div = document.createElement('div');
  div.className = 'step';
  const args = JSON.stringify(s.args || {});
  div.innerHTML =
    '<div class="step-header">' +
      '<span class="step-num">STEP ' + s.step + '</span>' +
      '<span class="step-tool">' + esc(s.tool) + '</span>' +
    '</div>' +
    (args && args !== '{}' ? '<div class="step-args">' + esc(args) + '</div>' : '') +
    '<div class="step-result">' + esc(s.result) + '</div>';
  agentSteps.appendChild(div);
  agentSteps.lastElementChild.scrollIntoView({ behavior: 'smooth', block: 'end' });
}

async function startGoal() {
  const goal = goalInput.value.trim();
  if (!goal) return;
  goalStart.disabled = true;
  agentSteps.innerHTML = '';
  agentFinal.innerHTML = '';
  agentSave.style.display = 'none';
  agentCancel.style.display = '';
  setStatus('running', 'Planning…');
  try {
    await api('/api/agent/goal', { method: 'POST', body: JSON.stringify({ goal }) });
    pollAgent();
  } catch (e) {
    setStatus('', '⚠ ' + e.message);
    goalStart.disabled = false;
    agentCancel.style.display = 'none';
  }
}

let agentPollTimer = null;
async function pollAgent() {
  try {
    const s = await api('/api/agent/state');
    const steps = s.steps || [];
    if (steps.length > agentSteps.children.length) {
      for (let i = agentSteps.children.length; i < steps.length; i++) renderStep(steps[i]);
    }
    if (s.running) {
      setStatus('running', 'Working… step ' + steps.length);
      agentPollTimer = setTimeout(pollAgent, 400);
    } else if (s.done) {
      setStatus('done', 'Done — ' + steps.length + ' steps');
      goalStart.disabled = false;
      agentCancel.style.display = 'none';
      agentSave.style.display = '';
      if (s.answer) {
        agentFinal.innerHTML =
          '<div class="final-answer">' +
            '<h3>Final answer</h3>' +
            '<p>' + esc(s.answer) + '</p>' +
          '</div>';
      }
    } else {
      goalStart.disabled = false;
      agentCancel.style.display = 'none';
    }
  } catch (e) {
    setStatus('', '⚠ ' + e.message);
    goalStart.disabled = false;
    agentCancel.style.display = 'none';
  }
}

async function loadAgentState() {
  try {
    const s = await api('/api/agent/state');
    if (s.running) {
      setStatus('running', 'Working… step ' + (s.steps?.length || 0));
      goalStart.disabled = true;
      agentCancel.style.display = '';
      agentSteps.innerHTML = '';
      (s.steps || []).forEach(renderStep);
      pollAgent();
    } else if (s.done && s.goal) {
      setStatus('done', 'Done');
      agentSteps.innerHTML = '';
      (s.steps || []).forEach(renderStep);
      if (s.answer) {
        agentFinal.innerHTML =
          '<div class="final-answer"><h3>Final answer</h3><p>' + esc(s.answer) + '</p></div>';
      }
      agentSave.style.display = '';
    }
  } catch (e) {}
}

goalStart.addEventListener('click', startGoal);
goalInput.addEventListener('keydown', e => { if (e.key === 'Enter') startGoal(); });

agentCancel.addEventListener('click', async () => {
  try { await api('/api/agent/cancel', { method: 'POST', body: '{}' }); } catch (e) {}
});
agentSave.addEventListener('click', async () => {
  try {
    const d = await api('/api/agent/save', { method: 'POST', body: '{}' });
    agentSave.textContent = 'Saved ✓';
    setTimeout(() => { agentSave.textContent = 'Save trajectory'; }, 2000);
  } catch (e) {
    agentSave.textContent = 'Error';
    setTimeout(() => { agentSave.textContent = 'Save trajectory'; }, 2000);
  }
});

// ── models ────────────────────────────────────────────────
async function loadModels() {
  const grid = document.getElementById('models-grid');
  grid.innerHTML = '<div class="loading"><div class="spinner"></div>loading…</div>';
  try {
    const d = await api('/api/models');
    if (!d.models || !d.models.length) {
      grid.innerHTML = '<p style="color:var(--muted);padding:20px">No trained models yet.</p>';
      return;
    }
    grid.innerHTML = '';
    d.models.forEach(m => {
      const card = document.createElement('div');
      card.className = 'card';
      card.innerHTML =
        '<h4>' + esc(m.mode) + ' / ' + esc(m.file) + '</h4>' +
        '<p>' + (m.size / 1024 / 1024).toFixed(2) + ' MB</p>' +
        '<p style="margin-top:6px;font-family:ui-monospace,monospace;font-size:11px;color:#666">' + esc(m.path) + '</p>';
      grid.appendChild(card);
    });
  } catch (e) {
    grid.innerHTML = '<p style="color:var(--error);padding:20px">⚠ ' + esc(e.message) + '</p>';
  }
}

// ── settings ──────────────────────────────────────────────
async function loadSettings() {
  const list = document.getElementById('settings-list');
  list.innerHTML = '<div class="loading"><div class="spinner"></div>loading…</div>';
  try {
    const d = await api('/api/status');
    const s = d.settings || {};
    const editable = ['temperature', 'top_k', 'max_new_tokens', 'memory_turns',
                      'agent_max_steps', 'agent_temperature', 'agent_workspace'];
    list.innerHTML = '';
    editable.forEach(k => {
      const row = document.createElement('div');
      row.className = 'card';
      const val = s[k];
      const isNum = typeof val === 'number';
      row.innerHTML =
        '<h4>' + esc(k) + '</h4>' +
        '<input data-key="' + k + '" type="' + (isNum ? 'number' : 'text') + '"' +
          ' value="' + esc(val == null ? '' : val) + '"' +
          ' style="width:100%;margin-top:8px;padding:8px 10px;background:var(--bg);border:1px solid var(--line);border-radius:8px;color:var(--text);font-family:inherit;font-size:14px">';
      list.appendChild(row);
    });
    list.querySelectorAll('input').forEach(inp => {
      inp.addEventListener('change', async () => {
        const key = inp.dataset.key;
        let val = inp.value;
        if (!isNaN(parseFloat(val)) && /^-?\d+(\.\d+)?$/.test(val)) val = parseFloat(val);
        try {
          await api('/api/settings', { method: 'POST', body: JSON.stringify({ [key]: val }) });
          inp.style.borderColor = '#5ac28a';
          setTimeout(() => { inp.style.borderColor = 'var(--line)'; }, 800);
        } catch (e) {
          inp.style.borderColor = 'var(--error)';
        }
      });
    });
  } catch (e) {
    list.innerHTML = '<p style="color:var(--error);padding:20px">⚠ ' + esc(e.message) + '</p>';
  }
}

// ── init ──────────────────────────────────────────────────
refreshStatus();
setInterval(refreshStatus, 5000);
chatInput.focus();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    start()