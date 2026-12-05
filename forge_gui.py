"""
forge_gui.py — FORGE native GUI (Tkinter, no server, no dependencies)
Run:  python forge_gui.py
"""

import os, sys, json, threading, time, queue, glob, re, math, random

import tkinter as tk
from tkinter import ttk, messagebox, filedialog, scrolledtext

# ─── import everything from forge.py ────────────────────────────────────────
try:
    import forge as F
except Exception as e:
    print(f"[!] couldn't import forge.py: {e}")
    print("    put forge_gui.py in the same folder as forge.py")
    sys.exit(1)

os.makedirs("agent_workspace", exist_ok=True)

# ─── theme ──────────────────────────────────────────────────────────────────
BG       = "#0e0e11"
PANEL    = "#17171c"
PANEL2   = "#1f1f26"
LINE     = "#2a2a33"
TEXT     = "#e8e8ec"
MUTED    = "#8888a0"
ACCENT   = "#e8a33d"
ACCENT2  = "#f0b855"
USER_BG  = "#2b4a7d"
BOT_BG   = "#22222b"
THINK_BG = "#1a2a1a"
THINK_FG = "#b0b8b0"
OK       = "#5ac28a"
ERR      = "#c25a5a"


class ForgeApp:
    def __init__(self, root):
        self.root = root
        self.root.title("FORGE")
        self.root.geometry("1000x720")
        self.root.minsize(760, 560)
        self.root.configure(bg=BG)

        # state
        self.backend = F.get_text_backend()
        self.agent_thread = None
        self.agent_running = False
        self.agent_steps = []
        self.agent_goal = ""
        self.agent_done = False
        self.agent_answer = ""
        self.agent_cancel_flag = False
        self.ui_queue = queue.Queue()

        self._build_style()
        self._build_header()
        self._build_notebook()
        self._build_chat_tab()
        self._build_agent_tab()
        self._build_models_tab()
        self._build_settings_tab()

        self._update_status()
        self._pump_queue()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.chat_input.focus_set()

    # ── styling ────────────────────────────────────────────
    def _build_style(self):
        s = ttk.Style()
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass
        s.configure(".", background=BG, foreground=TEXT,
                    fieldbackground=PANEL2, bordercolor=LINE)
        s.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(8, 8, 8, 0))
        s.configure("TNotebook.Tab", background=PANEL2, foreground=MUTED,
                    padding=(20, 10), borderwidth=0, font=("Segoe UI", 10))
        s.map("TNotebook.Tab",
              background=[("selected", ACCENT)],
              foreground=[("selected", "#111")])
        s.configure("TFrame", background=BG)
        s.configure("Panel.TFrame", background=PANEL)
        s.configure("TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        s.configure("Muted.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 9))
        s.configure("Title.TLabel", background=BG, foreground=ACCENT,
                    font=("Segoe UI", 16, "bold"))
        s.configure("Status.TLabel", background=PANEL2, foreground=MUTED,
                    font=("Consolas", 9), padding=(10, 4))
        s.configure("TButton", background=PANEL2, foreground=TEXT,
                    borderwidth=0, padding=(14, 8), font=("Segoe UI", 10))
        s.map("TButton",
              background=[("active", LINE)],
              foreground=[("active", TEXT)])
        s.configure("Accent.TButton", background=ACCENT, foreground="#111",
                    borderwidth=0, padding=(16, 8), font=("Segoe UI", 10, "bold"))
        s.map("Accent.TButton",
              background=[("active", ACCENT2), ("disabled", LINE)],
              foreground=[("disabled", MUTED)])
        s.configure("Ghost.TButton", background=BG, foreground=MUTED,
                    borderwidth=1, padding=(12, 6), font=("Segoe UI", 9))
        s.map("Ghost.TButton", background=[("active", PANEL2)])
        s.configure("TEntry", fieldbackground=PANEL2, foreground=TEXT,
                    insertcolor=TEXT, borderwidth=0, padding=(10, 8))
        s.configure("Card.TFrame", background=PANEL, relief="flat", borderwidth=1,
                    bordercolor=LINE)
        s.configure("Step.TFrame", background=PANEL, relief="flat", borderwidth=1,
                    bordercolor=LINE)

    # ── header ─────────────────────────────────────────────
    def _build_header(self):
        bar = tk.Frame(self.root, bg=PANEL, height=56)
        bar.pack(fill="x", side="top")
        bar.pack_propagate(False)

        tk.Label(bar, text="🔨 FORGE", bg=PANEL, fg=ACCENT,
                 font=("Segoe UI", 15, "bold")).pack(side="left", padx=(18, 6), pady=12)

        self.engine_label = tk.Label(bar, text="", bg=PANEL, fg=MUTED,
                                      font=("Consolas", 9))
        self.engine_label.pack(side="left", padx=(0, 14))

        self.status_pill = tk.Label(bar, text="…", bg=PANEL2, fg=MUTED,
                                     font=("Consolas", 9), padx=10, pady=3)
        self.status_pill.pack(side="left")

        tk.Frame(bar, bg=PANEL, height=1).place(relx=0, rely=1, relwidth=1)

    # ── notebook ───────────────────────────────────────────
    def _build_notebook(self):
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill="both", expand=True)

        self.tab_chat = ttk.Frame(self.nb)
        self.tab_agent = ttk.Frame(self.nb)
        self.tab_models = ttk.Frame(self.nb)
        self.tab_settings = ttk.Frame(self.nb)

        self.nb.add(self.tab_chat, text="💬  Chat")
        self.nb.add(self.tab_agent, text="🤖  Agent")
        self.nb.add(self.tab_models, text="📁  Models")
        self.nb.add(self.tab_settings, text="⚙️  Settings")

    # ── chat tab ───────────────────────────────────────────
    def _build_chat_tab(self):
        self.chat_frame = tk.Frame(self.tab_chat, bg=BG)
        self.chat_frame.pack(fill="both", expand=True)

        self.chat_canvas = tk.Canvas(self.chat_frame, bg=BG, highlightthickness=0)
        self.chat_scroll = tk.Scrollbar(self.chat_frame, orient="vertical",
                                         command=self.chat_canvas.yview)
        self.chat_canvas.configure(yscrollcommand=self.chat_scroll.set)
        self.chat_scroll.pack(side="right", fill="y")
        self.chat_canvas.pack(side="left", fill="both", expand=True)

        self.chat_inner = tk.Frame(self.chat_canvas, bg=BG)
        self.chat_window = self.chat_canvas.create_window(
            (0, 0), window=self.chat_inner, anchor="nw")

        self.chat_inner.bind("<Configure>",
            lambda e: self.chat_canvas.configure(scrollregion=self.chat_canvas.bbox("all")))
        self.chat_canvas.bind("<Configure>",
            lambda e: self.chat_canvas.itemconfigure(self.chat_window, width=e.width))

        # mouse wheel
        def _wheel(e):
            self.chat_canvas.yview_scroll(int(-e.delta / 120), "units")
        self.chat_canvas.bind_all("<MouseWheel>", _wheel)

        # input row
        input_row = tk.Frame(self.tab_chat, bg=PANEL, height=70)
        input_row.pack(fill="x", side="bottom")
        input_row.pack_propagate(False)

        self.chat_input = tk.Text(input_row, height=1, bg=PANEL2, fg=TEXT,
                                    insertbackground=TEXT, font=("Segoe UI", 11),
                                    relief="flat", padx=12, pady=10, wrap="word",
                                    borderwidth=0, highlightthickness=0)
        self.chat_input.pack(side="left", fill="both", expand=True,
                              padx=(14, 8), pady=12)
        self.chat_input.bind("<Return>", self._on_chat_return)
        self.chat_input.bind("<Shift-Return>", lambda e: None)

        self.chat_send_btn = ttk.Button(input_row, text="Send",
                                        style="Accent.TButton",
                                        command=self._send_chat)
        self.chat_send_btn.pack(side="right", padx=(0, 14), pady=12)

        self._add_chat_msg("bot", "Hello — I'm Forge. Ask me anything.")

    def _on_chat_return(self, e):
        if not (e.state & 0x0001):
            self._send_chat()
            return "break"

    def _send_chat(self):
        msg = self.chat_input.get("1.0", "end").strip()
        if not msg:
            return
        self.chat_input.delete("1.0", "end")
        self.chat_input.configure(height=1)
        self._add_chat_msg("user", msg)
        self.chat_send_btn.state(["disabled"])
        typing = self._add_chat_msg("bot", "", typing=True)

        def _worker():
            try:
                if self.backend is None:
                    self.backend = F.get_text_backend()
                if self.backend is None:
                    raise RuntimeError("no backend loaded — train a text model first")
                info = self.backend.info()
                thought = None
                if info.get("has_think") and F.CFG.get("learning_think"):
                    thought = self.backend.think(msg)
                prompt = f"User: {msg}\nBot:" if self.backend.dialogue_mode else msg
                t0 = time.time()
                reply = self.backend.generate(prompt)
                dt = time.time() - t0
                reply = F.filter_output(reply)
                self.ui_queue.put(("chat_done", (typing, thought, reply, dt)))
            except Exception as e:
                self.ui_queue.put(("chat_error", (typing, str(e))))

        threading.Thread(target=_worker, daemon=True).start()

    def _add_chat_msg(self, role, text, typing=False):
        f = tk.Frame(self.chat_inner, bg=BG)
        f.pack(fill="x", padx=20, pady=6)

        if role == "user":
            bg, fg, anchor = USER_BG, TEXT, "e"
            side = "right"
        elif role == "think":
            bg, fg, anchor = THINK_BG, THINK_FG, "w"
            side = "left"
        else:
            bg, fg, anchor = BOT_BG, TEXT, "w"
            side = "left"

        bubble = tk.Frame(f, bg=bg, padx=14, pady=10)
        bubble.pack(side=side, anchor=anchor)
        if role == "think":
            tk.Frame(bubble, bg="#4a7a4a", width=3).pack(side="left", fill="y", padx=(0, 10))
            lbl = tk.Label(bubble, text=("💭 " if text else "") + text,
                           bg=bg, fg=fg, font=("Segoe UI", 10),
                           wraplength=620, justify="left", anchor="w")
        else:
            lbl = tk.Label(bubble, text=text,
                           bg=bg, fg=fg, font=("Segoe UI", 11),
                           wraplength=620, justify="left", anchor="w")
        lbl.pack(side="left", fill="x", expand=True)

        if typing:
            lbl.configure(text="▋")

        self.chat_canvas.update_idletasks()
        self.chat_canvas.yview_moveto(1.0)
        return lbl

    # ── agent tab ──────────────────────────────────────────
    def _build_agent_tab(self):
        wrap = tk.Frame(self.tab_agent, bg=BG)
        wrap.pack(fill="both", expand=True)

        top = tk.Frame(wrap, bg=PANEL)
        top.pack(fill="x", padx=20, pady=(20, 10))

        tk.Label(top, text="GIVE THE AGENT A GOAL",
                 bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=14, pady=(14, 6))

        row = tk.Frame(top, bg=PANEL)
        row.pack(fill="x", padx=14, pady=(0, 10))

        self.goal_input = tk.Entry(row, bg=PANEL2, fg=TEXT,
                                    insertbackground=TEXT,
                                    font=("Segoe UI", 11), relief="flat",
                                    highlightthickness=0)
        self.goal_input.pack(side="left", fill="x", expand=True,
                              ipady=8, padx=(0, 8))
        self.goal_input.bind("<Return>", lambda e: self._start_agent())

        self.goal_btn = ttk.Button(row, text="Run →",
                                    style="Accent.TButton",
                                    command=self._start_agent)
        self.goal_btn.pack(side="right")

        examples = tk.Frame(top, bg=PANEL)
        examples.pack(fill="x", padx=14, pady=(0, 14))

        for label, goal in [
            ("sort emails", "sort emails.csv into folders by category"),
            ("organize downloads", "organize files in the workspace by type"),
            ("find large files", "find the largest files in the workspace"),
            ("create hello.txt", "create hello.txt with today's date"),
            ("search TODOs", "search the workspace for TODO comments"),
            ("write report", "write report.md summarizing all files"),
        ]:
            b = tk.Button(examples, text=label, bg=PANEL2, fg=MUTED,
                          font=("Segoe UI", 9), relief="flat", padx=10, pady=4,
                          cursor="hand2", borderwidth=0,
                          activebackground=LINE, activeforeground=TEXT,
                          command=lambda g=goal: self._set_goal(g))
            b.pack(side="left", padx=(0, 6))

        # status
        status_bar = tk.Frame(wrap, bg=PANEL)
        status_bar.pack(fill="x", padx=20, pady=(0, 10))

        self.agent_dot = tk.Canvas(status_bar, width=10, height=10, bg=PANEL,
                                    highlightthickness=0)
        self.agent_dot.pack(side="left", padx=(14, 8), pady=14)
        self.agent_dot_dot = self.agent_dot.create_oval(1, 1, 9, 9,
                                                         fill=MUTED, outline="")

        self.agent_status_lbl = tk.Label(status_bar, text="Idle — give it a goal above.",
                                          bg=PANEL, fg=MUTED, font=("Segoe UI", 10))
        self.agent_status_lbl.pack(side="left")

        self.agent_cancel_btn = ttk.Button(status_bar, text="Cancel",
                                            style="Ghost.TButton",
                                            command=self._cancel_agent)
        self.agent_cancel_btn.pack(side="right", padx=(0, 14))
        self.agent_cancel_btn.state(["disabled"])

        self.agent_save_btn = ttk.Button(status_bar, text="Save trajectory",
                                          style="Ghost.TButton",
                                          command=self._save_trajectory)
        self.agent_save_btn.pack(side="right", padx=(0, 6))
        self.agent_save_btn.state(["disabled"])

        # steps area
        steps_frame = tk.Frame(wrap, bg=BG)
        steps_frame.pack(fill="both", expand=True, padx=20, pady=(0, 20))

        self.steps_canvas = tk.Canvas(steps_frame, bg=BG, highlightthickness=0)
        self.steps_scroll = tk.Scrollbar(steps_frame, orient="vertical",
                                          command=self.steps_canvas.yview)
        self.steps_canvas.configure(yscrollcommand=self.steps_scroll.set)
        self.steps_scroll.pack(side="right", fill="y")
        self.steps_canvas.pack(side="left", fill="both", expand=True)

        self.steps_inner = tk.Frame(self.steps_canvas, bg=BG)
        self.steps_window = self.steps_canvas.create_window(
            (0, 0), window=self.steps_inner, anchor="nw")
        self.steps_inner.bind("<Configure>",
            lambda e: self.steps_canvas.configure(scrollregion=self.steps_canvas.bbox("all")))
        self.steps_canvas.bind("<Configure>",
            lambda e: self.steps_canvas.itemconfigure(self.steps_window, width=e.width))

        def _wheel2(e):
            self.steps_canvas.yview_scroll(int(-e.delta / 120), "units")
        self.steps_canvas.bind_all("<MouseWheel>", _wheel2)

    def _set_goal(self, g):
        self.goal_input.delete(0, "end")
        self.goal_input.insert(0, g)
        self.goal_input.focus_set()

    def _start_agent(self):
        if self.agent_running:
            return
        goal = self.goal_input.get().strip()
        if not goal:
            return
        self.agent_goal = goal
        self.agent_steps = []
        self.agent_done = False
        self.agent_answer = ""
        self.agent_cancel_flag = False
        self.agent_running = True
        self.goal_btn.state(["disabled"])
        self.agent_cancel_btn.state(["!disabled"])
        self.agent_save_btn.state(["disabled"])
        for w in self.steps_inner.winfo_children():
            w.destroy()
        self._set_agent_status("running", "Planning…")
        self._set_dot(ACCENT, pulse=True)
        threading.Thread(target=self._run_agent, daemon=True).start()

    def _cancel_agent(self):
        self.agent_cancel_flag = True

    def _run_agent(self):
        try:
            ws = F.CFG.get("agent_workspace", "agent_workspace")
            os.makedirs(ws, exist_ok=True)
            backend = self.backend or F.get_text_backend()
            if backend is None:
                raise RuntimeError("no backend loaded")
            runner = F.AgentRunner(backend, ws,
                                    max_steps=F.CFG.get("agent_max_steps", 20),
                                    temperature=F.CFG.get("agent_temperature", 0.7))
            runner.history = []
            for step in range(1, F.CFG.get("agent_max_steps", 20) + 1):
                if self.agent_cancel_flag:
                    self.ui_queue.put(("agent_done", ("cancelled", [])))
                    return
                prompt = runner._build_prompt(self.agent_goal)
                try:
                    raw = backend.generate(prompt, max_tokens=200,
                                            temperature=F.CFG.get("agent_temperature", 0.7))
                except Exception as e:
                    raw = f"ERROR: {e}"
                tool, args = runner._parse(raw)
                if tool is None:
                    info = {"step": step, "tool": "?", "args": {},
                            "result": f"unparseable: {raw[:200]}"}
                    self.ui_queue.put(("agent_step", info))
                    runner.history.append(f"Step {step}: [unparseable]")
                    continue
                result = F._exec_tool(runner.tools, tool, args)
                info = {"step": step, "tool": tool, "args": args,
                        "result": result[:1000]}
                self.ui_queue.put(("agent_step", info))
                runner.history.append(f"Step {step}: {tool}({json.dumps(args)}) -> {result}")
                if tool == "done":
                    self.ui_queue.put(("agent_done", (args.get("answer", result), info["args"])))
                    return
            self.ui_queue.put(("agent_done", ("max steps reached", [])))
        except Exception as e:
            self.ui_queue.put(("agent_error", str(e)))

    def _render_step(self, s):
        card = tk.Frame(self.steps_inner, bg=PANEL, padx=14, pady=12)
        card.pack(fill="x", pady=(0, 10))

        hdr = tk.Frame(card, bg=PANEL)
        hdr.pack(fill="x", pady=(0, 8))
        tk.Label(hdr, text=f"STEP {s['step']}", bg=PANEL2, fg=ACCENT,
                 font=("Consolas", 9, "bold"), padx=8, pady=2).pack(side="left")
        tk.Label(hdr, text=s["tool"], bg=PANEL, fg=TEXT,
                 font=("Consolas", 11, "bold")).pack(side="left", padx=10)

        if s["args"]:
            a = tk.Label(card, text=json.dumps(s["args"])[:300],
                         bg=PANEL, fg=MUTED, font=("Consolas", 9),
                         wraplength=800, justify="left", anchor="w")
            a.pack(fill="x", pady=(0, 6))

        r = tk.Text(card, height=min(8, max(2, s["result"].count("\n") + 1)),
                    bg=BG, fg=THINK_FG, font=("Consolas", 9),
                    relief="flat", padx=10, pady=8, wrap="word",
                    borderwidth=1, highlightthickness=0)
        r.insert("1.0", s["result"])
        r.configure(state="disabled")
        r.pack(fill="x")

    def _finish_agent(self, answer):
        self.agent_running = False
        self.agent_done = True
        self.agent_answer = answer
        self.goal_btn.state(["!disabled"])
        self.agent_cancel_btn.state(["disabled"])
        self.agent_save_btn.state(["!disabled"])
        self._set_agent_status("done", f"Done — {len(self.agent_steps)} steps")
        self._set_dot(OK, pulse=False)

        if answer:
            f = tk.Frame(self.steps_inner, bg="#1a2a1a", padx=14, pady=12)
            f.pack(fill="x", pady=(0, 10))
            tk.Label(f, text="FINAL ANSWER", bg="#1a2a1a", fg=OK,
                     font=("Segoe UI", 9, "bold")).pack(anchor="w")
            tk.Label(f, text=answer, bg="#1a2a1a", fg=TEXT,
                     font=("Segoe UI", 11), wraplength=800,
                     justify="left", anchor="w").pack(anchor="w", pady=(6, 0))
            self.steps_canvas.update_idletasks()
            self.steps_canvas.yview_moveto(1.0)

    def _save_trajectory(self):
        try:
            traj = {
                "task": self.agent_goal,
                "result": {
                    "done": self.agent_done,
                    "answer": self.agent_answer,
                    "steps": len(self.agent_steps),
                    "history": [f"Step {s['step']}: {s['tool']}({json.dumps(s['args'])}) -> {s['result']}"
                                for s in self.agent_steps],
                },
            }
            fn = F.save_trajectory(traj)
            self.agent_save_btn.configure(text="Saved ✓")
            self.root.after(2000, lambda: self.agent_save_btn.configure(text="Save trajectory"))
        except Exception as e:
            messagebox.showerror("Save failed", str(e))

    def _set_agent_status(self, kind, text):
        self.agent_status_lbl.configure(text=text)
        colors = {"running": ACCENT, "done": OK, "": MUTED}
        self.agent_status_lbl.configure(fg=colors.get(kind, MUTED))

    def _set_dot(self, color, pulse=False):
        self.agent_dot.itemconfigure(self.agent_dot_dot, fill=color)
        if pulse:
            self._pulse_phase = 0
            self._pulse()

    def _pulse(self):
        if not self.agent_running:
            return
        self._pulse_phase = (self._pulse_phase + 1) % 20
        alpha = abs(math.sin(self._pulse_phase / 20 * math.pi))
        try:
            shade = int(255 * (0.5 + alpha * 0.5))
            color = f"#{shade:02x}{int(shade*0.66):02x}{int(shade*0.26):02x}"
            self.agent_dot.itemconfigure(self.agent_dot_dot, fill=color)
        except Exception:
            pass
        self.root.after(80, self._pulse)

    # ── models tab ─────────────────────────────────────────
    def _build_models_tab(self):
        wrap = tk.Frame(self.tab_models, bg=BG)
        wrap.pack(fill="both", expand=True, padx=20, pady=20)

        header = tk.Frame(wrap, bg=BG)
        header.pack(fill="x", pady=(0, 12))
        tk.Label(header, text="TRAINED MODELS", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(side="left")
        ttk.Button(header, text="Refresh", style="Ghost.TButton",
                   command=self._refresh_models).pack(side="right")

        self.models_canvas = tk.Canvas(wrap, bg=BG, highlightthickness=0)
        scroll = tk.Scrollbar(wrap, orient="vertical",
                               command=self.models_canvas.yview)
        self.models_canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.models_canvas.pack(side="left", fill="both", expand=True)

        self.models_inner = tk.Frame(self.models_canvas, bg=BG)
        win = self.models_canvas.create_window((0, 0), window=self.models_inner,
                                                 anchor="nw")
        self.models_inner.bind("<Configure>",
            lambda e: self.models_canvas.configure(scrollregion=self.models_canvas.bbox("all")))
        self.models_canvas.bind("<Configure>",
            lambda e: self.models_canvas.itemconfigure(win, width=e.width))

        self._refresh_models()

    def _refresh_models(self):
        for w in self.models_inner.winfo_children():
            w.destroy()
        ms = F.all_models()
        if not ms:
            tk.Label(self.models_inner, text="No trained models yet.",
                     bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(pady=30)
            return
        for m, f, p in ms:
            card = tk.Frame(self.models_inner, bg=PANEL, padx=14, pady=12)
            card.pack(fill="x", pady=(0, 8))
            tk.Label(card, text=f"{m} / {f}", bg=PANEL, fg=TEXT,
                     font=("Segoe UI", 11, "bold"), anchor="w").pack(fill="x")
            size_mb = os.path.getsize(p) / 1024 / 1024
            tk.Label(card, text=f"{size_mb:.2f} MB · {p}", bg=PANEL, fg=MUTED,
                     font=("Consolas", 9), anchor="w").pack(fill="x")

    # ── settings tab ───────────────────────────────────────
    def _build_settings_tab(self):
        wrap = tk.Frame(self.tab_settings, bg=BG)
        wrap.pack(fill="both", expand=True, padx=20, pady=20)

        tk.Label(wrap, text="SETTINGS", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 12))

        self.settings_canvas = tk.Canvas(wrap, bg=BG, highlightthickness=0)
        scroll = tk.Scrollbar(wrap, orient="vertical",
                               command=self.settings_canvas.yview)
        self.settings_canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.settings_canvas.pack(side="left", fill="both", expand=True)

        inner = tk.Frame(self.settings_canvas, bg=BG)
        win = self.settings_canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>",
            lambda e: self.settings_canvas.configure(scrollregion=self.settings_canvas.bbox("all")))
        self.settings_canvas.bind("<Configure>",
            lambda e: self.settings_canvas.itemconfigure(win, width=e.width))

        editable = [
            ("temperature",         "float", "chat randomness (0.05 – 2.0)"),
            ("top_k",               "int",   "sample from top-k tokens"),
            ("max_new_tokens",      "int",   "max reply length"),
            ("memory_turns",        "int",   "conversation memory"),
            ("agent_max_steps",     "int",   "agent step limit"),
            ("agent_temperature",   "float", "agent randomness"),
            ("agent_workspace",     "str",   "agent sandbox folder"),
            ("learning_think",      "bool",  "use learned Think: lines"),
        ]

        for key, kind, hint in editable:
            card = tk.Frame(inner, bg=PANEL, padx=14, pady=12)
            card.pack(fill="x", pady=(0, 8))

            tk.Label(card, text=key, bg=PANEL, fg=TEXT,
                     font=("Segoe UI", 11, "bold"), anchor="w").pack(fill="x")
            tk.Label(card, text=hint, bg=PANEL, fg=MUTED,
                     font=("Segoe UI", 9), anchor="w").pack(fill="x", pady=(2, 8))

            val = F.CFG.get(key, "")

            if kind == "bool":
                var = tk.BooleanVar(value=bool(val))
                def make_cb(k=key, v=var):
                    def cb():
                        F.CFG[k] = v.get()
                        F.save_cfg()
                    return cb
                chk = tk.Checkbutton(card, variable=var, bg=PANEL,
                                      fg=TEXT, activebackground=PANEL,
                                      activeforeground=TEXT, selectcolor=PANEL2,
                                      command=make_cb())
                chk.pack(anchor="w")
                continue

            row = tk.Frame(card, bg=PANEL)
            row.pack(fill="x")

            entry = tk.Entry(row, bg=PANEL2, fg=TEXT, insertbackground=TEXT,
                              font=("Consolas", 10), relief="flat",
                              highlightthickness=0)
            entry.insert(0, str(val))
            entry.pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 8))

            def make_save(k=key, e=entry, t=kind):
                def save():
                    raw = e.get().strip()
                    try:
                        if t == "int":
                            v = int(float(raw))
                        elif t == "float":
                            v = float(raw)
                        else:
                            v = raw
                        F.CFG[k] = v
                        F.save_cfg()
                        e.configure(bg="#0e2418", highlightbackground=OK)
                        self.root.after(600, lambda: e.configure(bg=PANEL2))
                    except Exception as ex:
                        e.configure(bg="#2a1010")
                        messagebox.showerror("Invalid value", str(ex))
                return save

            ttk.Button(row, text="Save", style="Accent.TButton",
                       command=make_save()).pack(side="right")

    # ── queue pump ─────────────────────────────────────────
    def _pump_queue(self):
        try:
            while True:
                kind, payload = self.ui_queue.get_nowait()
                if kind == "chat_done":
                    typing, thought, reply, dt = payload
                    typing.master.master.destroy()
                    if thought:
                        self._add_chat_msg("think", thought)
                    self._add_chat_msg("bot", reply or "…")
                    self.chat_send_btn.state(["!disabled"])
                elif kind == "chat_error":
                    typing, err = payload
                    typing.master.master.destroy()
                    self._add_chat_msg("bot", "⚠ " + err)
                    self.chat_send_btn.state(["!disabled"])
                elif kind == "agent_step":
                    self.agent_steps.append(payload)
                    self._render_step(payload)
                    self._set_agent_status("running",
                                            f"Working… step {len(self.agent_steps)}")
                elif kind == "agent_done":
                    answer, _ = payload
                    self._finish_agent(answer)
                elif kind == "agent_error":
                    self.agent_running = False
                    self.goal_btn.state(["!disabled"])
                    self.agent_cancel_btn.state(["disabled"])
                    self._set_agent_status("", "⚠ " + payload)
                    self._set_dot(ERR)
        except queue.Empty:
            pass
        self.root.after(80, self._pump_queue)

    # ── status ─────────────────────────────────────────────
    def _update_status(self):
        try:
            self.engine_label.configure(text=F.ENGINE)
            if self.backend is not None:
                info = self.backend.info()
                params = info.get("params", -1)
                if params and params > 0:
                    self.status_pill.configure(
                        text=f"{params:,} params",
                        bg="#0e2418", fg=OK)
                else:
                    self.status_pill.configure(
                        text=info.get("backend", "?"),
                        bg="#0e2418", fg=OK)
            else:
                self.status_pill.configure(
                    text="no model", bg="#2a1010", fg=ERR)
        except Exception:
            pass
        self.root.after(5000, self._update_status)

    def _on_close(self):
        self.root.destroy()


def main():
    root = tk.Tk()
    app = ForgeApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()