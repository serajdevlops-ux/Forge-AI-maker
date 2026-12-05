"""
forge.py — FORGE v8.0
Your local AI forge. Build, train, fine-tune, chat, play chess, train agents.

Run:  python forge.py

Engines at startup:
  1) PyTorch    full features (train, chat, audio, image, chess, agents)
  2) NumPy      chat only, no torch needed
  3) Llama.cpp  chat only, real GGUF model
"""

import os, sys, json, glob, math, random, re, secrets, shutil, threading, time
import importlib.util

APP_NAME = "FORGE"
VERSION = "8.0"
SETTINGS_FILE = "forge_settings.json"

DEFAULTS = {
    "temperature": 0.8, "top_k": 40, "max_new_tokens": 150,
    "batch_size": 16, "learning_rate": 0.0006, "device": "auto",
    "block_size": 128, "memory_turns": 6, "persona": "",
    "banned_words": [], "seed": -1,
    "thinking_style": "brief", "learning_think": True,
    "mic_threshold": 0.015, "mic_silence_ms": 700, "mic_max_sec": 8,
    "subtitle_window": 1.0, "subtitle_hop": 0.2, "subtitle_stable": 2,
    "tts_rate": 170, "record_folder": "samples/audio",
    "backend": "pytorch",
    "npz_path": "checkpoints/text/best.npz",
    "gguf_path": "models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    "chess_max_moves": 200,
    "agent_max_steps": 20,
    "agent_temperature": 0.7,
    "agent_workspace": "agent_workspace",
}


def load_json(p, d):
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except Exception:
            pass
    return d


def save_json(p, d):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    json.dump(d, open(p, "w"), indent=2)


def _has(mod):
    try:
        return importlib.util.find_spec(mod) is not None
    except Exception:
        return False


def _load_settings_early():
    if os.path.exists(SETTINGS_FILE):
        return {**DEFAULTS, **load_json(SETTINGS_FILE, {})}
    return dict(DEFAULTS)


_early_cfg = _load_settings_early()


def _bootstrap_menu():
    try:
        prior = _early_cfg.get("backend", "pytorch")
    except Exception:
        prior = "pytorch"
    t_ok = "✓" if _has("torch") else "✗"
    n_ok = "✓" if _has("numpy") else "✗"
    l_ok = "✓" if _has("llama_cpp") else "✗"
    print()
    print("  ╔══════════════════════════════════════════════════════╗")
    print("  ║  🔨 FORGE  —  choose your engine                     ║")
    print("  ╠══════════════════════════════════════════════════════╣")
    print(f"  ║  1) PyTorch    full features         installed [{t_ok}]   ║")
    print(f"  ║  2) NumPy      chat only, light      installed [{n_ok}]   ║")
    print(f"  ║  3) Llama.cpp  chat with real LLM    installed [{l_ok}]   ║")
    print("  ╚══════════════════════════════════════════════════════╝")
    print()
    names = ["pytorch", "numpy", "llama"]
    prompt = f"  Choose 1-3 (Enter = {prior}) > "
    while True:
        try:
            s = input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return prior
        if s == "":
            return prior
        if s in ("1", "2", "3"):
            return names[int(s) - 1]
        if s in names:
            return s
        print("  (1, 2, or 3)")


ENGINE = _bootstrap_menu()

if ENGINE == "pytorch":
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        HAS_TORCH = True
    except ImportError:
        print("\n  ⚠ PyTorch not installed: pip install torch")
        print("  Falling back to NumPy engine\n")
        ENGINE = "numpy"
        HAS_TORCH = False
        torch = nn = F = None
else:
    HAS_TORCH = False
    torch = nn = F = None

if ENGINE in ("pytorch", "numpy"):
    try:
        import numpy as np
        HAS_NUMPY = True
    except ImportError:
        print("\n  ⚠ NumPy not installed: pip install numpy")
        sys.exit(1)
else:
    HAS_NUMPY = False
    np = None

CHESS_LIB = None
CHESS_IMPORT_ERROR = None
if ENGINE == "pytorch":
    try:
        import chess as _chess_mod
        try:
            import chess.pgn as _chess_pgn
            if not hasattr(_chess_mod, "pgn"):
                setattr(_chess_mod, "pgn", _chess_pgn)
            CHESS_LIB = _chess_mod
        except ImportError as e:
            CHESS_IMPORT_ERROR = f"chess.pgn import failed: {e}"
            CHESS_LIB = None
    except ImportError as e:
        CHESS_IMPORT_ERROR = str(e)
        CHESS_LIB = None
    if CHESS_LIB is not None:
        loc = getattr(CHESS_LIB, "__file__", "?")
        if "site-packages" not in loc and "dist-packages" not in loc:
            CHESS_IMPORT_ERROR = f"chess loaded from unexpected location: {loc}"
            CHESS_LIB = None
        elif not hasattr(CHESS_LIB, "pgn"):
            CHESS_IMPORT_ERROR = "chess module loaded but 'pgn' submodule missing"
            CHESS_LIB = None


CFG = _early_cfg
CFG["backend"] = ENGINE
save_json(SETTINGS_FILE, CFG)


def save_cfg():
    save_json(SETTINGS_FILE, CFG)


def get_device():
    if not HAS_TORCH:
        return "cpu"
    if CFG["device"] == "cpu":
        return torch.device("cpu")
    if CFG["device"] == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def apply_seed():
    if CFG["seed"] >= 0:
        if HAS_TORCH:
            torch.manual_seed(CFG["seed"])
        random.seed(CFG["seed"])
        if HAS_NUMPY:
            np.random.seed(CFG["seed"])


def filter_output(text):
    for w in CFG["banned_words"]:
        if w:
            text = re.sub(re.escape(w), "*" * len(w), text, flags=re.IGNORECASE)
    return text.strip()


def _check_chess_dep():
    if CHESS_LIB is not None:
        return CHESS_LIB
    print("\n  ⚠ python-chess not available.")
    if CHESS_IMPORT_ERROR:
        print(f"    reason: {CHESS_IMPORT_ERROR}")
    print("\n  Install / fix:")
    print("    pip install --upgrade python-chess")
    return None


# ═══════════════════════════════════════════════════════════════════════════
# TOKENIZER
# ═══════════════════════════════════════════════════════════════════════════
class BPE:
    def __init__(self):
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

    def _stats(self, ids):
        c = {}
        for p in zip(ids, ids[1:]):
            c[p] = c.get(p, 0) + 1
        return c

    def _merge(self, ids, pair, idx):
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(idx)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def train(self, text, target, min_tokens):
        ids = list(text.encode("utf-8"))
        merges, vocab = {}, {i: bytes([i]) for i in range(256)}
        for i in range(max(0, target - 256)):
            if len(ids) <= min_tokens:
                break
            stats = self._stats(ids)
            if not stats:
                break
            pair = max(stats, key=stats.get)
            idx = 256 + i
            ids = self._merge(ids, pair, idx)
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
        self.merges, self.vocab = merges, vocab
        return self

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = self._stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids):
        try:
            return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")
        except KeyError:
            return ""

    def to_list(self):
        return [list(p) for p in self.merges.keys()]

    def from_list(self, ml):
        self.merges, self.vocab = {}, {i: bytes([i]) for i in range(256)}
        for i, item in enumerate(ml):
            idx = 256 + i
            if len(item) == 2 and isinstance(item[0], int):
                a, b = item
            elif len(item) == 2 and isinstance(item[0], (list, tuple)):
                a, b = item[0]
            else:
                continue
            self.merges[(a, b)] = idx
            self.vocab[idx] = self.vocab[a] + self.vocab[b]
        return self


# ═══════════════════════════════════════════════════════════════════════════
# MODELS
# ═══════════════════════════════════════════════════════════════════════════
CHESS_PIECE_INDEX = {
    'P': 1, 'N': 2, 'B': 3, 'R': 4, 'Q': 5, 'K': 6,
    'p': 7, 'n': 8, 'b': 9, 'r': 10, 'q': 11, 'k': 12,
    '.': 0,
}
CHESS_VOCAB = 13

if HAS_TORCH:
    class _Block(nn.Module):
        def __init__(self, n_embd, n_head, dropout=0.1):
            super().__init__()
            self.ln1 = nn.LayerNorm(n_embd)
            self.attn = nn.MultiheadAttention(n_embd, n_head, dropout=dropout, batch_first=True)
            self.ln2 = nn.LayerNorm(n_embd)
            self.mlp = nn.Sequential(
                nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
                nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout))

        def forward(self, x, mask):
            h = self.ln1(x)
            a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
            x = x + a
            return x + self.mlp(self.ln2(x))

    class TextLM(nn.Module):
        def __init__(self, vocab_size, n_embd=128, n_head=4, n_layer=4,
                     block_size=128, dropout=0.1):
            super().__init__()
            self.block_size = block_size
            self.tok_emb = nn.Embedding(vocab_size, n_embd)
            self.pos_emb = nn.Embedding(block_size, n_embd)
            self.blocks = nn.ModuleList([_Block(n_embd, n_head, dropout) for _ in range(n_layer)])
            self.ln_f = nn.LayerNorm(n_embd)
            self.head = nn.Linear(n_embd, vocab_size, bias=False)
            self.head.weight = self.tok_emb.weight
            self.apply(self._init)

        def _init(self, m):
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

        def n_params(self):
            return sum(p.numel() for p in self.parameters())

        def forward(self, idx, targets=None):
            B, T = idx.shape
            x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
            mask = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), 1)
            for blk in self.blocks:
                x = blk(x, mask)
            logits = self.head(self.ln_f(x))
            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                       targets.reshape(-1))
            return logits, loss

    class ImageGen(nn.Module):
        def __init__(self, vocab_size, n_embd=64, hidden=128, latent=256):
            super().__init__()
            self.tok_emb = nn.Embedding(vocab_size, n_embd)
            self.gru = nn.GRU(n_embd, hidden, batch_first=True)
            self.to_z = nn.Sequential(nn.Linear(hidden, latent), nn.LayerNorm(latent), nn.ReLU())
            self.from_z = nn.Linear(latent, 256 * 4 * 4)
            self.dec = nn.Sequential(
                nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
                nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.Conv2d(32, 3, 3, 1, 1), nn.Sigmoid())

        def n_params(self):
            return sum(p.numel() for p in self.parameters())

        def forward(self, ids):
            _, h = self.gru(self.tok_emb(ids))
            return self.dec(self.from_z(self.to_z(h[-1])).view(-1, 256, 4, 4))

    class AudioGen(nn.Module):
        SR = 16000

        def __init__(self, vocab_size, n_embd=64, hidden=128, latent=128):
            super().__init__()
            self.tok_emb = nn.Embedding(vocab_size, n_embd)
            self.gru = nn.GRU(n_embd, hidden, batch_first=True)
            self.to_z = nn.Sequential(nn.Linear(hidden, latent), nn.LayerNorm(latent), nn.ReLU())
            self.dec = nn.Sequential(
                nn.Linear(latent, 512), nn.ReLU(),
                nn.Linear(512, 2048), nn.ReLU(),
                nn.Linear(2048, self.SR), nn.Tanh())

        def n_params(self):
            return sum(p.numel() for p in self.parameters())

        def forward(self, ids):
            _, h = self.gru(self.tok_emb(ids))
            return self.dec(self.to_z(h[-1]))

    class AudioToText(nn.Module):
        def __init__(self, vocab_size, hidden=256):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(1, 32, 16, 8, 4), nn.ReLU(),
                nn.Conv1d(32, 64, 8, 4, 2), nn.ReLU(),
                nn.Conv1d(64, 128, 4, 2, 1), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1))
            self.to_h = nn.Linear(128, hidden)
            self.emb = nn.Embedding(vocab_size, hidden)
            self.gru = nn.GRU(hidden, hidden, 2, batch_first=True)
            self.head = nn.Linear(hidden, vocab_size)

        def n_params(self):
            return sum(p.numel() for p in self.parameters())

        def enc(self, w):
            return self.to_h(self.conv(w.unsqueeze(1)).squeeze(-1))

        def forward(self, w, c):
            h0 = self.enc(w).unsqueeze(0).repeat(2, 1, 1)
            out, _ = self.gru(self.emb(c[:, :-1]), h0)
            logits = self.head(out)
            return logits, F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                           c[:, 1:].reshape(-1), ignore_index=0)

    class ImageCaption(nn.Module):
        def __init__(self, vocab_size, hidden=256):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(),
                nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
                nn.Conv2d(128, 256, 3, 2, 1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1))
            self.to_h = nn.Linear(256, hidden)
            self.emb = nn.Embedding(vocab_size, hidden)
            self.gru = nn.GRU(hidden, hidden, 2, batch_first=True)
            self.head = nn.Linear(hidden, vocab_size)

        def n_params(self):
            return sum(p.numel() for p in self.parameters())

        def enc(self, im):
            return self.to_h(self.cnn(im).flatten(1))

        def forward(self, im, c):
            h0 = self.enc(im).unsqueeze(0).repeat(2, 1, 1)
            out, _ = self.gru(self.emb(c[:, :-1]), h0)
            logits = self.head(out)
            return logits, F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                           c[:, 1:].reshape(-1), ignore_index=0)

    class ChessNet(nn.Module):
        def __init__(self, n_embd=128, hidden=256, dropout=0.1):
            super().__init__()
            self.tok_emb = nn.Embedding(CHESS_VOCAB, 16)
            self.sq_emb = nn.Embedding(64, 16)
            self.encoder = nn.Sequential(
                nn.Linear(64 * 16, n_embd), nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(n_embd, hidden), nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 4096),
            )

        def n_params(self):
            return sum(p.numel() for p in self.parameters())

        def forward(self, board_idx):
            B, S = board_idx.shape
            x = self.tok_emb(board_idx) + self.sq_emb(torch.arange(64, device=board_idx.device))
            x = x.reshape(B, -1)
            return self.encoder(x)

    # ── AGENT MODEL ────────────────────────────────────────────────────────
    AGENT_VOCAB_DEFAULT = 2048  # learned from trajectories

    class AgentLM(nn.Module):
        """Small causal LM for agent trajectories.
        Trained on: STATE | ACTION | OBS lines.
        Generates next action given state+history.
        """
        def __init__(self, vocab_size, n_embd=128, n_head=4, n_layer=4,
                     block_size=256, dropout=0.1):
            super().__init__()
            self.block_size = block_size
            self.tok_emb = nn.Embedding(vocab_size, n_embd)
            self.pos_emb = nn.Embedding(block_size, n_embd)
            self.blocks = nn.ModuleList([_Block(n_embd, n_head, dropout) for _ in range(n_layer)])
            self.ln_f = nn.LayerNorm(n_embd)
            self.head = nn.Linear(n_embd, vocab_size, bias=False)
            self.head.weight = self.tok_emb.weight
            self.apply(self._init)

        def _init(self, m):
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

        def n_params(self):
            return sum(p.numel() for p in self.parameters())

        def forward(self, idx, targets=None):
            B, T = idx.shape
            x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
            mask = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), 1)
            for blk in self.blocks:
                x = blk(x, mask)
            logits = self.head(self.ln_f(x))
            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                       targets.reshape(-1))
            return logits, loss

    MODELS = {
        "text": TextLM, "image": ImageGen, "tts": AudioGen,
        "stt": AudioToText, "caption": ImageCaption, "agent": AgentLM,
    }
else:
    MODELS = {}
    ChessNet = None
    AgentLM = None


# ═══════════════════════════════════════════════════════════════════════════
# CHECKPOINT I/O
# ═══════════════════════════════════════════════════════════════════════════
def save_ckpt(path, mode, model, tok, config, extra=None, optimizer=None, step=0):
    if not HAS_TORCH:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    d = {"mode": mode, "version": VERSION, "model": model.state_dict(),
         "tokenizer_merges": tok.to_list() if tok is not None else [],
         "config": config, "training_step": step}
    if optimizer is not None:
        d["optimizer"] = optimizer.state_dict()
    if extra:
        d.update(extra)
    torch.save(d, path)


def load_ckpt(path, device, need_optimizer=False):
    if not HAS_TORCH:
        raise RuntimeError("PyTorch not installed")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    mode = ckpt["mode"]
    if mode == "chess":
        model = ChessNet(**ckpt["config"])
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()
        return model, None, ckpt
    tok = BPE().from_list(ckpt["tokenizer_merges"])
    model = MODELS[mode](vocab_size=len(tok.vocab), **ckpt["config"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, tok, ckpt


def export_npz(pt_path, npz_path):
    if not HAS_TORCH or not HAS_NUMPY:
        return False
    try:
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
        if ckpt.get("mode") != "text":
            return False
        weights = {k: v.detach().cpu().numpy() for k, v in ckpt["model"].items()}
        np.savez_compressed(npz_path, **weights)
        save_json(npz_path.replace(".npz", ".meta.json"), {
            "config": ckpt["config"],
            "tokenizer_merges": ckpt["tokenizer_merges"],
            "dialogue_mode": ckpt.get("dialogue_mode", False),
            "has_think": ckpt.get("has_think", False),
            "training_step": ckpt.get("training_step", 0),
        })
        return True
    except Exception as e:
        print(f"  npz export failed: {e}")
        return False


# ═══════════════════════════════════════════════════════════════════════════
# CONVERSATION
# ═══════════════════════════════════════════════════════════════════════════
CHATS_DIR = "chats"


class Conversation:
    def __init__(self, persona=""):
        self.persona = persona
        self.messages = []
        self.started = time.strftime("%Y-%m-%d %H:%M:%S")

    def add(self, role, content):
        self.messages.append({"role": role, "content": content})

    def build_prompt(self, new_input, dialogue_mode, max_turns, thought=None):
        parts = []
        if self.persona:
            parts.append(f"System: {self.persona}")
        recent = self.messages[-max_turns * 2:] if max_turns > 0 else []
        for m in recent:
            tag = "User" if m["role"] == "user" else "Bot"
            parts.append(f"{tag}: {m['content']}")
        if dialogue_mode:
            if thought:
                parts.append(f"User: {new_input}\nThink: {thought}\nBot:")
            else:
                parts.append(f"User: {new_input}\nBot:")
        else:
            parts.append(new_input)
        return "\n".join(parts)

    def save(self):
        os.makedirs(CHATS_DIR, exist_ok=True)
        fn = os.path.join(CHATS_DIR, f"chat_{int(time.time() * 1000)}.json")
        save_json(fn, {"started": self.started, "persona": self.persona,
                       "messages": self.messages})
        return fn


# ═══════════════════════════════════════════════════════════════════════════
# BACKENDS
# ═══════════════════════════════════════════════════════════════════════════
class TextBackend:
    name = "base"
    dialogue_mode = False
    has_think = False

    def generate(self, prompt, max_tokens=None, temperature=None, top_k=None):
        raise NotImplementedError

    def think(self, user_input):
        return None

    def info(self):
        return {"backend": self.name}


class PyTorchBackend(TextBackend):
    name = "pytorch"

    def __init__(self, ckpt_path="checkpoints/text/best.pt"):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not installed")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"no checkpoint at {ckpt_path} — train first")
        self.device = get_device()
        self.ckpt_path = ckpt_path
        self.model, self.tok, self.ckpt = load_ckpt(ckpt_path, self.device)
        self.dialogue_mode = self.ckpt.get("dialogue_mode", False)
        self.has_think = self.ckpt.get("has_think", False)
        self.block_size = self.ckpt["config"]["block_size"]

    def generate(self, prompt, max_tokens=None, temperature=None, top_k=None):
        mx = max_tokens if max_tokens is not None else CFG["max_new_tokens"]
        temp = temperature if temperature is not None else CFG["temperature"]
        k = top_k if top_k is not None else CFG["top_k"]
        ids = self.tok.encode(prompt)
        if not ids:
            return ""
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = []
        with torch.no_grad():
            for _ in range(mx):
                logits, _ = self.model(idx[:, -self.block_size:])
                logits = logits[:, -1, :] / max(temp, 0.01)
                if k:
                    v, _ = torch.topk(logits, min(k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                nxt = torch.multinomial(F.softmax(logits, -1), 1)
                idx = torch.cat([idx, nxt], 1)
                out.append(nxt.item())
                s = self.tok.decode(out)
                if "\n" in s:
                    return s.split("\n")[0].strip()
        return self.tok.decode(out).strip()

    def think(self, user_input):
        if not self.has_think or not CFG["learning_think"]:
            return None
        out = self.generate(f"User: {user_input}\nThink:",
                            max_tokens=80, temperature=0.7, top_k=20)
        out = out.replace("Think:", "").strip()
        return out if len(out) >= 3 else None

    def info(self):
        return {"backend": "pytorch", "params": self.model.n_params(),
                "vocab": len(self.tok.vocab), "has_think": self.has_think,
                "step": self.ckpt.get("training_step", 0),
                "dialogue_mode": self.dialogue_mode}


class NumpyBackend(TextBackend):
    name = "numpy"

    def __init__(self, npz_path=None):
        if not HAS_NUMPY:
            raise RuntimeError("numpy not installed")
        npz_path = npz_path or CFG.get("npz_path", "checkpoints/text/best.npz")
        if not os.path.exists(npz_path):
            pt_path = npz_path.replace(".npz", ".pt")
            if os.path.exists(pt_path) and HAS_TORCH:
                print(f"  exporting {pt_path} -> {npz_path}...")
                if not export_npz(pt_path, npz_path):
                    raise FileNotFoundError(f"couldn't export {pt_path}")
            else:
                raise FileNotFoundError(
                    f"no npz at {npz_path}\n"
                    f"  (train a text model with PyTorch first — it auto-exports)")
        self.npz_path = npz_path
        self.meta = load_json(npz_path.replace(".npz", ".meta.json"), {})
        self.tok = BPE().from_list(self.meta.get("tokenizer_merges", []))
        self.cfg = self.meta.get("config", {})
        self.dialogue_mode = self.meta.get("dialogue_mode", False)
        self.has_think = self.meta.get("has_think", False)
        self.block_size = self.cfg.get("block_size", 128)
        self.n_layer = self.cfg.get("n_layer", 4)
        self.n_head = self.cfg.get("n_head", 4)
        self.n_embd = self.cfg.get("n_embd", 128)
        data = np.load(npz_path)
        self.weights = {k: data[k] for k in data.files}

    def _ln(self, x, w, b, eps=1e-5):
        mean = x.mean(-1, keepdims=True)
        var = x.var(-1, keepdims=True)
        return (x - mean) / np.sqrt(var + eps) * w + b

    def _gelu(self, x):
        return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

    def _softmax(self, x, axis=-1):
        e = np.exp(x - x.max(axis=axis, keepdims=True))
        return e / e.sum(axis=axis, keepdims=True)

    def _forward_last(self, ids):
        T = len(ids)
        E = self.n_embd
        H = self.n_head
        DH = E // H
        w = self.weights
        x = w["tok_emb.weight"][ids] + w["pos_emb.weight"][:T]
        mask = np.triu(np.full((T, T), -1e9), k=1)
        for i in range(self.n_layer):
            p = f"blocks.{i}."
            h = self._ln(x, w[p + "ln1.weight"], w[p + "ln1.bias"])
            qkv = h @ w[p + "attn.in_proj_weight"].T + w[p + "attn.in_proj_bias"]
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(T, H, DH).transpose(1, 0)
            k = k.reshape(T, H, DH).transpose(1, 0)
            v = v.reshape(T, H, DH).transpose(1, 0)
            scores = q @ k.transpose(0, 2, 1) / np.sqrt(DH) + mask
            attn = self._softmax(scores, -1)
            o = (attn @ v).transpose(1, 0).reshape(T, E)
            o = o @ w[p + "attn.out_proj.weight"].T + w[p + "attn.out_proj.bias"]
            x = x + o
            h2 = self._ln(x, w[p + "ln2.weight"], w[p + "ln2.bias"])
            h3 = self._gelu(h2 @ w[p + "mlp.0.weight"].T + w[p + "mlp.0.bias"])
            h4 = h3 @ w[p + "mlp.2.weight"].T + w[p + "mlp.2.bias"]
            x = x + h4
        x = self._ln(x, w["ln_f.weight"], w["ln_f.bias"])
        return (x @ w["head.weight"].T)[-1]

    def generate(self, prompt, max_tokens=None, temperature=None, top_k=None):
        mx = max_tokens if max_tokens is not None else CFG["max_new_tokens"]
        temp = temperature if temperature is not None else CFG["temperature"]
        k = top_k if top_k is not None else CFG["top_k"]
        ids = self.tok.encode(prompt)
        if not ids:
            return ""
        out = []
        for _ in range(mx):
            logits = self._forward_last(ids[-self.block_size:]) / max(temp, 0.01)
            if k and k < len(logits):
                threshold = np.partition(logits, -k)[-k]
                logits = np.where(logits < threshold, -np.inf, logits)
            probs = self._softmax(logits)
            nxt = int(np.random.choice(len(probs), p=probs))
            ids.append(nxt)
            out.append(nxt)
            s = self.tok.decode(out)
            if "\n" in s:
                return s.split("\n")[0].strip()
        return self.tok.decode(out).strip()

    def think(self, user_input):
        if not self.has_think or not CFG["learning_think"]:
            return None
        out = self.generate(f"User: {user_input}\nThink:",
                            max_tokens=80, temperature=0.7, top_k=20)
        out = out.replace("Think:", "").strip()
        return out if len(out) >= 3 else None

    def info(self):
        return {"backend": "numpy", "params": -1, "vocab": len(self.tok.vocab),
                "has_think": self.has_think,
                "step": self.meta.get("training_step", 0),
                "dialogue_mode": self.dialogue_mode,
                "npz": os.path.basename(self.npz_path)}


class LlamaBackend(TextBackend):
    name = "llama"
    dialogue_mode = True
    has_think = False

    def __init__(self, gguf_path=None, n_ctx=2048):
        try:
            from llama_cpp import Llama
        except ImportError:
            raise RuntimeError(
                "llama-cpp-python not installed.\n"
                "  pip install llama-cpp-python")
        gguf_path = gguf_path or CFG.get("gguf_path", "")
        if not gguf_path or not os.path.exists(gguf_path):
            raise FileNotFoundError(
                f"GGUF model not found: {gguf_path}\n\n"
                f"  Download a small chat model:\n"
                f"    Qwen2.5-0.5B: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF\n"
                f"    TinyLlama:    https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF")
        self.gguf_path = gguf_path
        print(f"  loading GGUF: {os.path.basename(gguf_path)}")
        self.llm = Llama(model_path=gguf_path, n_ctx=n_ctx, verbose=False)

    def generate(self, prompt, max_tokens=None, temperature=None, top_k=None):
        mx = max_tokens if max_tokens is not None else CFG["max_new_tokens"]
        temp = temperature if temperature is not None else CFG["temperature"]
        cleaned = re.sub(r"^System:.*?\n", "", prompt, flags=re.MULTILINE)
        cleaned = cleaned.replace("Bot:", "").replace("Think:", "")
        cleaned = cleaned.replace("User:", "").strip()
        system = CFG.get("persona", "") or "You are Forge, a helpful local AI assistant."
        try:
            out = self.llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": cleaned},
                ],
                max_tokens=mx,
                temperature=max(temp, 0.01),
            )
            return out["choices"][0]["message"]["content"].strip()
        except Exception:
            try:
                out = self.llm(cleaned, max_tokens=mx,
                               temperature=max(temp, 0.01),
                               stop=["\nUser:", "\nBot:"])
                return out["choices"][0]["text"].strip()
            except Exception as e:
                return f"[llama error: {e}]"

    def info(self):
        return {"backend": "llama", "params": -1, "vocab": -1,
                "has_think": False, "step": -1, "dialogue_mode": True,
                "gguf": os.path.basename(self.gguf_path)}


_BACKEND_INSTANCE = None


def get_text_backend(force_reload=False):
    global _BACKEND_INSTANCE
    if _BACKEND_INSTANCE is not None and not force_reload:
        return _BACKEND_INSTANCE
    backend_name = CFG.get("backend", ENGINE)
    try:
        if backend_name == "pytorch":
            _BACKEND_INSTANCE = PyTorchBackend()
        elif backend_name == "numpy":
            _BACKEND_INSTANCE = NumpyBackend()
        elif backend_name == "llama":
            _BACKEND_INSTANCE = LlamaBackend()
        else:
            raise ValueError(f"unknown backend: {backend_name}")
    except Exception as e:
        print(f"\n  ⚠ couldn't load '{backend_name}' backend:")
        print(f"    {e}\n")
        _BACKEND_INSTANCE = None
    return _BACKEND_INSTANCE


# ═══════════════════════════════════════════════════════════════════════════
# AGENT — tools, runtime, learning
# ═══════════════════════════════════════════════════════════════════════════
def _safe_path(workspace, path):
    """Resolve path inside workspace, block traversal."""
    workspace = os.path.abspath(workspace)
    if not path:
        return workspace
    full = os.path.abspath(os.path.join(workspace, path))
    if not full.startswith(workspace + os.sep) and full != workspace:
        return None
    return full


def _make_tools(workspace):
    os.makedirs(workspace, exist_ok=True)
    tools = {}

    def tool(name, desc, params, fn):
        tools[name] = {"desc": desc, "params": params, "fn": fn}

    def t_ls(path="."):
        full = _safe_path(workspace, path)
        if full is None:
            return "ERROR: path outside workspace"
        if not os.path.exists(full):
            return f"ERROR: not found: {path}"
        try:
            entries = sorted(os.listdir(full))
            if not entries:
                return "(empty)"
            lines = []
            for e in entries:
                fp = os.path.join(full, e)
                if os.path.isdir(fp):
                    lines.append(f"[dir]  {e}")
                else:
                    lines.append(f"[file] {e}  ({os.path.getsize(fp)} bytes)")
            return "\n".join(lines)
        except Exception as ex:
            return f"ERROR: {ex}"

    def t_read(path):
        full = _safe_path(workspace, path)
        if full is None:
            return "ERROR: path outside workspace"
        if not os.path.exists(full):
            return f"ERROR: not found: {path}"
        try:
            with open(full, "r", encoding="utf-8", errors="replace") as f:
                data = f.read()
            if len(data) > 4000:
                return data[:4000] + f"\n... [truncated, {len(data)} total chars]"
            return data
        except Exception as ex:
            return f"ERROR: {ex}"

    def t_write(path, content):
        full = _safe_path(workspace, path)
        if full is None:
            return "ERROR: path outside workspace"
        try:
            os.makedirs(os.path.dirname(full) or workspace, exist_ok=True)
            with open(full, "w", encoding="utf-8") as f:
                f.write(content)
            return f"OK: wrote {len(content)} chars to {path}"
        except Exception as ex:
            return f"ERROR: {ex}"

    def t_append(path, content):
        full = _safe_path(workspace, path)
        if full is None:
            return "ERROR: path outside workspace"
        try:
            os.makedirs(os.path.dirname(full) or workspace, exist_ok=True)
            with open(full, "a", encoding="utf-8") as f:
                f.write(content)
            return f"OK: appended {len(content)} chars to {path}"
        except Exception as ex:
            return f"ERROR: {ex}"

    def t_mkdir(path):
        full = _safe_path(workspace, path)
        if full is None:
            return "ERROR: path outside workspace"
        try:
            os.makedirs(full, exist_ok=True)
            return f"OK: mkdir {path}"
        except Exception as ex:
            return f"ERROR: {ex}"

    def t_rm(path):
        full = _safe_path(workspace, path)
        if full is None:
            return "ERROR: path outside workspace"
        if not os.path.exists(full):
            return f"ERROR: not found: {path}"
        try:
            if os.path.isdir(full):
                shutil.rmtree(full)
            else:
                os.remove(full)
            return f"OK: removed {path}"
        except Exception as ex:
            return f"ERROR: {ex}"

    def t_search(needle, path="."):
        full = _safe_path(workspace, path)
        if full is None:
            return "ERROR: path outside workspace"
        if not os.path.exists(full):
            return f"ERROR: not found: {path}"
        hits = []
        try:
            if os.path.isfile(full):
                files = [full]
            else:
                files = []
                for root, _, fs in os.walk(full):
                    for f in fs:
                        files.append(os.path.join(root, f))
            for fp in files:
                try:
                    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                        for i, line in enumerate(f, 1):
                            if needle.lower() in line.lower():
                                rel = os.path.relpath(fp, workspace)
                                hits.append(f"{rel}:{i}: {line.rstrip()[:120]}")
                                if len(hits) >= 50:
                                    return "\n".join(hits)
                except Exception:
                    pass
            return "\n".join(hits) if hits else "(no matches)"
        except Exception as ex:
            return f"ERROR: {ex}"

    def t_run(cmd, timeout=15):
        """Run a shell command in the workspace. Guarded by a simple blocklist."""
        bad = ["rm -rf /", "format ", "del /f /s /q c:\\", "shutdown", "reboot"]
        low = cmd.lower()
        for b in bad:
            if b in low:
                return f"ERROR: command blocked: {b}"
        try:
            import subprocess
            result = subprocess.run(
                cmd, shell=True, cwd=workspace,
                capture_output=True, text=True, timeout=timeout)
            out = result.stdout or ""
            err = result.stderr or ""
            combined = out + (("\n[stderr]\n" + err) if err else "")
            if not combined.strip():
                combined = "(no output)"
            return combined[:4000]
        except Exception as ex:
            return f"ERROR: {ex}"

    def t_done(answer):
        return f"DONE: {answer}"

    tool("ls", "list files in a directory", {"path": "str (default '.')"}, t_ls)
    tool("read", "read a text file", {"path": "str"}, t_read)
    tool("write", "write a text file (overwrite)", {"path": "str", "content": "str"}, t_write)
    tool("append", "append to a file", {"path": "str", "content": "str"}, t_append)
    tool("mkdir", "create a directory", {"path": "str"}, t_mkdir)
    tool("rm", "remove a file or directory", {"path": "str"}, t_rm)
    tool("search", "grep for a string in files", {"needle": "str", "path": "str (default '.')"}, t_search)
    tool("run", "run a shell command in the workspace", {"cmd": "str"}, t_run)
    tool("done", "finish with an answer", {"answer": "str"}, t_done)

    return tools


def _tools_to_prompt(tools):
    lines = ["Available tools:"]
    for name, meta in tools.items():
        params = ", ".join(f"{k}: {v}" for k, v in meta["params"].items())
        lines.append(f"  {name}({params}) — {meta['desc']}")
    return "\n".join(lines)


def _exec_tool(tools, name, args):
    if name not in tools:
        return f"ERROR: unknown tool '{name}'"
    try:
        return tools[name]["fn"](**args)
    except TypeError as e:
        return f"ERROR: bad args for {name}: {e}"
    except Exception as e:
        return f"ERROR: {e}"


def _parse_action(text):
    """Parse 'tool: name' + 'args: {json}' from model output. Falls back to raw lines."""
    text = text.strip()
    if not text:
        return None, None

    # Try fenced json
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(1))
            return obj.get("tool"), obj.get("args", {})
        except Exception:
            pass

    # Try any {..} with tool+args
    m = re.search(r"(\{.*\})", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(1))
            if "tool" in obj:
                return obj.get("tool"), obj.get("args", {})
        except Exception:
            pass

    # Try key: value lines
    tm = re.search(r"tool\s*[:=]\s*(\w+)", text, re.IGNORECASE)
    am = re.search(r"args\s*[:=]\s*(\{.*\})", text, re.DOTALL | re.IGNORECASE)
    if tm:
        tool = tm.group(1)
        args = {}
        if am:
            try:
                args = json.loads(am.group(1))
            except Exception:
                args = {}
        return tool, args

    # Try first line as "name" then subsequent as args
    first = text.splitlines()[0].strip()
    if re.fullmatch(r"\w+", first) and first in ("ls", "read", "write", "append",
                                                  "mkdir", "rm", "search", "run", "done"):
        return first, {}

    return None, None


def _tool_call_block(name, args):
    return f"```json\n{json.dumps({'tool': name, 'args': args})}\n```"


class AgentRunner:
    """Plan → act → observe loop with tool-calling via the text backend."""

    def __init__(self, backend, workspace, max_steps=20, temperature=0.7):
        self.backend = backend
        self.workspace = workspace
        self.max_steps = max_steps
        self.temperature = temperature
        self.tools = _make_tools(workspace)
        self.history = []

    def _build_prompt(self, task):
        parts = [
            "You are an autonomous agent. You complete tasks by calling tools.",
            "",
            "Respond ONLY with a single fenced json block, one of:",
            _tool_call_block("ls", {"path": "."}),
            "or when finished:",
            _tool_call_block("done", {"answer": "your final answer"}),
            "",
            _tools_to_prompt(self.tools),
            "",
            f"Task: {task}",
            "",
            "History:",
        ]
        for step in self.history:
            parts.append(step)
        parts.append("")
        parts.append("Your next action:")
        return "\n".join(parts)

    def _parse(self, text):
        """Extract tool name + args from any model output."""
        text = text.strip()
        if not text:
            return None, None

        # Fenced json
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        candidates = []
        if m:
            candidates.append(m.group(1))
        for m in re.finditer(r"(\{[^{}]*\"tool\"[^{}]*\})", text, re.DOTALL):
            candidates.append(m.group(1))
        for m in re.finditer(r"(\{.*?\})", text, re.DOTALL):
            candidates.append(m.group(1))

        for c in candidates:
            try:
                obj = json.loads(c)
                if isinstance(obj, dict) and "tool" in obj:
                    return obj.get("tool"), obj.get("args", {}) or {}
            except Exception:
                continue

        # Plain "tool: name" line
        tm = re.search(r"tool\s*[:=]\s*(\w+)", text, re.IGNORECASE)
        if tm:
            name = tm.group(1)
            args = {}
            am = re.search(r"args\s*[:=]\s*(\{.*\})", text, re.DOTALL | re.IGNORECASE)
            if am:
                try:
                    args = json.loads(am.group(1))
                except Exception:
                    args = {}
            return name, args

        # First token is a tool name?
        first = text.splitlines()[0].strip().lower()
        valid = set(self.tools.keys())
        if first in valid:
            return first, {}

        return None, None

    def run(self, task, verbose=True):
        self.history = []
        for step in range(1, self.max_steps + 1):
            prompt = self._build_prompt(task)
            if verbose:
                print(f"\n  ─── step {step}/{self.max_steps} ───")
                print("  model thinking...", end="", flush=True)
            try:
                raw = self.backend.generate(prompt,
                                            max_tokens=200,
                                            temperature=self.temperature)
            except Exception as e:
                raw = f"ERROR: {e}"
            if verbose:
                print("\r" + " " * 30 + "\r", end="")

            tool, args = self._parse(raw)

            if tool is None:
                if verbose:
                    print(f"  ⚠ couldn't parse action from model output:")
                    print(f"    {raw[:300]}")
                self.history.append(f"Step {step}: [unparseable output]")
                continue

            if verbose:
                print(f"  → {tool}  {json.dumps(args)[:200]}")
            result = _exec_tool(self.tools, tool, args)

            if tool == "done":
                if verbose:
                    print(f"  ✓ {result[:300]}")
                return {"done": True, "answer": args.get("answer", result),
                        "steps": step, "history": list(self.history)}

            preview = result if len(result) < 500 else result[:500] + "..."
            if verbose:
                print(f"  ← {preview}")
            self.history.append(f"Step {step}: {tool}({json.dumps(args)}) -> {result}")

        return {"done": False, "answer": "max steps reached",
                "steps": self.max_steps, "history": list(self.history)}


# ═══════════════════════════════════════════════════════════════════════════
# AGENT — training on trajectories
# ═══════════════════════════════════════════════════════════════════════════
AGENT_TRAJ_DIR = "checkpoints/agent/trajectories"


def _traj_tokenize(tok, text):
    if not HAS_TORCH:
        return None
    ids = tok.encode(text)
    if not ids:
        ids = [32]
    return torch.tensor([ids], dtype=torch.long)


def collect_trajectory(backend, task, workspace, max_steps=None):
    max_steps = max_steps if max_steps is not None else CFG["agent_max_steps"]
    runner = AgentRunner(backend, workspace, max_steps=max_steps,
                         temperature=CFG["agent_temperature"])
    print(f"\n  task: {task}")
    result = runner.run(task, verbose=True)
    return {"task": task, "result": result}


def save_trajectory(traj, folder=AGENT_TRAJ_DIR):
    os.makedirs(folder, exist_ok=True)
    fn = os.path.join(folder, f"traj_{int(time.time()*1000)}.json")
    save_json(fn, traj)
    return fn


def load_trajectories(folder=AGENT_TRAJ_DIR):
    if not os.path.isdir(folder):
        return []
    trajs = []
    for p in sorted(glob.glob(os.path.join(folder, "*.json"))):
        d = load_json(p, None)
        if d and "task" in d:
            trajs.append(d)
    return trajs


def _trajectory_to_text(traj):
    """Turn a trajectory into a training sample: task + steps + done."""
    parts = [f"Task: {traj['task']}"]
    for step in traj.get("result", {}).get("history", []):
        parts.append(step)
    answer = traj.get("result", {}).get("answer", "")
    if answer:
        parts.append(f"done: {answer}")
    return "\n".join(parts)


def generate_synthetic_trajectories(backend, tasks, workspace):
    """Ask the current backend to solve tasks; keep successful ones."""
    saved = []
    for task in tasks:
        try:
            traj = collect_trajectory(backend, task, workspace)
            if traj["result"].get("done"):
                fn = save_trajectory(traj)
                saved.append(fn)
                print(f"  ✓ kept -> {os.path.basename(fn)}")
            else:
                print(f"  ✗ skipped (no done)")
        except Exception as e:
            print(f"  ! task failed: {e}")
    return saved


def train_agent_trajectories(trajs, steps, model_dir, fine_tune_from=None):
    if not HAS_TORCH:
        print("  PyTorch not installed")
        return None
    if not trajs:
        print("  no trajectories")
        return None
    device = get_device()

    corpus = "\n\n".join(_trajectory_to_text(t) for t in trajs)
    if len(corpus) < 200:
        print(f"  ⚠ corpus only {len(corpus)} chars — collect more trajectories")
        return None
    print(f"  corpus: {len(corpus):,} chars from {len(trajs)} trajectories")

    if fine_tune_from and os.path.exists(fine_tune_from):
        model, tok, ckpt = load_ckpt(fine_tune_from, device)
        config = ckpt["config"]
        print(f"  fine-tuning from {os.path.basename(fine_tune_from)}")
    else:
        tok = BPE().train(corpus, 1024, max(64, len(corpus.encode()) // 2))
        bs = min(256, max(64, len(corpus.encode()) // 20))
        n = len(corpus)
        if n < 3000:
            config = dict(n_embd=32, n_head=2, n_layer=1, block_size=bs)
        elif n < 15000:
            config = dict(n_embd=64, n_head=2, n_layer=2, block_size=bs)
        else:
            config = dict(n_embd=128, n_head=4, n_layer=4, block_size=bs)
        model = AgentLM(vocab_size=len(tok.vocab), **config).to(device)

    data = torch.tensor(tok.encode(corpus), dtype=torch.long)
    bs = config["block_size"]
    print(f"  tokens = {len(data):,}  params = {model.n_params():,}")
    if len(data) < bs + 4:
        print("  not enough tokens")
        return None

    n_val = int(len(data) * 0.1)
    train_data, val_data = (data[:-n_val], data[-n_val:]) if n_val >= bs + 2 else (data, None)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["learning_rate"],
                            betas=(0.9, 0.95), weight_decay=0.01)
    model.train()
    print(f"\n  training agent LM {steps} steps...\n")
    best_val = float("inf")
    for step in range(1, steps + 1):
        lr = CFG["learning_rate"] * (0.5 * (1 + math.cos(math.pi * step / steps))) + 3e-5
        for g in opt.param_groups:
            g["lr"] = lr
        ix = torch.randint(0, len(train_data) - bs - 1, (CFG["batch_size"],))
        x = torch.stack([train_data[i:i + bs] for i in ix]).to(device)
        y = torch.stack([train_data[i + 1:i + bs + 1] for i in ix]).to(device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % max(1, steps // 100) == 0 or step == steps:
            vmsg = ""
            if val_data is not None and step % max(1, steps // 10) == 0:
                model.eval()
                with torch.no_grad():
                    n = min(10, len(val_data) - bs - 1)
                    vx = torch.stack([val_data[i:i + bs] for i in range(n)]).to(device)
                    vy = torch.stack([val_data[i + 1:i + bs + 1] for i in range(n)]).to(device)
                    _, vl = model(vx, vy)
                    vmsg = f" val={vl.item():.3f}"
                    if vl.item() < best_val:
                        best_val = vl.item()
                        save_ckpt(os.path.join(model_dir, "best.pt"), "agent", model, tok,
                                  config, {"trajectories": len(trajs)}, opt, step)
                model.train()
            progress(step, steps, loss.item(), vmsg)
    print()
    save_ckpt(os.path.join(model_dir, "last.pt"), "agent", model, tok, config,
              {"trajectories": len(trajs)}, opt, steps)
    if not os.path.exists(os.path.join(model_dir, "best.pt")):
        save_ckpt(os.path.join(model_dir, "best.pt"), "agent", model, tok, config,
                  {"trajectories": len(trajs)}, opt, steps)
    print(f"  saved -> {model_dir}/")
    return model, tok


class AgentTrainedBackend:
    """Wraps a trained AgentLM as a text backend for the runner."""

    def __init__(self, model, tok, device):
        self.model = model
        self.tok = tok
        self.device = device
        self.block_size = model.block_size
        self.dialogue_mode = True
        self.has_think = False
        self.name = "agent"

    def generate(self, prompt, max_tokens=None, temperature=None, top_k=None):
        mx = max_tokens if max_tokens is not None else CFG["max_new_tokens"]
        temp = temperature if temperature is not None else CFG["temperature"]
        k = top_k if top_k is not None else CFG["top_k"]
        ids = self.tok.encode(prompt)
        if not ids:
            return ""
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = []
        with torch.no_grad():
            for _ in range(mx):
                logits, _ = self.model(idx[:, -self.block_size:])
                logits = logits[:, -1, :] / max(temp, 0.01)
                if k:
                    v, _ = torch.topk(logits, min(k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                nxt = torch.multinomial(F.softmax(logits, -1), 1)
                idx = torch.cat([idx, nxt], 1)
                out.append(nxt.item())
                s = self.tok.decode(out)
                if "```" in s or "\n" in s:
                    if "```json" in s and "```" in s[s.index("```json") + 7:]:
                        return s
                    if "\n" in s:
                        return s.split("\n")[0].strip()
        return self.tok.decode(out).strip()

    def think(self, user_input):
        return None

    def info(self):
        return {"backend": "agent", "params": self.model.n_params(),
                "vocab": len(self.tok.vocab), "has_think": False,
                "step": -1, "dialogue_mode": True}


# ═══════════════════════════════════════════════════════════════════════════
# AGENT FLOW (UI)
# ═══════════════════════════════════════════════════════════════════════════
def agent_flow():
    if not HAS_TORCH:
        print("  agent needs PyTorch engine")
        pause()
        return
    while True:
        forge_header("🤖  AGENT")
        agent_dir = "checkpoints/agent"
        has_trained = os.path.exists(os.path.join(agent_dir, "best.pt"))
        trajs = load_trajectories()
        c = ask("Pick:", [
            f"Run task with current backend   ({len(trajs)} trajectories)",
            f"Run task with TRAINED agent     {'✓' if has_trained else '✗'}",
            "Collect trajectories (auto)",
            "Train agent on trajectories",
            "Fine-tune agent",
            "Show agent info",
            "Back",
        ], subtitle=f"workspace: {CFG['agent_workspace']}/  ·  trained: {'yes' if has_trained else 'no'}")
        if c in (-1, 7):
            return
        if c == 1:
            _agent_run_flow(use_trained=False)
        elif c == 2:
            if not has_trained:
                print("  no trained agent — train one first (option 4)")
                pause()
                continue
            _agent_run_flow(use_trained=True)
        elif c == 3:
            _agent_collect_flow()
        elif c == 4:
            _agent_train_flow(agent_dir)
        elif c == 5:
            if not has_trained:
                print("  train an agent first")
                pause()
                continue
            _agent_train_flow(agent_dir, fine_tune=True)
        elif c == 6:
            _agent_info_flow(agent_dir)


def _agent_workspace():
    ws = CFG.get("agent_workspace", "agent_workspace")
    os.makedirs(ws, exist_ok=True)
    return ws


def _agent_run_flow(use_trained=False):
    forge_header("🤖  RUN AGENT TASK")
    backend = get_text_backend()
    if backend is None:
        print("  no backend loaded")
        pause()
        return

    if use_trained:
        path = "checkpoints/agent/best.pt"
        if not os.path.exists(path):
            print("  no trained agent")
            pause()
            return
        device = get_device()
        print("  loading trained agent...")
        model, tok, ckpt = load_ckpt(path, device)
        backend = AgentTrainedBackend(model, tok, device)
        print(f"  ✓ {model.n_params():,} params, {ckpt.get('trajectories', '?')} trajectories")

    ws = _agent_workspace()
    try:
        task = input("\n  Task (one sentence) > ").strip()
    except (EOFError, KeyboardInterrupt):
        return
    if not task:
        return

    max_steps = ask_number("Max steps?", CFG["agent_max_steps"], 1, 100, int)
    runner = AgentRunner(backend, ws, max_steps=max_steps,
                         temperature=CFG["agent_temperature"])
    result = runner.run(task, verbose=True)
    print(f"\n  done: {result['answer']}")
    print(f"  steps: {result['steps']}")
    try:
        keep = input("\n  save trajectory? (y/n) > ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        keep = "n"
    if keep.startswith("y"):
        traj = {"task": task, "result": result}
        fn = save_trajectory(traj)
        print(f"  ✓ saved -> {fn}")
    pause()


def _agent_collect_flow():
    forge_header("🤖  COLLECT TRAJECTORIES")
    backend = get_text_backend()
    if backend is None:
        print("  no backend loaded")
        pause()
        return

    ws = _agent_workspace()
    print(f"  workspace: {ws}/")
    print("\n  Enter tasks one per line (blank line to finish).")
    tasks = []
    while True:
        try:
            line = input("  task> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            break
        tasks.append(line)
    if not tasks:
        print("  no tasks")
        pause()
        return
    print(f"\n  collecting {len(tasks)} trajectories...")
    saved = generate_synthetic_trajectories(backend, tasks, ws)
    print(f"\n  kept {len(saved)} of {len(tasks)} trajectories")
    pause()


def _agent_train_flow(agent_dir, fine_tune=False):
    forge_header("🤖  TRAIN AGENT")
    trajs = load_trajectories()
    if len(trajs) < 3:
        print(f"  only {len(trajs)} trajectories — need at least 3")
        print("  (collect some first: Agent → Collect trajectories)")
        pause()
        return
    print(f"  {len(trajs)} trajectories available")
    steps = ask_preset()
    if not steps:
        return
    init = os.path.join(agent_dir, "best.pt") if fine_tune else None
    train_agent_trajectories(trajs, steps, agent_dir, fine_tune_from=init)
    pause()


def _agent_info_flow(agent_dir):
    forge_header("🤖  AGENT INFO")
    trajs = load_trajectories()
    print(f"  trajectories: {len(trajs)}")
    if trajs:
        words = sum(len(_trajectory_to_text(t)) for t in trajs)
        print(f"  corpus size:  {words:,} chars")
    path = os.path.join(agent_dir, "best.pt")
    if os.path.exists(path):
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            print(f"  trained model: {path}")
            print(f"  size:          {human_size(os.path.getsize(path))}")
            print(f"  config:        {ck['config']}")
            print(f"  step:          {ck.get('training_step', '?')}")
        except Exception as e:
            print(f"  error: {e}")
    else:
        print("  trained model: (none)")
    pause()


# ═══════════════════════════════════════════════════════════════════════════
# UI
# ═══════════════════════════════════════════════════════════════════════════
FORGE_BANNER = r"""
    ███████╗ ██████╗ ██████╗  ██████╗ ███████╗
    ██╔════╝██╔═══██╗██╔══██╗██╔════╝ ██╔════╝
    █████╗  ██║   ██║██████╔╝██║  ███╗█████╗
    ██╔══╝  ██║   ██║██╔══██╗██║   ██║██╔══╝
    ██║     ╚██████╔╝██║  ██║╚██████╔╝███████╗
    ╚═╝      ╚═════╝ ╚═╝  ╚═╝ ╚═════╝ ╚══════╝
         your local AI forge  ·  v""" + VERSION


def clear():
    os.system("cls" if os.name == "nt" else "clear")


def forge_header(subtitle=""):
    print("\n" + "═" * 60)
    if subtitle:
        print(f"  🔨  FORGE  ·  {subtitle}")
    else:
        print(f"  🔨  FORGE")
    print("═" * 60)


def ask(question, options, subtitle=None):
    print()
    if subtitle:
        print(f"  {subtitle}")
    print(f"  {question}")
    print()
    for i, o in enumerate(options, 1):
        print(f"    {i}) {o}")
    print()
    while True:
        try:
            s = input(f"  Choose 1-{len(options)} ('b' = back) > ").strip().lower()
            if s in ("b", "back", "exit", "quit"):
                return -1
            n = int(s)
            if 1 <= n <= len(options):
                return n
        except (ValueError, EOFError):
            pass
        except KeyboardInterrupt:
            print()
            return -1
        print(f"  (please type 1 to {len(options)})")


def ask_path(prompt, default):
    print()
    print(f"  {prompt}")
    print(f"  (blank = '{default}')")
    try:
        s = input("  > ").strip().strip('"').strip("'")
    except (EOFError, KeyboardInterrupt):
        return default
    return s if s else default


def ask_number(prompt, default, lo, hi, kind=float):
    print()
    print(f"  {prompt}")
    print(f"  (current: {default}, range: {lo} to {hi})")
    while True:
        try:
            s = input("  > ").strip()
        except (EOFError, KeyboardInterrupt):
            return default
        if not s:
            return default
        try:
            v = kind(s)
            if lo <= v <= hi:
                return v
        except ValueError:
            pass
        print(f"  (please type {lo} to {hi})")


def ask_text(prompt, default=""):
    print()
    print(f"  {prompt}")
    if default:
        print(f"  (blank = '{default}')")
    try:
        s = input("  > ").strip()
    except (EOFError, KeyboardInterrupt):
        return default
    return s if s else default


def pause():
    try:
        input("\n  (Enter to continue...)")
    except (EOFError, KeyboardInterrupt):
        pass


def progress(step, total, loss, extra=""):
    pct = step / total
    bars = int(pct * 30)
    bar = "█" * bars + "░" * (30 - bars)
    print(f"\r  [{bar}] {step}/{total}  loss={loss:.3f} {extra}", end="", flush=True)


def human_size(n):
    for u in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}TB"


def discover(paths, exts):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for e in exts:
                out.extend(glob.glob(os.path.join(p, "**", f"*{e}"), recursive=True))
        elif any(c in p for c in "*?["):
            out.extend(glob.glob(p, recursive=True))
        elif os.path.exists(p):
            out.append(p)
    return sorted(set(out))


def find_files_with_ext(exts):
    results = []
    for ext in exts:
        results.extend(glob.glob(f"**/*{ext}", recursive=True))
    return sorted(set(results))


PRESETS = {
    1: ("Tiny (seconds)", 300),
    2: ("Quick (a minute)", 1000),
    3: ("Normal (few min)", 3000),
    4: ("Long (10-30 min)", 10000),
    5: ("Extreme (1+ hour)", 50000),
    6: ("Custom", None),
}


def ask_preset():
    c = ask("How long should training take?", [n for n, _ in PRESETS.values()])
    if c == -1:
        return None
    _, steps = PRESETS[c]
    if steps is None:
        steps = ask_number("How many steps?", 3000, 10, 500000, int)
    return steps


# ═══════════════════════════════════════════════════════════════════════════
# AUDIO HELPERS
# ═══════════════════════════════════════════════════════════════════════════
def _normalize_audio(audio):
    if not HAS_NUMPY or len(audio) == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak > 0.01:
        return (audio / peak) * 0.8
    return audio


def trim_silence(audio, threshold=0.01, pad_ms=40):
    if not HAS_NUMPY or len(audio) == 0:
        return audio
    env = np.abs(audio)
    above = np.where(env > threshold)[0]
    if len(above) == 0:
        return audio
    pad = int(len(audio) * pad_ms / 1000)
    return audio[max(0, above[0] - pad):min(len(audio), above[-1] + pad)]


def _resample_to_16k(audio, sr):
    if not HAS_NUMPY:
        return audio
    if sr == 16000:
        return audio.astype("float32")
    r = sr / 16000
    L = max(1, int(len(audio) / r))
    ix = (np.arange(L) * r).astype(int)
    ix = ix[ix < len(audio)]
    return audio[ix].astype("float32")


def _fit_to_1s(audio, sr=16000):
    if not HAS_NUMPY:
        return audio
    if len(audio) == 0:
        return np.zeros(sr, dtype="float32")
    if len(audio) > sr:
        return audio[:sr]
    return np.pad(audio, (0, sr - len(audio)))


def _generate_via_pyttsx3(phrase, out_path, rate=170):
    try:
        import pyttsx3
    except ImportError:
        return False
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', rate)
        engine.setProperty('volume', 0.9)
        voices = engine.getProperty('voices')
        if voices:
            engine.setProperty('voice', voices[0].id)
        engine.save_to_file(phrase, out_path)
        engine.runAndWait()
        return os.path.exists(out_path) and os.path.getsize(out_path) > 200
    except Exception:
        return False


def generate_speech_samples(phrases, rate=None):
    try:
        import soundfile as sf
    except ImportError:
        print("  pip install soundfile")
        return None
    if not HAS_NUMPY:
        print("  numpy needed")
        return None
    rate = rate if rate is not None else CFG.get("tts_rate", 170)
    folder = "samples/audio"
    os.makedirs(folder, exist_ok=True)
    SR = 16000
    def safe_name(s):
        return re.sub(r'[^a-z0-9]+', '_', s.lower()).strip('_') or "sample"
    print(f"  generating {len(phrases)} speech samples at rate {rate}...")
    count = 0
    for i, phrase in enumerate(phrases):
        name = safe_name(phrase)
        wav_path = os.path.join(folder, f"{name}.wav")
        print(f"\r  [{i+1}/{len(phrases)}] {phrase:<40}", end="", flush=True)
        tmp = os.path.join(folder, f"_tmp_{name}.wav")
        ok = _generate_via_pyttsx3(phrase, tmp, rate=rate)
        if not ok or not os.path.exists(tmp):
            print(f"\r  [{i+1}/{len(phrases)}] {phrase:<40} SKIP", flush=True)
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except Exception:
                    pass
            continue
        try:
            d, sr = sf.read(tmp)
            if d.ndim > 1:
                d = d.mean(axis=1)
            d = _resample_to_16k(d, sr)
            d = trim_silence(d)
            d = _normalize_audio(d)
            d = _fit_to_1s(d, SR)
            sf.write(wav_path, d, SR)
            open(os.path.join(folder, f"{name}.txt"), "w").write(phrase)
            count += 1
        except Exception:
            pass
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except Exception:
                    pass
    print()
    if count > 0:
        print(f"  ✓ created {count} real speech samples in {folder}/")
        return folder
    return None


def make_sample_audio():
    phrases = ["hello", "goodbye", "yes", "no", "please", "thanks",
               "good morning", "good night", "how are you", "help",
               "sorry", "welcome", "excuse me", "see you",
               "one two three", "four five six",
               "the cat sat", "the dog ran",
               "it is raining", "i am happy"]
    folder = generate_speech_samples(phrases)
    if not folder:
        print("  ⚠ No TTS. Use 'Record voice to .wav' instead.")
    return folder


def _check_sounddevice():
    try:
        import sounddevice as sd
        return sd
    except ImportError:
        print("\n  ⚠ need 'sounddevice': pip install sounddevice")
        return None


def record_until_silence(max_sec=None, silence_ms=None, threshold=None):
    sd = _check_sounddevice()
    if sd is None or not HAS_NUMPY:
        return None
    SR = 16000
    max_sec = max_sec if max_sec is not None else CFG["mic_max_sec"]
    silence_ms = silence_ms if silence_ms is not None else CFG["mic_silence_ms"]
    threshold = threshold if threshold is not None else CFG["mic_threshold"]
    chunk_ms = 50
    chunk_size = int(SR * chunk_ms / 1000)
    silent_limit = silence_ms // chunk_ms
    max_chunks = max_sec * 1000 // chunk_ms
    buf, silent, started = [], 0, False
    frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    i = 0
    try:
        with sd.InputStream(samplerate=SR, channels=1, dtype="float32") as stream:
            for _ in range(max_chunks):
                chunk, _ = stream.read(chunk_size)
                chunk = chunk.flatten()
                energy = float(np.sqrt(np.mean(chunk ** 2)))
                buf.append(chunk.copy())
                if energy > threshold:
                    started = True
                    silent = 0
                elif started:
                    silent += 1
                    if silent >= silent_limit:
                        break
                meter = "█" * min(20, int(energy * 200))
                status = "listening" if started else "waiting"
                print(f"\r  🎤 {frames[i % len(frames)]} {status} [{meter:<20}]",
                      end="", flush=True)
                i += 1
    except Exception as e:
        print(f"\n  ⚠ mic error: {e}")
        return None
    print("\r" + " " * 60 + "\r", end="")
    if not buf:
        return None
    audio = np.concatenate(buf).flatten()
    if len(audio) < SR // 4:
        return None
    return audio


def play_audio(wav, sr=16000):
    sd = _check_sounddevice()
    if sd is None:
        return False
    try:
        sd.play(wav, sr)
        sd.wait()
        return True
    except Exception as e:
        print(f"  ⚠ speaker error: {e}")
        return False


def list_audio_devices():
    sd = _check_sounddevice()
    if sd is None:
        return
    print("\n  Audio devices:")
    try:
        devices = sd.query_devices()
        default_in = sd.default.device[0]
        default_out = sd.default.device[1]
        for i, d in enumerate(devices):
            in_ch = d["max_input_channels"]
            out_ch = d["max_output_channels"]
            mi = " ◀ default mic" if i == default_in and in_ch > 0 else ""
            mo = " ◀ default spk" if i == default_out and out_ch > 0 else ""
            kinds = []
            if in_ch > 0:
                kinds.append("IN")
            if out_ch > 0:
                kinds.append("OUT")
            ks = "/".join(kinds) if kinds else "—"
            print(f"    [{i}] {d['name']} ({ks}){mi}{mo}")
    except Exception as e:
        print(f"    error: {e}")


def record_to_wav_session():
    if _check_sounddevice() is None:
        return
    try:
        import soundfile as sf
    except ImportError:
        print("  pip install soundfile")
        return
    if not HAS_NUMPY:
        print("  numpy needed")
        return
    folder = CFG.get("record_folder", "samples/audio")
    os.makedirs(folder, exist_ok=True)
    def next_num():
        existing = glob.glob(os.path.join(folder, "rec_*.wav"))
        nums = []
        for fp in existing:
            m = re.search(r"rec_(\d+)", os.path.basename(fp))
            if m:
                nums.append(int(m.group(1)))
        return max(nums, default=0) + 1
    clear()
    print("\n  ══════════════════════════════════════════════════════════════")
    print("  🎙️  RECORD VOICE TO .WAV")
    print("  ══════════════════════════════════════════════════════════════")
    print(f"  Save folder : {folder}/")
    print(f"  Auto-stop   : after {CFG['mic_silence_ms']}ms silence")
    print("\n  Press Enter → speak → stops on pause → hear → keep or retry.")
    print("  'q' at any prompt to quit.\n")
    custom = ask_path("Change folder?", folder)
    if custom and custom != folder:
        folder = custom
        os.makedirs(folder, exist_ok=True)
    saved = 0
    while True:
        try:
            cmd = input("  (Enter to record, 'q' to quit) > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if cmd in ("q", "quit", "exit"):
            break
        try:
            caption = input("  Caption (optional) > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        audio = record_until_silence()
        if audio is None:
            print("  (nothing recorded)")
            continue
        audio = _normalize_audio(trim_silence(audio))
        print("  playback:")
        play_audio(audio)
        try:
            choice = input("  keep? (Y/n/r) > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if choice == "r":
            audio = record_until_silence()
            if audio is None:
                continue
            audio = _normalize_audio(trim_silence(audio))
            play_audio(audio)
            try:
                choice = input("  keep? (Y/n) > ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                break
        if choice.startswith("n"):
            print("  discarded")
            continue
        n = next_num()
        fname = f"rec_{n:03d}"
        if caption:
            safe = re.sub(r'[^a-z0-9]+', '_', caption.lower()).strip('_')[:40]
            if safe:
                fname = f"{fname}_{safe}"
        wav_path = os.path.join(folder, f"{fname}.wav")
        sf.write(wav_path, audio.astype("float32"), 16000)
        if caption:
            open(os.path.join(folder, f"{fname}.txt"), "w").write(caption)
        print(f"  ✓ saved: {wav_path}")
        saved += 1
    if saved > 0:
        print(f"\n  ✓ {saved} recording(s) saved to {folder}/\n")
    else:
        print("  (no recordings)")


# ═══════════════════════════════════════════════════════════════════════════
# SAMPLES
# ═══════════════════════════════════════════════════════════════════════════
DIALOGUE_SAMPLE = """User: hello
Think: greeting, greet back
Bot: Hello! How can I help you today?

User: what is 2 plus 2
Think: 2 + 2 = 4
Bot: 2 plus 2 is 4.

User: what is your name
Think: identity question, say I am Forge
Bot: I am Forge, a small AI trained on text data.

User: how are you
Think: well-being question, say doing well
Bot: I am doing well, thank you.

User: tell me a joke
Think: joke request, tell a short joke
Bot: Why did the computer go to the doctor? It had a virus.

User: goodbye
Think: farewell, say goodbye
Bot: Goodbye! Have a great day.

User: who made you
Think: origin question, made with PyTorch
Bot: I was forged with PyTorch as a small transformer.

User: thanks
Think: thanks given, acknowledge
Bot: You are welcome.

User: help
Think: help request, ask what they need
Bot: Sure, tell me what you need help with.

User: good night
Think: farewell, say good night
Bot: Good night! Sleep well.
"""


def make_sample_text():
    if not os.path.exists("data.txt"):
        open("data.txt", "w", encoding="utf-8").write(DIALOGUE_SAMPLE)
        print("  created data.txt")
    return "data.txt"


def make_sample_images():
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("  pip install pillow")
        return None
    folder = "samples/images"
    os.makedirs(folder, exist_ok=True)
    samples = [
        ("a_red_square", (255, 0, 0), "sq"), ("a_blue_square", (0, 0, 255), "sq"),
        ("a_green_square", (0, 200, 0), "sq"), ("a_yellow_square", (255, 220, 0), "sq"),
        ("a_red_circle", (255, 0, 0), "ci"), ("a_blue_circle", (0, 0, 255), "ci"),
        ("a_green_circle", (0, 200, 0), "ci"), ("a_purple_circle", (160, 0, 200), "ci"),
    ]
    for name, color, shape in samples:
        img = Image.new("RGB", (128, 128), (30, 30, 30))
        d = ImageDraw.Draw(img)
        if shape == "sq":
            d.rectangle([20, 20, 108, 108], fill=color)
        else:
            d.ellipse([20, 20, 108, 108], fill=color)
        img.save(os.path.join(folder, f"{name}.png"))
        open(os.path.join(folder, f"{name}.txt"), "w").write(name.replace("_", " "))
    print(f"  created {len(samples)} images in {folder}/")
    return folder


# ═══════════════════════════════════════════════════════════════════════════
# TRAINING (text/audio/image/caption)
# ═══════════════════════════════════════════════════════════════════════════
def train_text(data_arg, steps, model_dir, resume_from=None, fine_tune_from=None):
    if not HAS_TORCH:
        print("  PyTorch not installed")
        return None, None
    device = get_device()
    parts = []
    for p in discover([data_arg], [".txt", ".md"]):
        try:
            parts.append(open(p, encoding="utf-8").read())
        except Exception as e:
            print(f"  skip {p}: {e}")
    text = "\n\n".join(parts)
    if not text.strip():
        print("  no text")
        return None, None
    dialogue_mode = "User:" in text and "Bot:" in text
    has_think = "Think:" in text
    print(f"  text = {len(text):,}  style = {'dialogue' if dialogue_mode else 'free'}"
          f"{'  ✓ Think: format' if has_think else ''}")
    tok = None
    start_step = 0
    if resume_from and os.path.exists(resume_from):
        model, tok, ckpt = load_ckpt(resume_from, device)
        config = ckpt["config"]
        start_step = ckpt.get("training_step", 0)
        print(f"  resuming from step {start_step}")
    elif fine_tune_from and os.path.exists(fine_tune_from):
        model, tok, ckpt = load_ckpt(fine_tune_from, device)
        config = ckpt["config"]
        print(f"  fine-tuning existing model")
    else:
        tok = BPE().train(text, 1024, max(64, len(text.encode()) // 2))
        bs = min(CFG["block_size"], max(32, len(text.encode()) // 10))
        n = len(text)
        if n < 3000:
            config = dict(n_embd=32, n_head=2, n_layer=1, block_size=bs)
        elif n < 15000:
            config = dict(n_embd=64, n_head=2, n_layer=2, block_size=bs)
        elif n < 100000:
            config = dict(n_embd=128, n_head=4, n_layer=4, block_size=bs)
        else:
            config = dict(n_embd=192, n_head=6, n_layer=4, block_size=bs)
        model = TextLM(vocab_size=len(tok.vocab), **config).to(device)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    bs = config["block_size"]
    print(f"  tokens = {len(data):,}  params = {model.n_params():,}")
    if len(data) < bs + 4:
        print("  not enough tokens")
        return None, None
    n_val = int(len(data) * 0.1)
    train_data, val_data = (data[:-n_val], data[-n_val:]) if n_val >= bs + 2 else (data, None)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["learning_rate"],
                            betas=(0.9, 0.95), weight_decay=0.01)
    model.train()
    print(f"\n  training {steps} steps on {device}...\n")
    best_val = float("inf")
    for step in range(1, steps + 1):
        lr = CFG["learning_rate"] * (0.5 * (1 + math.cos(math.pi * step / steps))) + 3e-5
        for g in opt.param_groups:
            g["lr"] = lr
        ix = torch.randint(0, len(train_data) - bs - 1, (CFG["batch_size"],))
        x = torch.stack([train_data[i:i + bs] for i in ix]).to(device)
        y = torch.stack([train_data[i + 1:i + bs + 1] for i in ix]).to(device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        global_step = start_step + step
        if step % max(1, steps // 100) == 0 or step == steps:
            vmsg = ""
            if val_data is not None and step % max(1, steps // 10) == 0:
                model.eval()
                with torch.no_grad():
                    n = min(10, len(val_data) - bs - 1)
                    vx = torch.stack([val_data[i:i + bs] for i in range(n)]).to(device)
                    vy = torch.stack([val_data[i + 1:i + bs + 1] for i in range(n)]).to(device)
                    _, vl = model(vx, vy)
                    vmsg = f" val={vl.item():.3f}"
                    if vl.item() < best_val:
                        best_val = vl.item()
                        save_ckpt(os.path.join(model_dir, "best.pt"), "text", model, tok,
                                  config, {"dialogue_mode": dialogue_mode,
                                           "has_think": has_think}, opt, global_step)
                model.train()
            progress(step, steps, loss.item(), vmsg)
    print()
    save_ckpt(os.path.join(model_dir, "last.pt"), "text", model, tok, config,
              {"dialogue_mode": dialogue_mode, "has_think": has_think},
              opt, start_step + steps)
    if not os.path.exists(os.path.join(model_dir, "best.pt")):
        save_ckpt(os.path.join(model_dir, "best.pt"), "text", model, tok, config,
                  {"dialogue_mode": dialogue_mode, "has_think": has_think},
                  opt, start_step + steps)
    best_pt = os.path.join(model_dir, "best.pt")
    best_npz = os.path.join(model_dir, "best.npz")
    if os.path.exists(best_pt) and export_npz(best_pt, best_npz):
        print(f"  also exported {best_npz} (for numpy backend)")
    print(f"  saved -> {model_dir}/")
    return model, tok


def load_image_items(arg):
    try:
        from PIL import Image
    except ImportError:
        print("  pip install pillow")
        return []
    if not HAS_NUMPY or not HAS_TORCH:
        return []
    items = []
    for p in discover([arg], [".png", ".jpg", ".jpeg", ".bmp"]):
        try:
            sc = os.path.splitext(p)[0] + ".txt"
            cap = open(sc).read().strip() if os.path.exists(sc) else \
                os.path.splitext(os.path.basename(p))[0].replace("_", " ")
            im = Image.open(p).convert("RGB").resize((32, 32))
            arr = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.
            items.append((cap, arr))
        except Exception as e:
            print(f"  skip {p}: {e}")
    return items


def load_audio_items(arg):
    try:
        import soundfile as sf
    except ImportError:
        print("  pip install soundfile")
        return []
    if not HAS_NUMPY or not HAS_TORCH:
        return []
    items, n = [], 16000
    for p in discover([arg], [".wav", ".mp3", ".flac", ".ogg"]):
        try:
            sc = os.path.splitext(p)[0] + ".txt"
            cap = open(sc).read().strip() if os.path.exists(sc) else \
                os.path.splitext(os.path.basename(p))[0].replace("_", " ")
            d, sr = sf.read(p)
            if d.ndim > 1:
                d = d.mean(axis=1)
            d = _resample_to_16k(d, sr)
            d = _fit_to_1s(d, n)
            items.append((cap, torch.from_numpy(d.astype("float32"))))
        except Exception as e:
            print(f"  skip {p}: {e}")
    return items


def _enc_caps(tok, caps, device, prefix="\x00"):
    seqs = [tok.encode(prefix + c + "\n")[:32] for c in caps]
    L = max(len(s) for s in seqs)
    out = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s)
    return out.to(device)


def _warn_if_synthetic(items, mode="audio"):
    if len(items) < 10:
        print(f"  ⚠ only {len(items)} {mode} files — expect memorization")
    beeps = sum(1 for c, _ in items if any(
        w in c.lower() for w in
        ["beep", "tone", "buzz", "sweep", "pulse", "chord", "warble", "noise",
         "saw", "triangle"]))
    if items and beeps >= len(items) * 0.8:
        print(f"  ⚠ {beeps}/{len(items)} samples are synthetic (not speech)")
        print(f"    For real speech: Audio → Record voice to .wav")


def train_image(folder, steps, model_dir):
    if not HAS_TORCH:
        return
    device = get_device()
    items = load_image_items(folder)
    if len(items) < 4:
        print("  need 4+ images")
        return
    caps = " ".join(c for c, _ in items)
    tok = BPE().train(caps, 256, max(8, len(caps) // 4))
    config = dict(n_embd=64, hidden=128, latent=256)
    model = ImageGen(vocab_size=len(tok.vocab), **config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["learning_rate"],
                            weight_decay=0.01)
    model.train()
    print(f"\n  training {steps} steps...\n")
    for step in range(1, steps + 1):
        ix = torch.randint(0, len(items), (min(CFG["batch_size"], len(items)),))
        b = [items[i] for i in ix.tolist()]
        imgs = torch.stack([x[1] for x in b]).to(device)
        pred = model(_enc_caps(tok, [x[0] for x in b], device))
        loss = F.mse_loss(pred, imgs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % max(1, steps // 100) == 0:
            progress(step, steps, loss.item())
    print()
    save_ckpt(os.path.join(model_dir, "best.pt"), "image", model, tok, config)
    save_ckpt(os.path.join(model_dir, "last.pt"), "image", model, tok, config)
    print(f"  saved -> {model_dir}/")


def train_tts(folder, steps, model_dir, fine_tune_from=None):
    if not HAS_TORCH:
        return
    device = get_device()
    items = load_audio_items(folder)
    if len(items) < 4:
        print("  need 4+ files")
        return
    _warn_if_synthetic(items, "audio")
    if fine_tune_from and os.path.exists(fine_tune_from):
        model, tok, ckpt = load_ckpt(fine_tune_from, device)
        config = ckpt["config"]
        print(f"  fine-tuning from {os.path.basename(fine_tune_from)}")
        print(f"  vocab: {len(tok.vocab)}")
    else:
        caps = " ".join(c for c, _ in items)
        tok = BPE().train(caps, 256, max(8, len(caps) // 4))
        config = dict(n_embd=64, hidden=128, latent=128)
        model = AudioGen(vocab_size=len(tok.vocab), **config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["learning_rate"],
                            weight_decay=0.01)
    model.train()
    print(f"\n  training {steps} steps...\n")
    for step in range(1, steps + 1):
        ix = torch.randint(0, len(items), (min(CFG["batch_size"], len(items)),))
        b = [items[i] for i in ix.tolist()]
        wavs = torch.stack([x[1] for x in b]).to(device)
        pred = model(_enc_caps(tok, [x[0] for x in b], device, prefix=""))
        loss = F.mse_loss(pred, wavs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % max(1, steps // 100) == 0:
            progress(step, steps, loss.item())
    print()
    save_ckpt(os.path.join(model_dir, "best.pt"), "tts", model, tok, config)
    save_ckpt(os.path.join(model_dir, "last.pt"), "tts", model, tok, config)
    print(f"  saved -> {model_dir}/")


def train_stt(folder, steps, model_dir, fine_tune_from=None):
    if not HAS_TORCH:
        return
    device = get_device()
    items = load_audio_items(folder)
    if len(items) < 4:
        print("  need 4+ files")
        return
    _warn_if_synthetic(items, "audio")
    if fine_tune_from and os.path.exists(fine_tune_from):
        model, tok, ckpt = load_ckpt(fine_tune_from, device)
        config = ckpt["config"]
        print(f"  fine-tuning from {os.path.basename(fine_tune_from)}")
        print(f"  vocab: {len(tok.vocab)}")
    else:
        caps = " ".join(c for c, _ in items)
        tok = BPE().train(caps, 256, max(8, len(caps) // 4))
        config = dict(hidden=256)
        model = AudioToText(vocab_size=len(tok.vocab), **config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["learning_rate"],
                            weight_decay=0.01)
    model.train()
    print(f"\n  training {steps} steps...\n")
    for step in range(1, steps + 1):
        ix = torch.randint(0, len(items), (min(CFG["batch_size"], len(items)),))
        b = [items[i] for i in ix.tolist()]
        wavs = torch.stack([x[1] for x in b]).to(device)
        _, loss = model(wavs, _enc_caps(tok, [x[0] for x in b], device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % max(1, steps // 100) == 0:
            progress(step, steps, loss.item())
    print()
    save_ckpt(os.path.join(model_dir, "best.pt"), "stt", model, tok, config)
    save_ckpt(os.path.join(model_dir, "last.pt"), "stt", model, tok, config)
    print(f"  saved -> {model_dir}/")


def train_caption(folder, steps, model_dir):
    if not HAS_TORCH:
        return
    device = get_device()
    items = load_image_items(folder)
    if len(items) < 4:
        print("  need 4+ images")
        return
    caps = " ".join(c for c, _ in items)
    tok = BPE().train(caps, 256, max(8, len(caps) // 4))
    config = dict(hidden=256)
    model = ImageCaption(vocab_size=len(tok.vocab), **config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["learning_rate"],
                            weight_decay=0.01)
    model.train()
    print(f"\n  training {steps} steps...\n")
    for step in range(1, steps + 1):
        ix = torch.randint(0, len(items), (min(CFG["batch_size"], len(items)),))
        b = [items[i] for i in ix.tolist()]
        imgs = torch.stack([x[1] for x in b]).to(device)
        _, loss = model(imgs, _enc_caps(tok, [x[0] for x in b], device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % max(1, steps // 100) == 0:
            progress(step, steps, loss.item())
    print()
    save_ckpt(os.path.join(model_dir, "best.pt"), "caption", model, tok, config)
    save_ckpt(os.path.join(model_dir, "last.pt"), "caption", model, tok, config)
    print(f"  saved -> {model_dir}/")


# ═══════════════════════════════════════════════════════════════════════════
# CHESS
# ═══════════════════════════════════════════════════════════════════════════
def parse_pgn_file(pgn_path):
    chess = _check_chess_dep()
    if chess is None:
        return []
    games = []
    pgn_mod = None
    if hasattr(chess, "pgn"):
        pgn_mod = chess.pgn
    if pgn_mod is not None:
        try:
            with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
                while True:
                    try:
                        game = pgn_mod.read_game(f)
                    except Exception:
                        break
                    if game is None:
                        break
                    try:
                        moves = [(m.from_square, m.to_square) for m in game.mainline_moves()]
                        result = game.headers.get("Result", "*")
                        games.append((moves, result))
                    except Exception:
                        continue
            if games:
                return games
        except Exception as e:
            print(f"  chess.pgn failed ({e}), trying manual parse")

    try:
        raw = open(pgn_path, "r", encoding="utf-8", errors="ignore").read()
    except Exception as e:
        print(f"  couldn't read file: {e}")
        return []

    blocks = re.split(r"\n\s*\[Event ", raw)
    for blk in blocks:
        if not blk.strip():
            continue
        text = "[Event " + blk if not blk.startswith("[Event") else blk
        board = chess.Board()
        moves = []
        game_result = "*"
        m = re.search(r'\[Result\s+"([^"]+)"\]', text)
        if m:
            game_result = m.group(1)
        mv_start = 0
        for match in re.finditer(r'\n\s*\n', text):
            mv_start = match.end()
            break
        movetext = text[mv_start:] if mv_start else text
        movetext = re.sub(r"\{[^}]*\}", "", movetext)
        movetext = re.sub(r"\([^)]*\)", "", movetext)
        tokens = re.split(r"\s+", movetext)
        for tok in tokens:
            tok = tok.strip()
            if not tok or tok in ("1-0", "0-1", "1/2-1/2", "*"):
                continue
            tok = re.sub(r"^\d+\.+", "", tok)
            tok = re.sub(r"[?!+#]+$", "", tok)
            if not tok:
                continue
            try:
                move = board.parse_san(tok)
                moves.append((move.from_square, move.to_square))
                board.push(move)
            except Exception:
                break
        if moves:
            games.append((moves, game_result))
    return games


def train_chess(pgn_paths, steps, model_dir, fine_tune_from=None):
    if not HAS_TORCH:
        print("  PyTorch not installed")
        return None
    chess = _check_chess_dep()
    if chess is None:
        return None
    device = get_device()

    pgn_files = []
    for p in pgn_paths:
        if os.path.isdir(p):
            pgn_files.extend(glob.glob(os.path.join(p, "**", "*.pgn"), recursive=True))
        elif any(c in p for c in "*?["):
            pgn_files.extend(glob.glob(p, recursive=True))
        elif os.path.exists(p):
            pgn_files.append(p)
    pgn_files = sorted(set(pgn_files))
    if not pgn_files:
        print("  no .pgn files found")
        return None

    samples = []
    total_games = 0
    for pgn_path in pgn_files:
        print(f"  reading {pgn_path}...")
        games = parse_pgn_file(pgn_path)
        print(f"    {len(games)} games")
        total_games += len(games)
        for moves, _ in games:
            board = chess.Board()
            for from_sq, to_sq in moves:
                try:
                    piece = board.piece_at(from_sq)
                    if piece is None:
                        break
                except Exception:
                    break
                board_list = []
                for i in range(64):
                    p = board.piece_at(i)
                    board_list.append(CHESS_PIECE_INDEX.get(p.symbol(), 0) if p else 0)
                samples.append((board_list, from_sq * 64 + to_sq))
                try:
                    board.push(chess.Move(from_sq, to_sq))
                except Exception:
                    break

    if len(samples) < 100:
        print(f"  ⚠ only {len(samples)} positions across {total_games} games — need 100+")
        return None
    print(f"  total positions: {len(samples):,}  from {total_games} games")

    if fine_tune_from and os.path.exists(fine_tune_from):
        model, _, ckpt = load_ckpt(fine_tune_from, device)
        config = ckpt["config"]
        print(f"  fine-tuning from {os.path.basename(fine_tune_from)}")
    else:
        config = dict(n_embd=128, hidden=256, dropout=0.1)
        model = ChessNet(**config).to(device)
    print(f"  model params: {model.n_params():,}")

    random.shuffle(samples)
    boards = torch.tensor([s[0] for s in samples], dtype=torch.long)
    targets = torch.tensor([s[1] for s in samples], dtype=torch.long)

    opt = torch.optim.AdamW(model.parameters(), lr=CFG["learning_rate"])
    model.train()
    print(f"\n  training {steps} steps on {device}...\n")
    bs = min(CFG["batch_size"], len(samples))
    best_loss = float("inf")
    for step in range(1, steps + 1):
        ix = torch.randint(0, len(samples), (bs,))
        xb = boards[ix].to(device)
        yb = targets[ix].to(device)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % max(1, steps // 100) == 0 or step == steps:
            progress(step, steps, loss.item())
            if loss.item() < best_loss:
                best_loss = loss.item()
                save_ckpt(os.path.join(model_dir, "best.pt"), "chess", model, None,
                          config, {}, opt, step)
    print()
    save_ckpt(os.path.join(model_dir, "last.pt"), "chess", model, None,
              config, {}, opt, steps)
    if not os.path.exists(os.path.join(model_dir, "best.pt")):
        save_ckpt(os.path.join(model_dir, "best.pt"), "chess", model, None,
                  config, {}, opt, steps)
    print(f"  saved -> {model_dir}/")
    return model


def board_to_tensor(board):
    if not HAS_TORCH:
        return None
    idx = []
    for i in range(64):
        p = board.piece_at(i)
        idx.append(CHESS_PIECE_INDEX.get(p.symbol(), 0) if p else 0)
    return torch.tensor(idx, dtype=torch.long)


def pick_chess_move(model, board, device, temperature=0.0):
    chess = _check_chess_dep()
    if chess is None or not HAS_TORCH:
        return None
    legal = list(board.legal_moves)
    if not legal:
        return None
    if temperature > 0.05 and random.random() < 0.1:
        return random.choice(legal)
    bidx = board_to_tensor(board).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(bidx)[0].cpu()
    legal_indices = [m.from_square * 64 + m.to_square for m in legal]
    mask = torch.full_like(logits, -float("inf"))
    for li in legal_indices:
        mask[li] = logits[li]
    if temperature > 0.05:
        probs = torch.softmax(mask / temperature, -1)
        best = int(torch.multinomial(probs, 1).item())
    else:
        best = int(mask.argmax().item())
    from_sq = best // 64
    to_sq = best % 64
    move = chess.Move(from_sq, to_sq)
    if move in legal:
        return move
    for promo in [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]:
        m = chess.Move(from_sq, to_sq, promotion=promo)
        if m in legal:
            return m
    return random.choice(legal)


def chess_play_vs_model(model, device, model_plays_white=True, max_moves=200):
    chess = _check_chess_dep()
    if chess is None:
        return
    board = chess.Board()
    print("\n  Type moves in UCI (e.g. e2e4). 'quit' to exit. 'help' for legal.")
    print(f"  You play {'black' if model_plays_white else 'white'}.\n")
    for _ in range(max_moves):
        print(f"\n  {board}\n")
        if board.is_game_over():
            print(f"  game over: {board.result()}")
            return
        is_white = board.turn == chess.WHITE
        model_turn = (is_white and model_plays_white) or (not is_white and not model_plays_white)
        if model_turn:
            print("  model thinking...", end="", flush=True)
            move = pick_chess_move(model, board, device)
            if move is None:
                print("  model has no move")
                return
            print(f"\r  model plays: {move.uci()}          ")
            board.push(move)
        else:
            try:
                s = input("  your move> ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if s in ("quit", "exit"):
                return
            if s == "help":
                print("  legal:", " ".join(m.uci() for m in list(board.legal_moves)[:20]))
                continue
            try:
                move = chess.Move.from_uci(s)
                if move not in board.legal_moves:
                    print("  illegal")
                    continue
                board.push(move)
            except Exception:
                print("  invalid UCI")
                continue
    print("\n  max moves reached")


def chess_self_play(model, device, max_moves=200):
    chess = _check_chess_dep()
    if chess is None:
        return
    board = chess.Board()
    moves = 0
    for _ in range(max_moves):
        if board.is_game_over():
            break
        move = pick_chess_move(model, board, device, temperature=0.5)
        if move is None:
            break
        board.push(move)
        moves += 1
    print(f"\n  {board}\n")
    print(f"  {moves} moves, result: {board.result() if board.is_game_over() else 'unfinished'}")


def chess_session(model_dir):
    if not HAS_TORCH:
        print("  chess needs PyTorch")
        return
    chess = _check_chess_dep()
    if chess is None:
        return
    path = os.path.join(model_dir, "best.pt")
    if not os.path.exists(path):
        print("  no chess model — train first")
        return
    device = get_device()
    model, _, ckpt = load_ckpt(path, device)
    print(f"\n  ✓ loaded ({model.n_params():,} params, step {ckpt.get('training_step', '?')})")
    c = ask("What?", ["Play vs model (you white)", "Play vs model (you black)",
                      "Model vs itself", "Back"])
    if c == -1 or c == 4:
        return
    if c == 1:
        chess_play_vs_model(model, device, model_plays_white=False)
    elif c == 2:
        chess_play_vs_model(model, device, model_plays_white=True)
    elif c == 3:
        chess_self_play(model, device, CFG["chess_max_moves"])


def chess_flow():
    if not HAS_TORCH:
        print("  chess needs PyTorch engine")
        pause()
        return
    while True:
        forge_header("♟️  CHESS")
        if CHESS_LIB is None and CHESS_IMPORT_ERROR:
            print(f"  ⚠ python-chess issue: {CHESS_IMPORT_ERROR}")
            print(f"    fix: pip install --upgrade python-chess\n")
        model_dir = "checkpoints/chess"
        has = os.path.exists(os.path.join(model_dir, "best.pt"))
        c = ask("Pick:", [
            f"Play chess  {'✓' if has else '✗'}",
            "Train chess model (from PGN)",
            "Fine-tune chess model",
            "Show chess model info",
            "Back",
        ], subtitle=f"status: {'✓ trained' if has else '✗ no model'}")
        if c in (-1, 5):
            return
        if c == 1:
            if has:
                chess_session(model_dir)
            else:
                print("  train first")
                pause()
        elif c == 2:
            pgn = ask_path("PGN file or folder?", "games.pgn")
            if not (os.path.exists(pgn) or glob.glob(pgn) or glob.glob(os.path.join(pgn, "*.pgn"))):
                print(f"  ⚠ not found: {pgn}")
                pause()
                continue
            steps = ask_preset()
            if steps:
                train_chess([pgn], steps, model_dir)
            pause()
        elif c == 3:
            if not has:
                print("  train a chess model first")
                pause()
                continue
            pgn = ask_path("PGN file or folder?", "games.pgn")
            if not (os.path.exists(pgn) or glob.glob(pgn)):
                print(f"  ⚠ not found: {pgn}")
                pause()
                continue
            steps = ask_preset()
            if steps:
                train_chess([pgn], steps, model_dir,
                            fine_tune_from=os.path.join(model_dir, "best.pt"))
            pause()
        elif c == 4:
            if not has:
                print("  no model")
                pause()
                continue
            try:
                ck = torch.load(os.path.join(model_dir, "best.pt"),
                                map_location="cpu", weights_only=False)
                print(f"\n  config: {ck['config']}")
                print(f"  step:   {ck.get('training_step', '?')}")
                print(f"  size:   {human_size(os.path.getsize(os.path.join(model_dir, 'best.pt')))}")
            except Exception as e:
                print(f"  error: {e}")
            pause()


# ═══════════════════════════════════════════════════════════════════════════
# AUDIO SESSIONS
# ═══════════════════════════════════════════════════════════════════════════
def transcribe_audio(model, tok, device, audio, sr=16000):
    if not HAS_NUMPY or not HAS_TORCH:
        return ""
    audio = _resample_to_16k(audio, sr)
    results = []
    for start in range(0, len(audio), 16000):
        chunk = _fit_to_1s(audio[start:start + 16000], 16000)
        wav = torch.tensor(chunk.astype("float32")).unsqueeze(0).to(device)
        h = model.enc(wav).unsqueeze(0).repeat(2, 1, 1)
        cur = torch.zeros(1, 1, dtype=torch.long, device=device)
        out = []
        with torch.no_grad():
            for _ in range(32):
                o, h = model.gru(model.emb(cur), h)
                nxt = model.head(o[:, -1]).argmax(-1).item()
                if nxt in (0, 10):
                    break
                out.append(nxt)
                cur = torch.tensor([[nxt]], dtype=torch.long, device=device)
        text = tok.decode(out).strip()
        if text:
            results.append(text)
    return " ".join(results).strip()


def transcribe_one_window(model, tok, device, window):
    if not HAS_NUMPY or not HAS_TORCH:
        return ""
    window = _fit_to_1s(window, 16000)
    wav = torch.tensor(window.astype("float32")).unsqueeze(0).to(device)
    h = model.enc(wav).unsqueeze(0).repeat(2, 1, 1)
    cur = torch.zeros(1, 1, dtype=torch.long, device=device)
    out = []
    with torch.no_grad():
        for _ in range(16):
            o, h = model.gru(model.emb(cur), h)
            nxt = model.head(o[:, -1]).argmax(-1).item()
            if nxt in (0, 10):
                break
            out.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long, device=device)
    return tok.decode(out).strip()


def live_subtitles_session(model_dir):
    sd = _check_sounddevice()
    if sd is None or not HAS_NUMPY or not HAS_TORCH:
        return
    device = get_device()
    path = os.path.join(model_dir, "best.pt")
    if not os.path.exists(path):
        print("  no STT model trained yet")
        return
    model, tok, ckpt = load_ckpt(path, device)
    SR = 16000
    window_sec = CFG["subtitle_window"]
    hop_sec = CFG["subtitle_hop"]
    stable_need = CFG["subtitle_stable"]
    min_energy = CFG["mic_threshold"]
    window_size = int(SR * window_sec)
    hop_size = int(SR * hop_sec)
    clear()
    print("\n  ╔══════════════════════════════════════════════════════╗")
    print("  ║  🎤 LIVE SUBTITLES  ·  FORGE                         ║")
    print("  ╚══════════════════════════════════════════════════════╝")
    print("\n  Speak. Lines appear when stable. Ctrl+C to stop.\n")
    ring = np.zeros(window_size, dtype="float32")
    current_text, stable_count, last_committed = "", 0, ""
    committed = []
    try:
        with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                            blocksize=hop_size) as stream:
            while True:
                chunk, _ = stream.read(hop_size)
                chunk = chunk.flatten()
                if len(chunk) >= window_size:
                    ring = chunk[-window_size:]
                else:
                    ring = np.concatenate([ring[len(chunk):], chunk])
                energy = float(np.sqrt(np.mean(ring ** 2)))
                if energy < min_energy:
                    if current_text and stable_count >= stable_need and \
                            current_text != last_committed:
                        committed.append(current_text)
                        last_committed = current_text
                        print(f"  [{time.strftime('%H:%M:%S')}] {current_text}")
                    current_text, stable_count = "", 0
                    continue
                text = transcribe_one_window(model, tok, device, ring)
                if not text:
                    continue
                if text == current_text:
                    stable_count += 1
                else:
                    current_text, stable_count = text, 1
                if stable_count >= stable_need and text != last_committed:
                    committed.append(text)
                    last_committed = text
                    print(f"  [{time.strftime('%H:%M:%S')}] {text}")
                    current_text, stable_count = "", 0
    except KeyboardInterrupt:
        print(f"\n  stopped. {len(committed)} line(s) transcribed.\n")


def stt_live_session(model_dir):
    if _check_sounddevice() is None or not HAS_TORCH:
        return
    device = get_device()
    path = os.path.join(model_dir, "best.pt")
    if not os.path.exists(path):
        print("  no STT model trained yet")
        return
    model, tok, ckpt = load_ckpt(path, device)
    print("\n  === speech → text  (LIVE MIC) ===\n")
    while True:
        try:
            cmd = input("  (Enter to record, or 'exit') > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if cmd in ("exit", "quit", "q"):
            break
        audio = record_until_silence()
        if audio is None:
            print("  (nothing recorded)")
            continue
        print("  🧠 transcribing...", end="", flush=True)
        text = transcribe_audio(model, tok, device, audio)
        print(f"\r  📝 {text if text else '(nothing recognized)'}          \n")


def tts_live_session(model_dir):
    if _check_sounddevice() is None or not HAS_TORCH:
        return
    device = get_device()
    path = os.path.join(model_dir, "best.pt")
    if not os.path.exists(path):
        print("  no TTS model trained yet")
        return
    model, tok, ckpt = load_ckpt(path, device)
    print("\n  === text → speech  (LIVE) ===\n")
    while True:
        try:
            p = input("  say> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not p:
            continue
        if p.lower() in ("exit", "quit"):
            break
        ids = tok.encode(p)[:32]
        if not ids:
            print("  (no known words)")
            continue
        with torch.no_grad():
            wav = model(torch.tensor([ids], dtype=torch.long, device=device))[0].cpu().numpy()
        print("  🔊 ", end="", flush=True)
        if play_audio(wav):
            print("\r  ✓ played                    ")
        print()


def voice_conversation_session():
    if _check_sounddevice() is None or not HAS_TORCH:
        return
    device = get_device()
    need = {"text": "checkpoints/text/best.pt", "stt": "checkpoints/stt/best.pt",
            "tts": "checkpoints/tts/best.pt"}
    missing = [k for k, p in need.items() if not os.path.exists(p)]
    if missing:
        print(f"\n  Missing models: {', '.join(missing)}")
        return
    print("  loading...")
    tm, ttk, tck = load_ckpt(need["text"], device)
    sm, stk, sck = load_ckpt(need["stt"], device)
    am, atk, ack = load_ckpt(need["tts"], device)
    dialogue_mode = tck.get("dialogue_mode", False)
    has_think = tck.get("has_think", False)
    bs = tck["config"]["block_size"]
    conv = Conversation(persona=CFG.get("persona", ""))
    print("\n  === VOICE CONVERSATION ===\n")
    while True:
        try:
            cmd = input("  (Enter to talk, or 'exit') > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if cmd in ("exit", "quit", "q"):
            break
        audio = record_until_silence()
        if audio is None:
            print("  (nothing heard)")
            continue
        print("  🧠 hearing...", end="", flush=True)
        user_text = transcribe_audio(sm, stk, device, audio)
        print(f"\r  👤 {user_text or '(unclear)'}          ")
        if not user_text:
            continue
        thought = None
        if has_think and CFG["learning_think"] and CFG["thinking_style"] != "off":
            ids = ttk.encode(f"User: {user_text}\nThink:")
            if ids:
                idx = torch.tensor([ids], dtype=torch.long, device=device)
                with torch.no_grad():
                    for _ in range(60):
                        logits, _ = tm(idx[:, -bs:])
                        logits = logits[:, -1, :] / 0.7
                        v, _ = torch.topk(logits, 20)
                        logits[logits < v[:, [-1]]] = -float("inf")
                        nxt = torch.multinomial(F.softmax(logits, -1), 1)
                        idx = torch.cat([idx, nxt], 1)
                    thought = ttk.decode(idx[0].tolist()[len(ids):])
                    thought = thought.split("\n")[0].replace("Think:", "").strip()
                    if len(thought) < 3:
                        thought = None
                    if thought:
                        print(f"  💭 {thought}")
        prompt = conv.build_prompt(user_text, dialogue_mode,
                                   CFG["memory_turns"], thought=thought)
        ids = ttk.encode(prompt)
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        reply = ""
        with torch.no_grad():
            out = []
            for _ in range(CFG["max_new_tokens"]):
                logits, _ = tm(idx[:, -bs:])
                logits = logits[:, -1, :] / max(CFG["temperature"], 0.01)
                v, _ = torch.topk(logits, min(CFG["top_k"], logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
                nxt = torch.multinomial(F.softmax(logits, -1), 1)
                idx = torch.cat([idx, nxt], 1)
                out.append(nxt.item())
                s = ttk.decode(out)
                if "\n" in s:
                    reply = s.split("\n")[0].strip()
                    break
            if not reply:
                reply = ttk.decode(out).strip()
        reply = filter_output(reply)
        print(f"  🤖 {reply or '...'}          ")
        conv.add("user", user_text)
        conv.add("bot", reply or "")
        if reply:
            ids2 = atk.encode(reply)[:32]
            if ids2:
                with torch.no_grad():
                    wav = am(torch.tensor([ids2], dtype=torch.long, device=device))[0].cpu().numpy()
                print("  🔊 speaking...", end="", flush=True)
                play_audio(wav)
                print("\r  ✓ done                    ")
        print()


def audio_settings_flow():
    while True:
        forge_header("🎙️  MICROPHONE SETTINGS")
        print(f"  silence threshold  : {CFG['mic_threshold']}")
        print(f"  stop after silence : {CFG['mic_silence_ms']} ms")
        print(f"  max recording      : {CFG['mic_max_sec']} s")
        print(f"  subtitle window    : {CFG['subtitle_window']} s")
        print(f"  subtitle hop       : {CFG['subtitle_hop']} s")
        print(f"  subtitle stable    : {CFG['subtitle_stable']} x")
        print(f"  TTS rate           : {CFG['tts_rate']} wpm")
        print(f"  record folder      : {CFG['record_folder']}")
        c = ask("Change:", [
            "Silence threshold", "Stop after silence (ms)", "Max recording (s)",
            "Subtitle window (s)", "Subtitle hop (s)", "Subtitle stability",
            "TTS rate", "Record folder",
            "List audio devices", "Test microphone", "Back",
        ])
        if c in (-1, 11):
            return
        if c == 1:
            CFG["mic_threshold"] = ask_number("Threshold?", CFG["mic_threshold"], 0.001, 0.5)
        elif c == 2:
            CFG["mic_silence_ms"] = ask_number("Silence ms?", CFG["mic_silence_ms"], 200, 3000, int)
        elif c == 3:
            CFG["mic_max_sec"] = ask_number("Max seconds?", CFG["mic_max_sec"], 1, 30, int)
        elif c == 4:
            CFG["subtitle_window"] = ask_number("Window seconds?", CFG["subtitle_window"], 0.5, 3.0)
        elif c == 5:
            CFG["subtitle_hop"] = ask_number("Hop seconds?", CFG["subtitle_hop"], 0.1, 1.0)
        elif c == 6:
            CFG["subtitle_stable"] = ask_number("Stable repeats?", CFG["subtitle_stable"], 1, 5, int)
        elif c == 7:
            CFG["tts_rate"] = ask_number("TTS rate (wpm)?", CFG["tts_rate"], 100, 250, int)
        elif c == 8:
            CFG["record_folder"] = ask_text("Record folder?", CFG["record_folder"])
        elif c == 9:
            list_audio_devices()
            pause()
            continue
        elif c == 10:
            print("\n  recording 3 seconds...")
            audio = record_until_silence(max_sec=3)
            if audio is None:
                print("  (nothing)")
            else:
                print(f"  recorded {len(audio)/16000:.1f}s — playing back")
                play_audio(audio)
            pause()
            continue
        save_cfg()
        print("  saved!")


def stt_file_session(model_dir):
    try:
        import soundfile as sf
    except ImportError:
        print("  pip install soundfile")
        return
    if not HAS_TORCH:
        return
    device = get_device()
    path = os.path.join(model_dir, "best.pt")
    if not os.path.exists(path):
        print("  no STT model trained yet")
        return
    model, tok, ckpt = load_ckpt(path, device)
    print("\n  === transcribe audio FILE ===\n")
    audio_files = find_files_with_ext([".wav", ".mp3", ".flac", ".ogg"])
    if not audio_files:
        print("  no audio files found — record some first")
        return
    print(f"  found {len(audio_files)} audio file(s)")
    while True:
        try:
            p = input("  file> ").strip().strip('"').strip("'")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not p:
            continue
        if p.lower() in ("exit", "quit"):
            break
        if not os.path.exists(p):
            print(f"  ⚠ not found: {p}")
            continue
        ext = os.path.splitext(p)[1].lower()
        if ext not in (".wav", ".mp3", ".flac", ".ogg"):
            print(f"  ⚠ not audio: {ext}")
            continue
        try:
            d, sr = sf.read(p)
        except Exception as e:
            print(f"  ⚠ couldn't read: {e}")
            continue
        text = transcribe_audio(model, tok, device, d, sr)
        print(f"  -> {text if text else '(nothing recognized)'}\n")


def caption_session(model_dir):
    try:
        from PIL import Image
    except ImportError:
        print("  pip install pillow")
        return
    if not HAS_TORCH:
        return
    device = get_device()
    path = os.path.join(model_dir, "best.pt")
    if not os.path.exists(path):
        print("  no caption model trained yet")
        return
    model, tok, ckpt = load_ckpt(path, device)
    print("\n  === image → text ===\n")
    img_files = find_files_with_ext([".png", ".jpg", ".jpeg", ".bmp"])
    if not img_files:
        print("  no images found")
        return
    while True:
        try:
            p = input("  image> ").strip().strip('"').strip("'")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not p:
            continue
        if p.lower() in ("exit", "quit"):
            break
        if not os.path.exists(p):
            print(f"  ⚠ not found: {p}")
            continue
        ext = os.path.splitext(p)[1].lower()
        if ext not in (".png", ".jpg", ".jpeg", ".bmp"):
            print(f"  ⚠ not image: {ext}")
            continue
        try:
            im = Image.open(p).convert("RGB").resize((32, 32))
        except Exception as e:
            print(f"  ⚠ couldn't open: {e}")
            continue
        arr = torch.from_numpy(np.array(im)).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.
        h = model.enc(arr).unsqueeze(0).repeat(2, 1, 1)
        cur = torch.zeros(1, 1, dtype=torch.long, device=device)
        out = []
        with torch.no_grad():
            for _ in range(32):
                o, h = model.gru(model.emb(cur), h)
                nxt = model.head(o[:, -1]).argmax(-1).item()
                if nxt in (0, 10):
                    break
                out.append(nxt)
                cur = torch.tensor([[nxt]], dtype=torch.long, device=device)
        print(f"  -> {tok.decode(out).strip() or '(no caption)'}\n")


def image_session(model_dir):
    try:
        from PIL import Image
    except ImportError:
        print("  pip install pillow")
        return
    if not HAS_TORCH:
        return
    device = get_device()
    path = os.path.join(model_dir, "best.pt")
    if not os.path.exists(path):
        print("  no model")
        return
    model, tok, ckpt = load_ckpt(path, device)
    os.makedirs("my_pictures", exist_ok=True)
    print("\n  === image generator  ('exit') ===\n")
    while True:
        try:
            p = input("  prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not p:
            continue
        if p.lower() in ("exit", "quit"):
            break
        ids = tok.encode("\x00" + p + "\n")[:32]
        if not ids:
            print("  (no known words)")
            continue
        with torch.no_grad():
            img = model(torch.tensor([ids], dtype=torch.long, device=device))[0]
            img = img.cpu().permute(1, 2, 0).numpy()
        out = f"my_pictures/{int(time.time()*1000)}.png"
        Image.fromarray((img * 255).clip(0, 255).astype("uint8")).resize(
            (256, 256), Image.NEAREST).save(out)
        print(f"  saved -> {out}\n")


# ═══════════════════════════════════════════════════════════════════════════
# TEXT CHAT
# ═══════════════════════════════════════════════════════════════════════════
TEXT_MODES = {
    1: ("Free chat", 0.8),
    2: ("Creative", 1.3),
    3: ("Focused", 0.4),
    4: ("Q&A", 0.8),
    5: ("Story", 0.9),
    6: ("Poem", 1.0),
    7: ("Roleplay", 0.9),
}


def thinking_chat_session(style="chat", title="Chat"):
    backend = get_text_backend()
    if backend is None:
        print("  no backend loaded")
        return
    info = backend.info()
    conv = Conversation(persona=CFG.get("persona", ""))
    print(f"\n  ┌─ {title}  ·  FORGE ─────────────────────")
    print(f"  │ backend : {info['backend']}")
    if info.get("params", -1) > 0:
        print(f"  │ params  : {info['params']:,}")
    print(f"  │ thinks  : {'yes' if info.get('has_think') else 'no'}")
    print(f"  └────────────────────────────────────────\n")
    print("  commands: 'exit' · 'save' · 'clear' · 'style'\n")
    while True:
        try:
            user = input("  you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        low = user.lower()
        if low in ("exit", "quit"):
            break
        if low == "save":
            fn = conv.save()
            print(f"  ✓ saved -> {fn}")
            continue
        if low == "clear":
            conv = Conversation(persona=conv.persona)
            print("  ✓ memory cleared")
            continue
        if low == "style":
            cycle = {"off": "brief", "brief": "verbose", "verbose": "off"}
            CFG["thinking_style"] = cycle[CFG["thinking_style"]]
            save_cfg()
            print(f"  style = {CFG['thinking_style']}")
            continue
        thought = None
        if info.get("has_think") and CFG["learning_think"] and CFG["thinking_style"] != "off":
            start = time.time()
            thought = backend.think(user)
            elapsed = time.time() - start
            if thought:
                print(f"  💭 {thought}  ({elapsed:.1f}s)")
        prompt = conv.build_prompt(user, backend.dialogue_mode,
                                   CFG["memory_turns"], thought=thought)
        apply_seed()
        start = time.time()
        print("  ⏳ thinking...", end="", flush=True)
        reply = backend.generate(prompt)
        elapsed = time.time() - start
        print("\r" + " " * 30 + "\r", end="")
        reply = filter_output(reply)
        print(f"  bot> {reply or '...'}  ({elapsed:.1f}s)\n")
        conv.add("user", user)
        conv.add("bot", reply or "")
    if conv.messages:
        fn = conv.save()
        print(f"  ✓ auto-saved -> {fn}\n")


# ═══════════════════════════════════════════════════════════════════════════
# MODEL MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════
def all_models():
    ms = []
    if not HAS_TORCH:
        return ms
    for mode in list(MODELS.keys()) + ["chess"]:
        d = f"checkpoints/{mode}"
        for f in ["best.pt", "last.pt"]:
            p = os.path.join(d, f)
            if os.path.exists(p):
                ms.append((mode, f, p))
    return ms


def cmd_list_models():
    forge_header("📁 MY MODELS")
    ms = all_models()
    if not ms:
        print("  (none)")
        return
    print(f"  {'mode':<10} {'file':<10} {'size':>10}   path")
    print("  " + "-" * 60)
    for m, f, p in ms:
        print(f"  {m:<10} {f:<10} {human_size(os.path.getsize(p)):>10}   {p}")


def cmd_model_details():
    forge_header("📋 MODEL DETAILS")
    ms = all_models()
    if not ms:
        print("  (none)")
        return
    c = ask("Which?", [f"{m}/{f}" for m, f, _ in ms])
    if c == -1:
        return
    m, f, p = ms[c - 1]
    try:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        print(f"\n  file:    {p}")
        print(f"  size:    {human_size(os.path.getsize(p))}")
        print(f"  mode:    {ck['mode']}")
        tm = ck.get("tokenizer_merges", [])
        print(f"  vocab:   {len(tm) + 256 if tm else 'n/a'}")
        print(f"  step:    {ck.get('training_step', '?')}")
        print(f"  config:  {ck['config']}")
        if "has_think" in ck:
            print(f"  think:   {ck['has_think']}")
    except Exception as e:
        print(f"  error: {e}")


def cmd_delete_model():
    forge_header("🗑️  DELETE MODEL")
    ms = all_models()
    if not ms:
        print("  (none)")
        return
    c = ask("Which?", [f"{m}/{f}" for m, f, _ in ms])
    if c == -1:
        return
    m, f, p = ms[c - 1]
    if ask(f"Delete {p}?", ["Yes", "No"]) == 1:
        os.remove(p)
        print(f"  deleted {p}")


def cmd_backup():
    if not os.path.isdir("checkpoints"):
        print("  nothing")
        return
    stamp = time.strftime("%Y%m%d_%H%M%S")
    name = f"forge_backup_{stamp}"
    shutil.copytree("checkpoints", name)
    print(f"  saved -> {name}/")


def cmd_reset():
    forge_header("💥 RESET EVERYTHING")
    if ask("Delete ALL models, chats, and settings?", ["Yes", "No"]) == 1:
        for d in ["checkpoints", "chats"]:
            if os.path.isdir(d):
                shutil.rmtree(d)
        if os.path.exists(SETTINGS_FILE):
            os.remove(SETTINGS_FILE)
        print("  reset complete")


# ═══════════════════════════════════════════════════════════════════════════
# SERVER
# ═══════════════════════════════════════════════════════════════════════════
FORGE_SERVER_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Forge</title>
<style>
body{font-family:system-ui;background:#1a1a1a;color:#e0e0e0;margin:0;padding:20px;min-height:100vh}
h1{text-align:center;letter-spacing:2px;color:#e8a33d;margin:10px 0 20px}
#messages{max-width:800px;margin:0 auto;min-height:70vh;display:flex;flex-direction:column;gap:12px}
.msg{padding:10px 14px;border-radius:8px;white-space:pre-wrap;max-width:80%;line-height:1.5}
.user{background:#2a4a7a;margin-left:auto}
.bot{background:#2a2a2a}
.think{background:#1f2a1f;border-left:3px solid #4a7a4a;font-size:13px;color:#b0b0b0;padding:8px 12px;border-radius:6px}
#input-area{max-width:800px;margin:20px auto;display:flex;gap:8px}
#input{flex:1;padding:12px;background:#1a1a1a;border:1px solid #333;border-radius:6px;color:#e0e0e0;font-family:inherit}
button{padding:12px 20px;background:#e8a33d;color:#1a1a1a;border:none;border-radius:6px;cursor:pointer;font-weight:600}
</style></head><body>
<h1>🔨 FORGE</h1>
<div id="messages"></div>
<div id="input-area"><input id="input" placeholder="Type a message..." autofocus><button onclick="send()">Send</button></div>
<script>
var SESSION='web-'+Math.random().toString(36).slice(2,10);
async function send(){var i=document.getElementById('input');var m=i.value.trim();if(!m)return;i.value='';addMsg('user',m);var r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:m,session:SESSION})});var d=await r.json();if(d.thought)addMsg('think',d.thought);addMsg('bot',d.reply||'...');}
function addMsg(role,text){var div=document.createElement('div');div.className='msg '+role;div.textContent=text;document.getElementById('messages').appendChild(div);div.scrollIntoView({behavior:'smooth'});}
document.getElementById('input').addEventListener('keydown',function(e){if(e.key==='Enter')send()});
</script></body></html>"""


def start_server(port=8000, api_key=None):
    from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
    backend = get_text_backend()
    if backend is None:
        print("  no backend loaded")
        return
    info = backend.info()
    print(f"  backend: {info['backend']}")
    conversations = {}
    lock = threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass
        def _send(self, code, body, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body.encode() if isinstance(body, str) else body)
        def _json(self, d, code=200):
            self._send(code, json.dumps(d))
        def _check_auth(self):
            if not api_key:
                return True
            return self.headers.get("Authorization", "") == f"Bearer {api_key}"
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, FORGE_SERVER_HTML, "text/html; charset=utf-8")
        def do_POST(self):
            if not self._check_auth():
                return self._json({"error": "unauthorized"}, 401)
            n = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(n)) if n else {}
            except Exception:
                return self._json({"error": "bad json"}, 400)
            if self.path == "/api/chat":
                msg = body.get("message", "").strip()
                if not msg:
                    return self._json({"error": "empty"}, 400)
                session = body.get("session", "default")
                with lock:
                    if session not in conversations:
                        conversations[session] = Conversation(persona=CFG["persona"])
                    conv = conversations[session]
                    thought = None
                    if info.get("has_think") and CFG["learning_think"]:
                        thought = backend.think(msg)
                    prompt = conv.build_prompt(msg, backend.dialogue_mode,
                                               CFG["memory_turns"], thought=thought)
                    apply_seed()
                    reply = filter_output(backend.generate(prompt))
                    conv.add("user", msg)
                    conv.add("bot", reply)
                self._json({"reply": reply, "thought": thought})
            else:
                self._send(404, "not found", "text/plain")
    try:
        server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    except OSError as e:
        print(f"  couldn't bind: {e}")
        return
    print(f"\n  🌐 FORGE server: http://localhost:{port}")
    if api_key:
        print(f"  🔑 key: {api_key}")
    print("  Ctrl+C to stop\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopping...")
    finally:
        server.shutdown()


def server_flow():
    forge_header("🌐  START SERVER")
    backend = get_text_backend()
    if backend is None:
        print("  no backend loaded")
        pause()
        return
    port = ask_number("Port?", 8000, 1024, 65535, int)
    api_key = None
    kc = ask("API key?", ["No — open", "Yes — generate", "Yes — I'll type it"])
    if kc == 2:
        api_key = secrets.token_hex(16)
        print(f"\n  API key: {api_key}")
    elif kc == 3:
        api_key = ask_text("API key", "") or None
    start_server(port=port, api_key=api_key)
    pause()


# ═══════════════════════════════════════════════════════════════════════════
# FLOWS
# ═══════════════════════════════════════════════════════════════════════════
def text_flow():
    global _BACKEND_INSTANCE
    backend = get_text_backend()
    if backend is None:
        print("  no backend loaded")
        pause()
        return
    while True:
        forge_header("💬 TEXT & CHAT")
        info = backend.info()
        options = [f"{name}" for name, _ in TEXT_MODES.values()]
        if info["backend"] == "pytorch":
            options += ["Train new model", "Fine-tune", "Show model info", "Back"]
        else:
            options += ["Show model info", "Back"]
        c = ask("Pick a mode:", options,
                subtitle=f"backend: {info['backend']}  ·  vocab: {info.get('vocab', '?')}")
        n_modes = len(TEXT_MODES)
        if c == -1:
            return
        if 1 <= c <= n_modes:
            name, temp = TEXT_MODES[c]
            orig = CFG["temperature"]
            CFG["temperature"] = temp
            thinking_chat_session(title=name)
            CFG["temperature"] = orig
        elif info["backend"] == "pytorch":
            if c == n_modes + 1:
                data = ask_path("Training text?", "data.txt")
                if not (os.path.exists(data) or glob.glob(data)):
                    data = make_sample_text()
                steps = ask_preset()
                if steps:
                    train_text(data, steps, "checkpoints/text")
                    _BACKEND_INSTANCE = None
                pause()
            elif c == n_modes + 2:
                data = ask_path("New data?", "data.txt")
                if not os.path.exists(data):
                    print("  not found")
                    pause()
                    continue
                steps = ask_preset()
                if steps:
                    train_text(data, steps, "checkpoints/text",
                               fine_tune_from="checkpoints/text/best.pt")
                    _BACKEND_INSTANCE = None
                pause()
            elif c == n_modes + 3:
                for k, v in backend.info().items():
                    print(f"  {k}: {v}")
                pause()
            elif c == n_modes + 4:
                return
        else:
            if c == n_modes + 1:
                for k, v in backend.info().items():
                    print(f"  {k}: {v}")
                pause()
            elif c == n_modes + 2:
                return


def audio_flow():
    if not HAS_TORCH:
        print("  audio needs PyTorch engine")
        pause()
        return
    while True:
        forge_header("🎵 AUDIO")
        tts_ok = os.path.exists("checkpoints/tts/best.pt")
        stt_ok = os.path.exists("checkpoints/stt/best.pt")
        n_audio = len(find_files_with_ext([".wav", ".mp3", ".flac", ".ogg"]))
        c = ask("Pick:", [
            "🎙️  Record voice to .wav",
            f"🎤 Live subtitles        {'✓' if stt_ok else '✗'}",
            f"🎤 Live speech → text    {'✓' if stt_ok else '✗'}",
            f"🔊 Live text → speech    {'✓' if tts_ok else '✗'}",
            f"💬 Voice conversation    {'✓' if (stt_ok and tts_ok and os.path.exists('checkpoints/text/best.pt')) else '✗'}",
            "📁 Transcribe audio file",
            "🗣️  Generate speech samples (pyttsx3)",
            "🎙️  Microphone settings",
            "── TRAIN ──",
            "Train TTS", "Train STT",
            "Fine-tune TTS", "Fine-tune STT",
            "Back",
        ], subtitle=f"audio files: {n_audio}")
        if c in (-1, 14):
            return
        if c == 1:
            record_to_wav_session()
        elif c == 2:
            if stt_ok:
                live_subtitles_session("checkpoints/stt")
            else:
                print("  train STT first")
                pause()
        elif c == 3:
            if stt_ok:
                stt_live_session("checkpoints/stt")
            else:
                print("  train STT first")
                pause()
        elif c == 4:
            if tts_ok:
                tts_live_session("checkpoints/tts")
            else:
                print("  train TTS first")
                pause()
        elif c == 5:
            voice_conversation_session()
        elif c == 6:
            if stt_ok:
                stt_file_session("checkpoints/stt")
            else:
                print("  train STT first")
                pause()
        elif c == 7:
            make_sample_audio()
            pause()
        elif c == 8:
            audio_settings_flow()
        elif c == 9:
            continue
        elif c == 10:
            folder = ask_path("Audio folder?", "samples/audio")
            if not os.path.isdir(folder):
                folder = make_sample_audio() or ""
            if folder:
                steps = ask_preset()
                if steps:
                    train_tts(folder, steps, "checkpoints/tts")
            pause()
        elif c == 11:
            folder = ask_path("Audio folder?", "samples/audio")
            if not os.path.isdir(folder):
                folder = make_sample_audio() or ""
            if folder:
                steps = ask_preset()
                if steps:
                    train_stt(folder, steps, "checkpoints/stt")
            pause()
        elif c == 12:
            if not tts_ok:
                print("  train TTS first")
                pause()
                continue
            folder = ask_path("New audio folder?", "samples/audio")
            if not os.path.isdir(folder):
                print("  not found")
                pause()
                continue
            steps = ask_preset()
            if steps:
                train_tts(folder, steps, "checkpoints/tts",
                          fine_tune_from="checkpoints/tts/best.pt")
            pause()
        elif c == 13:
            if not stt_ok:
                print("  train STT first")
                pause()
                continue
            folder = ask_path("New audio folder?", "samples/audio")
            if not os.path.isdir(folder):
                print("  not found")
                pause()
                continue
            steps = ask_preset()
            if steps:
                train_stt(folder, steps, "checkpoints/stt",
                          fine_tune_from="checkpoints/stt/best.pt")
            pause()


def image_flow():
    if not HAS_TORCH:
        print("  image needs PyTorch engine")
        pause()
        return
    while True:
        forge_header("🖼️  IMAGE")
        img_ok = os.path.exists("checkpoints/image/best.pt")
        cap_ok = os.path.exists("checkpoints/caption/best.pt")
        c = ask("Pick:", [
            f"Text → image  {'✓' if img_ok else '✗'}",
            f"Image → text  {'✓' if cap_ok else '✗'}",
            "Train text→image", "Train image→text", "Back",
        ])
        if c in (-1, 5):
            return
        if c == 1:
            if img_ok:
                image_session("checkpoints/image")
            else:
                print("  train first")
                pause()
        elif c == 2:
            if cap_ok:
                caption_session("checkpoints/caption")
            else:
                print("  train first")
                pause()
        elif c == 3:
            folder = ask_path("Image folder?", "samples/images")
            if not os.path.isdir(folder):
                folder = make_sample_images() or ""
            if folder:
                steps = ask_preset()
                if steps:
                    train_image(folder, steps, "checkpoints/image")
            pause()
        elif c == 4:
            folder = ask_path("Image folder?", "samples/images")
            if not os.path.isdir(folder):
                folder = make_sample_images() or ""
            if folder:
                steps = ask_preset()
                if steps:
                    train_caption(folder, steps, "checkpoints/caption")
            pause()


def train_flow():
    global _BACKEND_INSTANCE
    if not HAS_TORCH:
        print("  training needs PyTorch engine")
        pause()
        return
    while True:
        forge_header("🎓 TRAIN")
        c = ask("What kind?", ["Text", "Text → speech", "Speech → text",
                              "Text → image", "Image → text", "Chess (PGN)",
                              "Agent (from trajectories)", "Back"])
        if c in (-1, 8):
            return
        if c == 1:
            data = ask_path("Text file?", "data.txt")
            if not (os.path.exists(data) or glob.glob(data)):
                data = make_sample_text()
            steps = ask_preset()
            if steps:
                train_text(data, steps, "checkpoints/text")
                _BACKEND_INSTANCE = None
            pause()
        elif c == 2:
            folder = ask_path("Audio folder?", "samples/audio")
            if not os.path.isdir(folder):
                folder = make_sample_audio() or ""
            if folder:
                steps = ask_preset()
                if steps:
                    train_tts(folder, steps, "checkpoints/tts")
            pause()
        elif c == 3:
            folder = ask_path("Audio folder?", "samples/audio")
            if not os.path.isdir(folder):
                folder = make_sample_audio() or ""
            if folder:
                steps = ask_preset()
                if steps:
                    train_stt(folder, steps, "checkpoints/stt")
            pause()
        elif c == 4:
            folder = ask_path("Image folder?", "samples/images")
            if not os.path.isdir(folder):
                folder = make_sample_images() or ""
            if folder:
                steps = ask_preset()
                if steps:
                    train_image(folder, steps, "checkpoints/image")
            pause()
        elif c == 5:
            folder = ask_path("Image folder?", "samples/images")
            if not os.path.isdir(folder):
                folder = make_sample_images() or ""
            if folder:
                steps = ask_preset()
                if steps:
                    train_caption(folder, steps, "checkpoints/caption")
            pause()
        elif c == 6:
            pgn = ask_path("PGN file or folder?", "games.pgn")
            if not (os.path.exists(pgn) or glob.glob(pgn) or glob.glob(os.path.join(pgn, "*.pgn"))):
                print(f"  ⚠ not found: {pgn}")
                pause()
                continue
            steps = ask_preset()
            if steps:
                train_chess([pgn], steps, "checkpoints/chess")
            pause()
        elif c == 7:
            trajs = load_trajectories()
            if len(trajs) < 3:
                print(f"  only {len(trajs)} trajectories — need 3+")
                print("  collect some: Agent → Collect trajectories")
                pause()
                continue
            steps = ask_preset()
            if steps:
                train_agent_trajectories(trajs, steps, "checkpoints/agent")
            pause()


def settings_flow():
    while True:
        forge_header("⚙️  SETTINGS")
        print(f"  backend         : {CFG['backend']}")
        print(f"  temperature     : {CFG['temperature']}")
        print(f"  top_k           : {CFG['top_k']}")
        print(f"  max_tokens      : {CFG['max_new_tokens']}")
        print(f"  memory_turns    : {CFG['memory_turns']}")
        print(f"  thinking_style  : {CFG['thinking_style']}")
        print(f"  learning_think  : {CFG['learning_think']}")
        print(f"  persona         : {CFG['persona'] or '(none)'}")
        print(f"  seed            : {CFG['seed']}")
        print(f"  device          : {CFG['device']}")
        print(f"  batch_size      : {CFG['batch_size']}")
        print(f"  learning_rate   : {CFG['learning_rate']}")
        print(f"  block_size      : {CFG['block_size']}")
        print(f"  tts_rate        : {CFG['tts_rate']}")
        print(f"  record_folder   : {CFG['record_folder']}")
        print(f"  npz_path        : {CFG['npz_path']}")
        print(f"  gguf_path       : {CFG['gguf_path']}")
        print(f"  chess_max_moves : {CFG['chess_max_moves']}")
        print(f"  agent_max_steps : {CFG['agent_max_steps']}")
        print(f"  agent_temp      : {CFG['agent_temperature']}")
        print(f"  agent_workspace : {CFG['agent_workspace']}")
        c = ask("Change:", [
            "Temperature", "Top-K", "Max tokens", "Memory turns",
            "Thinking style", "Use learned Think: lines",
            "Persona", "Banned words", "Seed",
            "Device", "Batch size", "Learning rate", "Block size",
            "TTS rate", "Record folder",
            "NPZ path", "GGUF path",
            "Chess max moves",
            "Agent max steps",
            "Agent temperature",
            "Agent workspace",
            "Reset to defaults", "Back",
        ])
        if c in (-1, 23):
            return
        if c == 1:
            CFG["temperature"] = ask_number("Temperature?", CFG["temperature"], 0.05, 2.0)
        elif c == 2:
            CFG["top_k"] = ask_number("Top-K?", CFG["top_k"], 0, 500, int)
        elif c == 3:
            CFG["max_new_tokens"] = ask_number("Max tokens?", CFG["max_new_tokens"], 10, 2000, int)
        elif c == 4:
            CFG["memory_turns"] = ask_number("Memory turns?", CFG["memory_turns"], 0, 50, int)
        elif c == 5:
            o = ask("Thinking style:", ["off", "brief", "verbose"])
            if o in (1, 2, 3):
                CFG["thinking_style"] = ["off", "brief", "verbose"][o - 1]
        elif c == 6:
            CFG["learning_think"] = not CFG["learning_think"]
            print(f"  learning_think = {CFG['learning_think']}")
        elif c == 7:
            CFG["persona"] = ask_text("Persona", CFG["persona"])
        elif c == 8:
            words = ask_text("Banned words (comma-separated)", ",".join(CFG["banned_words"]))
            CFG["banned_words"] = [w.strip() for w in words.split(",") if w.strip()]
        elif c == 9:
            CFG["seed"] = ask_number("Seed (-1 = random)", CFG["seed"], -1, 999999, int)
        elif c == 10:
            d = ask("Device:", ["auto", "cpu", "cuda"])
            if d in (1, 2, 3):
                CFG["device"] = ["auto", "cpu", "cuda"][d - 1]
        elif c == 11:
            CFG["batch_size"] = ask_number("Batch size?", CFG["batch_size"], 1, 128, int)
        elif c == 12:
            CFG["learning_rate"] = ask_number("Learning rate?", CFG["learning_rate"], 1e-6, 1e-2)
        elif c == 13:
            CFG["block_size"] = ask_number("Block size?", CFG["block_size"], 16, 1024, int)
        elif c == 14:
            CFG["tts_rate"] = ask_number("TTS rate (wpm)?", CFG["tts_rate"], 100, 250, int)
        elif c == 15:
            CFG["record_folder"] = ask_text("Record folder?", CFG["record_folder"])
        elif c == 16:
            CFG["npz_path"] = ask_text("NPZ path?", CFG["npz_path"])
        elif c == 17:
            CFG["gguf_path"] = ask_text("GGUF path?", CFG["gguf_path"])
        elif c == 18:
            CFG["chess_max_moves"] = ask_number("Chess max moves?", CFG["chess_max_moves"], 10, 1000, int)
        elif c == 19:
            CFG["agent_max_steps"] = ask_number("Agent max steps?", CFG["agent_max_steps"], 1, 100, int)
        elif c == 20:
            CFG["agent_temperature"] = ask_number("Agent temperature?", CFG["agent_temperature"], 0.0, 1.5)
        elif c == 21:
            CFG["agent_workspace"] = ask_text("Agent workspace?", CFG["agent_workspace"])
        elif c == 22:
            for k, v in DEFAULTS.items():
                CFG[k] = v
            CFG["backend"] = ENGINE
        save_cfg()
        print("  saved!")


def help_flow():
    while True:
        forge_header("❓ HELP")
        c = ask("Topic:", ["What is Forge?", "What engines?",
                          "How do I record voice?",
                          "How does chess training work?",
                          "How does agent work?",
                          "How does live subtitles work?",
                          "What data do I need?", "Troubleshooting", "Back"])
        if c in (-1, 9):
            return
        if c == 1:
            print("\n  FORGE is a local AI workshop.")
            print("  Trains: text, audio, image, chess, AGENT.")
            print(f"  Settings: {SETTINGS_FILE}")
            print(f"  Models:   checkpoints/")
        elif c == 2:
            print("\n  ENGINES:")
            print("  · PyTorch — full features")
            print("  · NumPy   — chat only")
            print("  · Llama   — chat with GGUF LLM")
        elif c == 3:
            print("\n  🎙️  RECORD VOICE:")
            print("  Audio → 1) Record voice to .wav")
            print(f"  Files: {CFG['record_folder']}/")
        elif c == 4:
            print("\n  ♟️  CHESS TRAINING:")
            print("  Train → 6) Chess (PGN)")
            print("  Needs: pip install --upgrade python-chess")
        elif c == 5:
            print("\n  🤖  AGENT (NOT a chatbot):")
            print("  · An agent takes a task, uses tools, gets it done.")
            print("  · Tools: ls, read, write, append, mkdir, rm, search, run, done")
            print("  · Agent menu (main → 🤖 Agent):")
            print("      1) Run task with current backend (no training needed)")
            print("      2) Run task with TRAINED agent")
            print("      3) Collect trajectories (auto, saves successful runs)")
            print("      4) Train agent on trajectories")
            print("      5) Fine-tune agent")
            print("  · Training learns the pattern: task → tool calls → done")
            print("  · Workspace is sandboxed to:", CFG["agent_workspace"])
        elif c == 6:
            print("\n  LIVE SUBTITLES: rolling window + stability filter")
        elif c == 7:
            print("\n  TEXT:    User:/Think:/Bot: lines, 100KB+")
            print("  AUDIO:   .wav + .txt sidecar, 20+ files")
            print("  IMAGES:  .png/.jpg + .txt, 20+ files")
            print("  CHESS:   .pgn games")
            print("  AGENT:   trajectories (auto-collected)")
        elif c == 8:
            print("\n  'no backend'          → train a text model first")
            print("  'chess.pgn' missing   → pip install --upgrade python-chess")
            print("  'agent: unparseable'  → backend is weak; try Llama engine")
        pause()


def whats_new_flow():
    forge_header(f"🆕  WHAT'S NEW  (FORGE v{VERSION})")
    print(f"""
  v{VERSION} — AGENT (not a chatbot)

  NEW:
    🤖 Agent menu — plan → act → observe → done
    🔧 9 sandboxed tools: ls, read, write, append, mkdir, rm, search, run, done
    🎯 Runs tasks with your current backend (no training needed)
    📝 Collects trajectories automatically (only keeps successful runs)
    🧠 Trains a dedicated agent LM on those trajectories
    ⚡ Fine-tuning for agent model too

  HOW IT WORKS:
    1. Agent → Run task with current backend
       → tries tasks, shows every tool call
    2. Agent → Collect trajectories
       → give it N tasks, keeps the successful runs
    3. Agent → Train agent on trajectories
       → learns the pattern task→tool→done
    4. Agent → Run task with TRAINED agent
       → uses your trained model, no backend needed

  KEPT:
    chess training, audio, image, chat, live subtitles
""")
    pause()


# ═══════════════════════════════════════════════════════════════════════════
# ENGINE SWITCH
# ═══════════════════════════════════════════════════════════════════════════
def backend_selector():
    global _BACKEND_INSTANCE
    clear()
    print(FORGE_BANNER)
    print()
    t_ok = "✓" if HAS_TORCH else "✗ not installed this session"
    n_ok = "✓" if HAS_NUMPY else "✗"
    l_ok = "✓" if _has("llama_cpp") else "✗ not installed"
    print(f"  Current engine: {CFG['backend']}\n")
    c = ask("Switch to:", [
        f"PyTorch  — full features    [{t_ok}]",
        f"NumPy    — chat only        [{n_ok}]",
        f"Llama    — chat with LLM    [{l_ok}]",
    ])
    if c == -1:
        return
    new = ["pytorch", "numpy", "llama"][c - 1]
    if new == CFG["backend"]:
        print(f"  already on {new}")
        pause()
        return
    CFG["backend"] = new
    save_cfg()
    _BACKEND_INSTANCE = None
    print(f"\n  engine set to '{new}'")
    print(f"  For a clean switch, restart: python forge.py")
    backend = get_text_backend()
    if backend is not None:
        print(f"  ✓ {new} loaded without restart")
    else:
        print(f"  ⚠ restart required to load '{new}' properly")
    pause()


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
def main():
    clear()
    print(FORGE_BANNER)
    print()
    print(f"  engine:   {ENGINE}")
    print(f"  settings: {SETTINGS_FILE}")
    print(f"  torch:    {'✓' if HAS_TORCH else '✗'}   numpy: {'✓' if HAS_NUMPY else '✗'}")
    if ENGINE == "pytorch":
        print(f"  chess:    {'✓' if CHESS_LIB is not None else '✗ (pip install --upgrade python-chess)'}")
    print()
    pause()

    backend = get_text_backend()

    while True:
        clear()
        print(FORGE_BANNER)
        print()
        info = backend.info() if backend else {"backend": ENGINE, "params": -1}
        dev = "GPU" if (HAS_TORCH and torch.cuda.is_available()) else "CPU"
        print(f"  engine: {ENGINE}  ·  device: {dev}  ·  models: {len(all_models())}\n")

        if HAS_TORCH:
            c = ask("What do you want to do?", [
                "💬  Text & Chat",
                "🎵  Audio",
                "🖼️   Image",
                "♟️   Chess",
                "🤖  Agent (autonomous tasks)",
                "🎓  Train a model",
                "🌐  Start server",
                "📁  My models",
                "⚙️   Settings",
                "🔄  Switch engine (restart needed)",
                "❓  Help",
                "🆕  What's new",
                "🚪  Quit",
            ])
            if c in (-1, 13):
                print("\n  bye!\n")
                return
            try:
                if c == 1:
                    text_flow()
                elif c == 2:
                    audio_flow()
                elif c == 3:
                    image_flow()
                elif c == 4:
                    chess_flow()
                elif c == 5:
                    agent_flow()
                elif c == 6:
                    train_flow()
                elif c == 7:
                    server_flow()
                elif c == 8:
                    forge_header("📁 MY MODELS")
                    m = ask("Action:", ["List", "Details", "Delete", "Backup", "Reset", "Back"])
                    if m == 1:
                        cmd_list_models()
                    elif m == 2:
                        cmd_model_details()
                    elif m == 3:
                        cmd_delete_model()
                    elif m == 4:
                        cmd_backup()
                    elif m == 5:
                        cmd_reset()
                    if m != -1:
                        pause()
                elif c == 9:
                    settings_flow()
                elif c == 10:
                    backend_selector()
                    backend = get_text_backend()
                elif c == 11:
                    help_flow()
                elif c == 12:
                    whats_new_flow()
            except KeyboardInterrupt:
                print("\n  (cancelled)")
                pause()
            except Exception as e:
                print(f"\n  [!] {e}")
                pause()
        else:
            c = ask("What do you want to do?", [
                "💬  Chat",
                "🌐  Start server",
                "⚙️   Settings",
                "🔄  Switch engine (restart needed)",
                "❓  Help",
                "🆕  What's new",
                "🚪  Quit",
            ])
            if c in (-1, 7):
                print("\n  bye!\n")
                return
            try:
                if c == 1:
                    thinking_chat_session()
                elif c == 2:
                    server_flow()
                elif c == 3:
                    settings_flow()
                elif c == 4:
                    backend_selector()
                    backend = get_text_backend()
                elif c == 5:
                    help_flow()
                elif c == 6:
                    whats_new_flow()
            except KeyboardInterrupt:
                print("\n  (cancelled)")
                pause()
            except Exception as e:
                print(f"\n  [!] {e}")
                pause()


if __name__ == "__main__":
    main()