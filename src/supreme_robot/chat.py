"""Interactive chat with the model in the terminal.

    supreme-robot-chat                 # newest checkpoint of the default run
    supreme-robot-chat --run-name 1234
    python -m supreme_robot.chat --mode complete

Modes:

  chat      for a base (pre-trained only) GPT: a plain transcript it continues

                <system prompt>

                User: hi
                Assistant: <the model writes here, until it starts a new "User:" line>

  conversation
            for a model fine-tuned on conversations (supreme_robot.finetune
            with ultrachat, smoltalk, ...): the whole conversation in the
            chat format it was trained on (see instruct_data). The default
            for such checkpoints.
  instruct  for a model fine-tuned on instructions (alpaca, ...): each
            message is one instruction in the Alpaca prompt format it was
            trained on, without earlier turns. The default for such checkpoints.
  complete  the model continues your text

Type /help in the chat for the commands.
"""

import argparse
import itertools
import os
import shutil
import sys
import threading
import time

import torch

from .checkpoints import find_latest_checkpoint
from .config import CHECKPOINT_ROOT, WEIGHTS_PATH, default_run_name
from .device import get_device
from .generate import load_weights_file, stream_tokens
from .gpt_model import SupremeGPTModel
from .instruct_data import CHAT_STOPS, END_OF_TEXT, encode_conversations, format_example
from .streaming_data_loader import get_tokenizer

# System prompt of the chat mode when none is given; the conversation mode
# has none by default (models fine-tuned on conversations without one, e.g.
# UltraChat, never saw one)
DEFAULT_SYSTEM = ("The following is a conversation between a curious user and "
                  "a helpful, friendly AI assistant.")
MODES = ("chat", "conversation", "instruct", "complete")
# Default mode for a checkpoint's prompt format (from supreme_robot.finetune)
MODE_FOR_FORMAT = {"alpaca": "instruct", "chat": "conversation"}
STOPS = {
    "chat": ("\nUser:", "\nAssistant:", "\n\n\n"),
    # These should end with <|endoftext|>; the stops catch them starting
    # a new prompt or turn
    "conversation": CHAT_STOPS,
    "instruct": ("\n### Instruction", "\n### Input", "\n### Response"),
    "complete": (),
}


# ── prompt format and model loading (shared with the REST API) ──────────────

def build_prompt_ids(messages, mode, tokenizer, budget):
    """(token ids, number of dropped messages) of the prompt for a list of
    {role, content} messages (roles system, user, assistant; the last one is
    the user's) in the format of mode ("chat", "conversation" or "instruct").
    Drops the oldest user/assistant messages until the prompt fits into
    budget tokens; system messages are kept."""
    if mode == "instruct":
        # Alpaca: only the last message, as one instruction
        prompt, _ = format_example({"instruction": messages[-1]["content"].strip(), "output": ""})
        return tokenizer.encode_ordinary(prompt)[-budget:], 0

    system = [m for m in messages if m["role"] == "system"]
    turns = [m for m in messages if m["role"] != "system"]
    dropped = 0
    while True:
        if mode == "conversation":
            ids, _ = encode_conversations([system + turns], tokenizer,
                                          add_generation_prompt=True)[0]
        else:
            text = "".join(m["content"].strip() + "\n\n" for m in system)
            for m in turns:
                speaker = "User" if m["role"] == "user" else "Assistant"
                text += f"{speaker}: {m['content']}\n"
            text += "Assistant:"
            ids = tokenizer.encode_ordinary(text)
        if len(ids) <= budget or len(turns) <= 1:
            return ids[-budget:], dropped
        # Drop the oldest message, and the answer to it, so the prompt
        # still starts with a user message
        turns.pop(0)
        dropped += 1
        if len(turns) > 1 and turns[0]["role"] == "assistant":
            turns.pop(0)
            dropped += 1


def load_chat_model(checkpoint_dir):
    """(model on the device in eval mode, model config, checkpoint meta,
    weights file): the newest checkpoint in checkpoint_dir, else the
    pretrained GPT-2 weights."""
    source = find_latest_checkpoint(checkpoint_dir) or WEIGHTS_PATH
    # load_weights_file prints which file it loads
    state_dict, model_config, meta = load_weights_file(source)
    model = SupremeGPTModel(model_config)
    model.load_state_dict(state_dict, strict=True)
    model.to(get_device()).eval()
    return model, model_config, meta, source


def safe_prefix(text, stops):
    """The part of text that can be shown already: without an unfinished UTF-8
    character at the end, nor an end that might grow into a stop sequence."""
    text = text.rstrip("�")
    for stop in stops:
        for n in range(len(stop) - 1, 0, -1):
            if text.endswith(stop[:n]):
                text = text[:-n]
                break
    return text


# ── terminal styling ─────────────────────────────────────────────────────────

class Style:
    """ANSI colors, or nothing when output is not a terminal (or NO_COLOR)."""

    def __init__(self, enabled):
        if enabled and os.name == "nt":
            os.system("")  # turns on ANSI escape codes in the Windows console
        codes = {"bold": "1", "dim": "2", "italic": "3", "red": "31", "green": "32",
                 "yellow": "33", "blue": "34", "magenta": "35", "cyan": "36",
                 "orange": "38;5;208", "gray": "90"}
        for name, code in codes.items():
            setattr(self, name, f"\033[{code}m" if enabled else "")
        self.reset = "\033[0m" if enabled else ""
        self.clear_line = "\r\033[K" if enabled else "\r"
        self.enabled = enabled

    def __call__(self, text, *names):
        return "".join(getattr(self, n) for n in names) + text + self.reset


class Spinner:
    """Animated "Thinking…" line until stop() is called (or the first token)."""

    FRAMES = "·✢✳✶✻✽✻✶✳✢"

    def __init__(self, style, label="Thinking"):
        self.style, self.label = style, label
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if not self.style.enabled:
            return self
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        started = time.perf_counter()
        for frame in itertools.cycle(self.FRAMES):
            if self._stop.is_set():
                break
            elapsed = time.perf_counter() - started
            sys.stdout.write(self.style.clear_line
                             + self.style(f"{frame} {self.label}… ", "orange")
                             + self.style(f"({elapsed:.0f}s · ctrl+c to interrupt)", "gray"))
            sys.stdout.flush()
            self._stop.wait(0.1)

    def stop(self):
        if self._thread is not None and not self._stop.is_set():
            self._stop.set()
            self._thread.join()
            sys.stdout.write(self.style.clear_line)
            sys.stdout.flush()


# ── session ──────────────────────────────────────────────────────────────────

class ChatSession:
    def __init__(self, model, model_config, tokenizer, args, style, source):
        self.model, self.model_config, self.tokenizer = model, model_config, tokenizer
        self.style, self.source = style, source
        self.mode = args.mode
        self.system = args.system
        self.temperature = args.temperature
        self.top_k = args.top_k
        self.max_new_tokens = args.max_new_tokens
        self.turns = []  # [(user text, assistant text)]

    # ── prompt building ──

    @property
    def context_length(self):
        return self.model_config["context_length"]

    def build_prompt(self, user_text):
        """Token ids of the transcript plus the new message. Drops the oldest
        turns until there is room for max_new_tokens."""
        if self.mode == "complete":
            ids = self.tokenizer.encode(user_text, allowed_special={"<|endoftext|>"})
            return ids[-self.prompt_budget():]
        if self.mode == "instruct":
            prompt, _ = format_example({"instruction": user_text.strip(), "output": ""})
            return self.tokenizer.encode_ordinary(prompt)[-self.prompt_budget():]

        system = self.effective_system().strip()
        messages = [{"role": "system", "content": system}] if system else []
        for user, assistant in self.turns:
            messages += [{"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}]
        messages.append({"role": "user", "content": user_text})
        ids, dropped = build_prompt_ids(messages, self.mode, self.tokenizer, self.prompt_budget())
        if dropped:
            self.note(f"(context full: oldest {dropped // 2} turn(s) no longer seen by the model)")
        return ids

    def prompt_budget(self):
        return max(1, self.context_length - self.max_new_tokens)

    def effective_system(self):
        """The system prompt in use: the one set, else the mode's default."""
        if self.system is not None:
            return self.system
        return DEFAULT_SYSTEM if self.mode == "chat" else ""

    # ── generation ──

    def respond(self, user_text):
        """Stream the model's answer to stdout and return it."""
        st = self.style
        ids = self.build_prompt(user_text)
        idx = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
        stops = STOPS[self.mode]
        bullet = self.mode != "complete"  # answer shown as a ⏺ item

        spinner = Spinner(st).start()
        generated, emitted = [], ""
        interrupted = False
        first_token_at = None
        started = time.perf_counter()

        def show(text):
            nonlocal emitted
            if not emitted:
                spinner.stop()
                sys.stdout.write(st("⏺ ", "orange") if bullet else "")
            # Indent continuation lines under the bullet
            sys.stdout.write(text.replace("\n", "\n  ") if bullet else text)
            sys.stdout.flush()
            emitted += text

        try:
            for token in stream_tokens(self.model, idx, self.max_new_tokens, self.context_length,
                                       top_k=self.top_k, temperature=self.temperature):
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                if token == END_OF_TEXT:
                    break
                generated.append(token)
                text = self.tokenizer.decode(generated)
                if bullet:
                    text = text.lstrip()

                cut = min((text.find(s) for s in stops if s in text), default=-1)
                if cut >= 0:
                    show(text[:cut].rstrip()[len(emitted):])
                    break
                safe = safe_prefix(text, stops)
                if len(safe) > len(emitted):
                    show(safe[len(emitted):])
            else:
                # Ran out of tokens: show what was held back
                text = self.tokenizer.decode(generated)
                text = text.lstrip() if bullet else text
                if len(text) > len(emitted):
                    show(text[len(emitted):])
        except KeyboardInterrupt:
            interrupted = True
        finally:
            spinner.stop()

        if not emitted:
            sys.stdout.write(st("⏺ ", "orange") + st("(no output)", "gray", "italic"))
        print()
        elapsed = time.perf_counter() - started
        stats = f"{len(generated)} tokens · {elapsed:.1f}s"
        if first_token_at and len(generated) > 1:
            rate = (len(generated) - 1) / max(time.perf_counter() - first_token_at, 1e-9)
            stats += f" · {rate:.1f} tok/s"
        if interrupted:
            stats = "interrupted · " + stats
        print(st(f"  ⎿  {stats}", "gray"))
        return emitted.strip()

    # ── slash commands ──

    def command(self, line):
        """Run a /command. Returns False when the chat should end."""
        name, _, arg = line[1:].partition(" ")
        name, arg = name.lower(), arg.strip()
        st = self.style

        if name in ("exit", "quit", "q"):
            return False
        if name == "help":
            self.print_help()
        elif name in ("clear", "reset", "new"):
            self.turns.clear()
            self.note("Conversation cleared.")
        elif name == "mode":
            if arg not in MODES:
                self.note(f"mode is {self.mode}; use /mode " + "|".join(MODES))
            else:
                self.mode = arg
                self.note(f"mode set to {arg}")
        elif name in ("temp", "temperature"):
            self._set("temperature", arg, float, lambda v: v >= 0)
        elif name in ("topk", "top_k", "top-k"):
            if arg.lower() in ("0", "none", "off"):
                self.top_k = None
                self.note("top_k off (sampling from all tokens)")
            else:
                self._set("top_k", arg, int,
                          lambda v: 0 < v <= self.model_config["vocab_size"])
        elif name in ("max", "max_tokens", "tokens"):
            self._set("max_new_tokens", arg, int, lambda v: 0 < v < self.context_length)
        elif name == "system":
            if arg.lower() == "none":
                self.system = ""
                self.note("System prompt removed.")
            elif arg:
                self.system = arg
                self.note("System prompt set.")
            else:
                self.note(f"System prompt: {self.effective_system() or '(none)'}\n"
                          "     /system <text> sets it, /system none removes it")
        elif name == "history":
            self.print_history()
        elif name == "retry":
            if self.mode == "complete" or not self.turns:
                self.note("Nothing to retry.")
            else:
                user, _ = self.turns.pop()
                print(st("> ", "gray") + st(user.replace("\n", "\n  "), "dim"))
                self.turns.append((user, self.respond(user)))
        elif name in ("settings", "status", "config"):
            self.print_settings()
        else:
            self.note(f"Unknown command /{name}. Type /help for the list.", "red")
        return True

    def _set(self, attr, arg, cast, valid):
        try:
            value = cast(arg)
            if not valid(value):
                raise ValueError
        except ValueError:
            self.note(f"{attr} is {getattr(self, attr)}; give a valid value, e.g. /{attr} …")
            return
        setattr(self, attr, value)
        self.note(f"{attr} set to {value}")

    # ── output helpers ──

    def note(self, text, color="gray"):
        print(self.style(f"  ⎿  {text}", color))

    def print_banner(self):
        st = self.style
        cfg = self.model_config
        params = sum(p.numel() for p in self.model.parameters())
        model_desc = (
            f"model:   {params / 1e6:.0f}M params · {cfg['n_layers']} layers · "
            f"{cfg['context_length']} ctx"
        )
        if cfg.get("pos_encoding") == "rope_nope":
            ge = cfg.get("global_every", 4)
            sw = cfg.get("sliding_window")
            ratio = f"{ge - 1}:1" if ge > 1 else "global"
            win = f", window {sw}" if sw else ""
            model_desc += f" · RoPE/NoPE {ratio}{win}"
        width = min(shutil.get_terminal_size((80, 20)).columns - 2, max(70, len(model_desc) + 2))
        lines = [
            (st("✻ ", "orange") + st("Welcome to Supreme Robot chat!", "bold"),
             len("✻ Welcome to Supreme Robot chat!")),
            ("", 0),
            *[(st(t, "gray"), len(t)) for t in (
                "/help for help, /exit to quit",
                "",
                model_desc,
                f"weights: {_shorten(str(self.source), width - 13)}",
                f"device:  {next(self.model.parameters()).device}",
            )],
        ]
        print(st("╭" + "─" * width + "╮", "orange"))
        for text, length in lines:
            print(st("│", "orange") + " " + text + " " * max(0, width - 1 - length) + st("│", "orange"))
        print(st("╰" + "─" * width + "╯", "orange"))
        print()
        if self.mode == "instruct":
            print(st(" Instruction-tuned model: each message is answered on its own, "
                     "without the\n earlier turns.", "gray"))
        elif self.mode == "conversation":
            print(st(" Chat-tuned model: it sees the whole conversation (as far as it "
                     "fits into\n its context). /clear starts a new one.", "gray"))
        else:
            print(st(" Tips: this is a small base model, so expect it to ramble. "
                     "Try /mode complete\n to let it continue your text instead of chatting.", "gray"))
        print()

    def print_help(self):
        st = self.style
        rows = [
            ("/help", "show this help"),
            ("/clear", "start a new conversation"),
            ("/retry", "sample the last answer again"),
            ("/mode <mode>", "chat (base model), conversation (chat-tuned), "
                             "instruct (instruction-tuned), complete (continue text)"),
            ("/temp <t>", "sampling temperature (0 = greedy)"),
            ("/topk <k>|off", "sample only from the k most likely tokens"),
            ("/max <n>", "max new tokens per answer"),
            ("/system [text|none]", "show or set the system prompt"),
            ("/history", "show the conversation so far"),
            ("/settings", "show the current settings"),
            ("/exit", "quit (or ctrl+d / ctrl+c twice)"),
            ("line ending in \\", "continue the message on the next line"),
            ("ctrl+c while writing", "interrupt the answer"),
        ]
        for cmd, desc in rows:
            print("  " + st(f"{cmd:<30}", "cyan") + st(desc, "gray"))

    def print_settings(self):
        st = self.style
        for key, value in [("mode", self.mode), ("temperature", self.temperature),
                           ("top_k", self.top_k if self.top_k is not None else "off"),
                           ("max_new_tokens", self.max_new_tokens),
                           ("turns", len(self.turns)),
                           ("system", self.effective_system() or "(none)")]:
            print("  " + st(f"{key:<16}", "cyan") + str(value))

    def print_history(self):
        st = self.style
        if not self.turns:
            self.note("No messages yet.")
        for user, assistant in self.turns:
            print(st("> ", "gray") + user.replace("\n", "\n  "))
            print(st("⏺ ", "orange") + assistant.replace("\n", "\n  "))
            print()

    # ── main loop ──

    def run(self):
        self.print_banner()
        last_interrupt = 0.0
        while True:
            try:
                line = self.read_input()
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print()
                if time.monotonic() - last_interrupt < 2:
                    break
                last_interrupt = time.monotonic()
                self.note("Press ctrl+c again to exit")
                continue

            if not line.strip():
                continue
            if line.startswith("/"):
                if not self.command(line.strip()):
                    break
                print()
                continue

            answer = self.respond(line)
            if self.mode != "complete":
                self.turns.append((line.strip(), answer))
            print()
        print(self.style("Goodbye!", "gray"))

    def read_input(self):
        """One message; a line ending in a backslash continues on the next."""
        st = self.style
        width = min(shutil.get_terminal_size((80, 20)).columns, 100)
        print(st("─" * width, "gray"))
        lines = []
        prompt = st("> ", "bold")
        while True:
            line = input(prompt)
            if line.endswith("\\"):
                lines.append(line[:-1])
                prompt = st("… ", "gray")
                continue
            lines.append(line)
            return "\n".join(lines).lstrip("﻿")  # BOM from piped input on Windows


def _shorten(text, width):
    return text if len(text) <= width else "…" + text[-(width - 1):]


def _setup_readline():
    """Input history and tab completion of / commands, where readline exists
    (not on plain Windows Python)."""
    if sys.platform == "win32":
        return
    try:
        import readline
    except ImportError:
        return
    commands = ["/help", "/clear", "/retry", "/mode", "/temp", "/topk", "/max",
                "/system", "/history", "/settings", "/exit"]

    def complete(text, state):
        matches = [c for c in commands if c.startswith(text)]
        return matches[state] if state < len(matches) else None

    readline.set_completer(complete)
    readline.set_completer_delims(" ")
    readline.parse_and_bind("tab: complete")


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="supreme-robot-chat",
        description="Chat with a trained model in the terminal.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--run-name", default=default_run_name(),
                   help="use the newest checkpoint of this run (under CHECKPOINT_ROOT); "
                        "falls back to the pretrained GPT-2 weights")
    p.add_argument("--checkpoint-dir", default=None,
                   help="folder with checkpoint_v*.pth files; overrides --run-name")
    p.add_argument("--mode", choices=MODES, default=None,
                   help="default: from the checkpoint, conversation or instruct for "
                        "fine-tuned models, else chat")
    p.add_argument("--system", default=None,
                   help="system prompt in chat and conversation mode; default: "
                        f"none in conversation mode, in chat mode {DEFAULT_SYSTEM!r}")
    p.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-color", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    style = Style(not args.no_color and sys.stdout.isatty() and "NO_COLOR" not in os.environ)
    if args.seed is not None:
        torch.manual_seed(args.seed)

    checkpoint_dir = args.checkpoint_dir or CHECKPOINT_ROOT / args.run_name
    print(style("Loading model…", "gray"))
    model, model_config, meta, source = load_chat_model(checkpoint_dir)
    if args.mode is None:
        args.mode = MODE_FOR_FORMAT.get(meta.get("prompt_format", ""), "chat")

    args.max_new_tokens = min(args.max_new_tokens, model_config["context_length"] - 1)
    _setup_readline()
    session = ChatSession(model, model_config, get_tokenizer(), args, style, source)
    session.run()


if __name__ == "__main__":
    main()
