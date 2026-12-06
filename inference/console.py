# Modified from the original FlashVSR+ (2026): sectioned console report, live progress bar,
#   stage timing summary.
from __future__ import annotations

import os
import sys
from pathlib import Path

from .config import InferenceConfig


_BANNER = """
███████╗██╗      █████╗ ███████╗██╗  ██╗██╗   ██╗███████╗██████╗      ██╗
██╔════╝██║     ██╔══██╗██╔════╝██║  ██║██║   ██║██╔════╝██╔══██╗     ██║
█████╗  ██║     ███████║███████╗███████║██║   ██║███████╗██████╔╝  ████████╗
██╔══╝  ██║     ██╔══██║╚════██║██╔══██║╚██╗ ██╔╝╚════██║██╔══██╗  ╚══██╔══╝
██║     ███████╗██║  ██║███████║██║  ██║ ╚████╔╝ ███████║██║  ██║     ██║
╚═╝     ╚══════╝╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝  ╚═══╝  ╚══════╝╚═╝  ╚═╝     ╚═╝
""".strip("\n")


def _supports_color() -> bool:
    return sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _paint(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _supports_color() else text


def _path_label(value: str | None) -> str:
    if not value:
        return "Not specified"
    path = Path(value)
    parts = path.parts
    if len(parts) <= 4:
        return str(path)
    return str(Path("…", *parts[-3:]))


def print_banner() -> None:
    gradient = ("1;36", "1;36", "1;34", "1;34", "1;35", "1;35")
    for line, color in zip(_BANNER.splitlines(), gradient):
        print(_paint(line, color))
    print(_paint("                 STRUCTURED VIDEO SUPER-RESOLUTION", "1;37"))
    print()


def print_configuration(config: InferenceConfig, args) -> None:
    mode = f"STREAM · {config.streaming.chunk_latents}-latent chunks"
    attention = config.attention_config()
    decoder = "Tiny Decoder" if config.decoder.kind == "tiny" else "VAE Decoder"
    sliding_range = (
        config.sliding_local_range
        if config.sliding_spatial_mode == "local"
        else config.sparse_local_range
    )
    rows = (
        ("Mode", mode),
        ("Attention", f"{attention.backend} / {attention.kernel}"),
        (
            "Sparse Top-k",
            str(config.sparse_topk or config.sparse_topk_ratio)
            if config.is_sparse
            else "Disabled",
        ),
        ("Local Range", str(config.sparse_local_range or "Disabled")),
        (
            "Hybrid Sliding",
            (
                "range "
                f"{sliding_range} / "
                f"spatial {config.sliding_spatial_mode} / "
                f"temporal {config.sliding_temporal_mode} / "
                f"cache {config.sliding_cache_temporal_windows} window(s) / "
                f"{config.sliding_temporal_block_size} temporal windows"
                if config.is_hybrid_sliding
                else "Disabled"
            ),
        ),
        ("KV Time Groups", str(int(config.sparse_kv_ratio))),
        (
            "KV Cache Policy",
            config.stream_cache_offload_mode,
        ),
        ("Decoder", decoder),
        (
            "Tiny Temporal Mode",
            (
                (f"{config.decoder.tiny_decoder_parallel_mode} · adaptive"
                 if config.decoder.tiny_decoder_parallel_mode == "auto"
                 else config.decoder.tiny_decoder_parallel_mode)
                + (
                    " · channels-last"
                    if config.decoder.tiny_decoder_channels_last
                    else " · contiguous"
                )
            )
            if config.decoder.kind == "tiny"
            else "N/A",
        ),
        ("Temporal Compression", f"{config.temporal_compression}×"),
        (
            "Color Correction",
            (
                f"Wavelet · {config.color_correction.levels} levels"
                if config.color_correction.enabled
                else "Disabled"
            ),
        ),
        (
            "Temporal Merge",
            config.temporal_merge if config.temporal_compression < 4 else "N/A",
        ),
        ("Precision / Device", f"{config.dtype} / {config.device}"),
        ("Output Size", f"{args.width or 'Original'} × {args.height or 'Original'}"),
        ("Maximum Frames", str(args.max_frames or "All")),
        ("Steps / Seed", f"{config.num_inference_steps} / {config.seed}"),
        ("Sigma Shift", str(config.sigma_shift)),
    )
    print(_paint("┌─ Runtime Configuration", "1;35"))
    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        print(f"│  {label:<{width}}  {_paint(value, '1;37')}")
    print(_paint("└────────────────────────────────────────────────────", "2;35"))
    print()

    components = (
        ("DiT Model", args.dit),
        ("LQ Projection", args.lq_projection),
        ("Text Context", args.context),
        (
            "Tiny Decoder" if config.decoder.kind == "tiny" else "VAE Decoder",
            args.tiny_decoder if config.decoder.kind == "tiny" else args.vae,
        ),
    )
    print(_paint("Model Components", "1;35"))
    for name, path in components:
        print(f"  {_paint('◆', '36')} {name:<16} {_path_label(path)}")
    print()


def print_stage(message: str, *, done: bool = False) -> None:
    marker = _paint("✓", "1;32") if done else _paint("●", "1;36")
    print(f"{marker} {message}", flush=True)


# ---------------------------------------------------------------------------
# Sectioned console used by run_stream: header, labelled rows, a live progress
# bar and a stage-time chart. Colour and in-place updates are used only when
# stdout is a terminal; redirected output gets plain, one-line-per-event text.
# ---------------------------------------------------------------------------

_RULE_WIDTH = 78
_LABEL_WIDTH = 10
_STAGE_COLORS = ("35", "34", "36", "33", "32", "37")


def _enable_windows_vt(stream) -> None:
    """Turn on ANSI escape processing for a Windows console handle."""
    if os.name != "nt":
        return
    try:
        import ctypes
        import msvcrt

        kernel32 = ctypes.windll.kernel32
        handle = msvcrt.get_osfhandle(stream.fileno())
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # VT processing
    except Exception:
        pass


def format_clock(seconds: float) -> str:
    """H:MM:SS for durations."""
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}"


def format_bytes(size: int) -> str:
    if size >= 1024**3:
        return f"{size / 1024**3:.2f} GB"
    return f"{size / 1024**2:.1f} MB"


class Console:
    def __init__(self, stream=None):
        import threading

        self.stream = stream or sys.stdout
        try:
            self.stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
        try:
            self.tty = self.stream.isatty()
        except (AttributeError, ValueError):
            self.tty = False
        self.color = self.tty and os.environ.get("NO_COLOR") is None
        if self.tty:
            _enable_windows_vt(self.stream)
        self.lock = threading.RLock()
        self._live: str | None = None  # text of the line currently drawn in place
        if self.tty:
            import atexit

            atexit.register(self._restore_cursor)

    def _restore_cursor(self) -> None:
        try:
            if self._live is not None:
                self.stream.write("\n")
            self.stream.write("\033[?25h")
            self.stream.flush()
        except (OSError, ValueError):
            pass

    # -- styling ------------------------------------------------------------
    def paint(self, text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def dim(self, text: str) -> str:
        return self.paint(text, "2")

    def bold(self, text: str) -> str:
        return self.paint(text, "1")

    def ok(self, text: str = "✓") -> str:
        return self.paint(text, "1;32")

    def bar(self, fraction: float, width: int, code: str = "36") -> str:
        filled = min(width, max(0, round(fraction * width)))
        return self.paint("█" * filled, code) + self.dim("░" * (width - filled))

    # -- output primitives --------------------------------------------------
    def write(self, line: str = "") -> None:
        """Print a full line; an in-place line is kept below it."""
        with self.lock:
            if self._live is None:
                self.stream.write(line + "\n")
            else:
                # One write: overwrite the live line, clear its leftover tail,
                # then redraw it below. Clearing first and writing separately
                # makes the line visibly blink on Windows consoles.
                self.stream.write(f"\r{line}\033[K\n{self._live}\033[K")
            self.stream.flush()

    def live(self, text: str | None) -> None:
        """Draw (or with None, remove) the in-place line. Terminal only."""
        if not self.tty:
            return
        with self.lock:
            if text == self._live:
                return
            if text is None:
                self.stream.write("\r\033[K\033[?25h")  # clear, show the cursor again
            else:
                hide = "\033[?25l" if self._live is None else ""
                self.stream.write(f"{hide}\r{text}\033[K")
            self._live = text
            self.stream.flush()

    # -- layout -------------------------------------------------------------
    def header(self, started_at) -> None:
        title = f"  {self.paint('FlashVSR+', '1;36')}  {self.dim('structured video super-resolution')}"
        stamp = f"{started_at:%Y-%m-%d %H:%M:%S}"
        pad = _RULE_WIDTH - len("  FlashVSR+  structured video super-resolution") - len(stamp)
        self.write()
        self.write(title + " " * max(2, pad) + self.dim(stamp))
        self.rule()

    def rule(self) -> None:
        self.write(self.dim("─" * _RULE_WIDTH))

    def section(self, title: str) -> None:
        self.write()
        self.write(f"{self.paint('▍', '1;36')}{self.bold(title)}")

    def row(self, label: str, value: str, note: str = "") -> None:
        tail = f"  {note}" if note else ""
        self.write(f"  {self.dim(f'{label:<{_LABEL_WIDTH}}')} {value}{tail}")

    def cont(self, value: str) -> None:
        self.write(f"  {'':<{_LABEL_WIDTH}} {value}")

    def warn(self, text: str) -> None:
        self.write(f"  {self.paint('!', '1;33')} {self.paint(text, '33')}")

    def note(self, text: str) -> None:
        self.write(f"  {self.paint('i', '1;36')} {self.dim(text)}")

    def info(self, message: str) -> None:
        """A free-form runner message; ``Label: text`` becomes a row."""
        label, sep, rest = message.partition(": ")
        if sep and 0 < len(label) <= _LABEL_WIDTH + 4:
            if label.lower().startswith("warning"):
                self.warn(rest)
            else:
                self.row(label, rest)
        else:
            self.write(f"  {self.dim('·')} {self.dim(message)}")

    def progress(self, total: int | None) -> "ProgressBar":
        return ProgressBar(self, total)

    def stage_chart(self, timings: dict[str, float], *, min_share: float = 0.01) -> None:
        total = sum(timings.values())
        if total <= 0:
            return
        items = sorted(timings.items(), key=lambda item: -item[1])
        shown = [(n, s) for n, s in items if s / total >= min_share]
        rest = sum(s for n, s in items if s / total < min_share)
        if rest > 0:
            shown.append(("other", rest))
        width = max(len(name) for name, _ in shown) + 2
        self.write()
        self.write(f"  {self.dim('Stages')}")
        for index, (name, seconds) in enumerate(shown):
            share = seconds / total
            code = "37" if name == "other" else _STAGE_COLORS[index % len(_STAGE_COLORS)]
            self.write(
                f"  {name:<{width}}{seconds:>7.1f}s  {self.bar(share, 30, code)} "
                f"{self.dim(f'{share * 100:>3.0f}%')}"
            )


class ProgressBar:
    """Frame progress of the stream chunks.

    On a terminal one line is redrawn in place (and refreshed every second so
    the elapsed time and ETA keep moving during a chunk); otherwise one line
    is printed per chunk.
    """

    WIDTH = 28

    def __init__(self, console: Console, total: int | None):
        import threading
        import time

        self.console = console
        self.total = total
        self.started = time.perf_counter()
        self.produced = 0
        self.chunks = 0
        self.last_seconds = 0.0
        self._stop = threading.Event()
        self._thread = None
        if console.tty:
            self._draw()
            self._thread = threading.Thread(target=self._refresh, daemon=True)
            self._thread.start()

    def _elapsed(self) -> float:
        import time

        return time.perf_counter() - self.started

    def _refresh(self) -> None:
        while not self._stop.wait(1.0):
            self._draw()

    def _render(self) -> str:
        c = self.console
        elapsed = self._elapsed()
        total = max(self.total or 0, self.produced)
        if total:
            bar = c.bar(self.produced / total, self.WIDTH)
            count = f"{c.bold(f'{self.produced:>{len(str(total))}}')}{c.dim(f'/{total}')}"
        else:
            bar = c.dim("░" * self.WIDTH)
            count = c.bold(str(self.produced))
        parts = [f"chunk {self.chunks}" if self.chunks else "first chunk…"]
        if self.produced:
            fps = self.produced / elapsed if elapsed > 0 else 0.0
            parts.append(f"{fps:.3f} fps")
        parts.append(f"elapsed {format_clock(elapsed)}")
        if self.produced and total and self.produced < total:
            eta = elapsed / self.produced * (total - self.produced)
            parts.append(f"ETA {format_clock(eta)}")
        # Drop trailing details rather than let the line wrap (a wrapped line
        # cannot be redrawn in place).
        import shutil

        columns = shutil.get_terminal_size((120, 24)).columns - 1
        fixed = 2 + self.WIDTH + 2 + len(f"{self.produced}/{total}" if total else str(self.produced)) + 2
        while len(parts) > 1 and fixed + len(" · ".join(parts)) > columns:
            parts.pop()
        return f"  {bar}  {count}  {c.dim(' · '.join(parts))}"

    def _draw(self) -> None:
        with self.console.lock:
            if not self._stop.is_set():
                self.console.live(self._render())

    def update(self, event) -> None:
        self.chunks = event.index
        self.produced = event.produced
        self.last_seconds = event.seconds
        if self.console.tty:
            self._draw()
        else:
            c = self.console
            total = f"/{self.total}" if self.total else ""
            self.console.write(
                f"  {c.dim(f'chunk {event.index:<3}')} {event.produced:>5}{total} frames  "
                f"{event.seconds:5.1f}s  {event.frames / event.seconds if event.seconds else 0:.2f} fps"
            )

    def close(self, *, finished: bool = True) -> None:
        if finished and self.produced:
            self.total = self.produced  # the duration-based estimate may be off
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self.console.tty:
            with self.console.lock:
                final = self._render()
                self.console.live(None)
                self.console.write(final)
