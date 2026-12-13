"""Check that gui/options.py matches the run_stream argument parser and that
the translations in gui/translations cover the GUI's strings.

Run from the repository root:  python -m gui.check_options
(imports run_stream, so torch is loaded; the GUI itself never does this).
"""

from __future__ import annotations

import argparse
import sys

from gui.options import CODECS as GUI_CODECS
from gui.options import OPTIONS, OPTION_BY_KEY, to_args, default_values

# Parser options the GUI handles specially or on purpose does not expose.
_SPECIAL = {"input", "tile", "full_frame", "progress_json", "help"}


def main() -> int:
    from inference.run_stream import build_parser

    parser = build_parser()
    problems = []
    actions = {a.dest: a for a in parser._actions if a.dest not in _SPECIAL}
    for dest, action in actions.items():
        option = OPTION_BY_KEY.get(dest)
        if option is None:
            problems.append(f"missing in GUI: {action.option_strings[0]}")
            continue
        if option.flag not in action.option_strings:
            problems.append(f"{dest}: flag {option.flag} not in {action.option_strings}")
        if option.default != action.default:
            problems.append(f"{dest}: default {option.default!r} != CLI {action.default!r}")
        negatable = isinstance(action, argparse.BooleanOptionalAction)
        if option.negatable != negatable:
            problems.append(f"{dest}: negatable {option.negatable} != CLI {negatable}")
        kinds = (("choice",) if action.choices and action.nargs != "?" else
                 ("bool",) if action.nargs == 0 else
                 {int: ("int",), float: ("float",)}.get(action.type, ("str", "dir", "file", "choice")))
        if option.kind not in kinds:
            problems.append(f"{dest}: kind {option.kind} != CLI {' / '.join(kinds)}")
        if action.choices and not callable(option.choices):
            if set(map(str, option.choices)) != set(map(str, action.choices)):
                problems.append(f"{dest}: choices {option.choices} != CLI {tuple(action.choices)}")
        if action.choices and callable(option.choices):
            for codec in GUI_CODECS:
                extra = set(option.choices({"video_codec": codec})) - set(action.choices)
                if extra:
                    problems.append(f"{dest}: {extra} not accepted by the CLI")
    # Per-codec choices and defaults must match the encoder table exactly.
    from inference.output import CODECS

    if set(GUI_CODECS) != set(CODECS):
        problems.append(f"codecs {tuple(GUI_CODECS)} != CLI {tuple(CODECS)}")
    for codec, spec in CODECS.items():
        gui = GUI_CODECS.get(codec, {})
        expected_spec = {
            "family": spec.family, "presets": spec.presets, "tunes": spec.tunes,
            "pixel_formats": tuple(spec.pixel_formats), "preset": spec.preset,
            "quality": spec.quality, "tune": spec.tune, "pixel_format": spec.pixel_format,
            "extension": spec.extension, "threads": spec.threads,
        }
        for key, value in expected_spec.items():
            mine = gui.get(key)
            same = set(mine or ()) == set(value) if isinstance(value, tuple) else mine == value
            if not same:
                problems.append(f"{codec} {key}: GUI {mine!r} != CLI {value!r}")
    for option in OPTIONS:
        if option.flag and option.key not in actions:
            problems.append(f"GUI option {option.flag} is not in the CLI parser")
    # Every non-default value must round-trip through the real parser.
    values = default_values()
    values.update(height=2160, split="tile", color_correction=True, fast_norm=True,
                  video_codec="libx265", video_preset="slow", video_quality=14.0,
                  x265_params="aq-mode=3", output_dir="C:/out dir", seed=7)
    parsed = parser.parse_args(to_args(values, "in.mp4"))
    expected = {"height": 2160, "tile": True, "color_correction": True, "fast_norm": True,
                "video_codec": "libx265", "video_preset": "slow", "video_quality": 14.0,
                "x265_params": "aq-mode=3", "output_dir": "C:/out dir", "seed": 7}
    for key, value in expected.items():
        if getattr(parsed, key) != value:
            problems.append(f"round trip {key}: {getattr(parsed, key)!r} != {value!r}")
    # Built-in presets set only their own kind's options and must parse.
    from gui.jobs import BUILTIN_ENCODE_PRESETS, BUILTIN_PRESETS
    from gui.options import preset_keys

    for kind, builtin in (("process", BUILTIN_PRESETS), ("encode", BUILTIN_ENCODE_PRESETS)):
        keys = preset_keys(kind)
        for name, preset in builtin.items():
            stray = [k for k in preset if k not in keys]
            if stray:
                problems.append(f"{kind} preset {name!r} sets other options: {stray}")
            values = default_values()
            values.update(preset)
            parser.parse_args(to_args(values, "in.mp4"))
    # Every translation covers every GUI string (see gui.translation_check).
    from gui.translation_check import problems as translation_problems

    problems += translation_problems()
    for line in problems:
        print("NG", line)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
