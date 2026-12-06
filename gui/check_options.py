"""Check that gui/options.py matches the run_stream argument parser.

Run from the repository root:  python -m gui.check_options
(imports run_stream, so torch is loaded; the GUI itself never does this).
"""

from __future__ import annotations

import sys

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
        if action.choices and not callable(option.choices):
            if set(map(str, option.choices)) != set(map(str, action.choices)):
                problems.append(f"{dest}: choices {option.choices} != CLI {tuple(action.choices)}")
        if action.choices and callable(option.choices):
            for codec in ("hevc_nvenc", "libx265"):
                extra = set(option.choices({"video_codec": codec})) - set(action.choices)
                if extra:
                    problems.append(f"{dest}: {extra} not accepted by the CLI")
    for option in OPTIONS:
        if option.flag and option.key not in actions:
            problems.append(f"GUI option {option.flag} is not in the CLI parser")
    # Every non-default value must round-trip through the real parser.
    values = default_values()
    values.update(height=2160, split="tile", color_correction=True, fast_norm=False,
                  video_codec="libx265", video_preset="slow", video_quality=14.0,
                  x265_params="aq-mode=3", output_dir="C:/out dir", seed=7)
    parsed = parser.parse_args(to_args(values, "in.mp4"))
    expected = {"height": 2160, "tile": True, "color_correction": True, "fast_norm": False,
                "video_codec": "libx265", "video_preset": "slow", "video_quality": 14.0,
                "x265_params": "aq-mode=3", "output_dir": "C:/out dir", "seed": 7}
    for key, value in expected.items():
        if getattr(parsed, key) != value:
            problems.append(f"round trip {key}: {getattr(parsed, key)!r} != {value!r}")
    for line in problems:
        print("NG", line)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
