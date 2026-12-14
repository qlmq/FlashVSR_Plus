# Batch GUI

[← README](../README.md) · [Installation](installation.md) · [Usage](usage.md) · [Batch GUI](gui.md) · [Speed and memory](performance.md) · [Original README](README_ORIGINAL.md)

![Batch GUI](images/gui.png)

`gui/` is a PySide6 front end that queues videos and runs `inference.run_stream` for each one in a
separate process (so every job starts with empty VRAM / RAM). It needs `PySide6-Essentials` and is
started from the repository root inside the venv:

```bash
python -m gui
```

On Windows, double-click `make-shortcut.bat` once: it creates a `FlashVSR+` shortcut in the repository
folder (and, if you answer `y` to its questions, on the desktop and in the Start menu) that starts the GUI with the venv's `pythonw` and no console window (jobs run hidden as well;
the GUI sets up the venv's `PATH` itself). They carry the GUI's taskbar ID, so a shortcut pinned to the
taskbar and the running window share one button. Run it again after moving the folder or recreating the
venv. Uncaught GUI errors are written to `gui/state/gui-error.log`.

- On Windows the toolbar sits in the title bar, with a Preferences button (gear) next to the minimize button (resizing, moving, Aero Snap, the Windows 11 snap layouts on the maximize button and the window shadow still come from Windows); set `FLASHVSR_GUI_NATIVE_FRAME=1` (e.g. in `.env`) for the normal title bar instead (Preferences is then the last toolbar button).
- Preferences: the GUI language, the accent color (selection and progress bars; the system's by default) and the processing / encoding presets that newly added videos start with.
- The window and taskbar icon is `gui/assets/icon.svg` (a lightning bolt and a plus on a tile); `python -m gui.assets.make_icon` renders it to `icon.png` / `icon.ico`.
- Left: the job list (drag & drop files or folders). Right: settings, the selected job's log (every run of the job in full, each under a separator with its start time) and input info. Bottom: the overall log.
- Every job keeps its own settings, covering every CLI option. With several jobs selected, a field shows `(mixed)` when they differ; changing a field writes only that option to all selected jobs, and a preset can be applied to all of them at once. Labels marked ● differ from the job's preset.
- The settings tab has two sub-tabs, Processing and Encoding, each with its own preset row above its options (choosing a preset applies it to the selected jobs at once, after a confirmation if that would discard edited values); a sub-tab title shows ● when one of its options differs from the preset.
- Presets come in two independent kinds: processing presets (every option except the encoder's) and encoding presets (the encoder options only). Each job records one of each; applying one overwrites only its own options. Your own presets are stored as differences from the CLI defaults.
- Built-in processing presets (without the `tensorrt` package the decoder runs in PyTorch):
  - `4K: Quality`: `--height 2160 --full-frame` (the whole frame in one piece; about 12 GiB of GPU memory with the AV1 NVENC encoder, 28 GiB of RAM), plus the options that do not degrade the output: `--cf --decoder-fusion --decoder-dtype fp16 --lq-proj-dtype fp16 --input-depth auto`.
  - `4K: Balanced` (the default): the `4K: Quality` options (`--full-frame`: more coherent, about 8% slower than tiles), plus `--kv-prefetch` (6% faster, about 13.6 GiB of GPU memory with AV1 NVENC) and `--dit-quant int8 --decoder-tensorrt --decoder-int8 --attn-kernel sage_block_sparse` (the `4K: Performance` options that cost the least accuracy for their speed).
  - `4K: Performance` (fast with little quality loss): `--height 2160 --tile --tile-auto` (768x3840 tiles for 16:9) with `--kv-prefetch`, the options that do not degrade the output, plus `--fast-norm --dit-quant int8 --decoder-tensorrt --decoder-int8 --lq-proj-dtype int8 --attn-kernel sage_block_sparse --kv-cache-blocks 1`.
  - `4K: Fastest` (speed first, visibly lower quality): the `4K: Performance` options with `--dit-quant w4a4` (INT4 DiT layers), `--decoder-int8-all` (every decoder convolution in INT8; its first job calibrates and decodes in FP16) `--sparse-topk-ratio 1.5`, `--cross-attn-dedup` and `--lq-proj-dtype int4` (W4A4 LQ projection convolutions).
  - `FHD: Quality` / `FHD: Balanced` / `FHD: Performance` / `FHD: Fastest`: the same options at `--height 1080`. Quality runs without tiling (processed at 1152 and downscaled) with `--decode-every 60` (without it the whole input is loaded into RAM); Balanced adds `--full-frame`, Performance and Fastest `--tile` (one default tile covers 1080p, so both take the whole frame padded to 1152 in one piece, keep the KV cache in pinned RAM and need no `--decode-every`).
- Built-in encoding presets, each codec at its defaults: `AV1 NVENC` (the default), `AV1 SVT`, `HEVC NVENC`, `HEVC x265`, `H.264 NVENC`, `H.264 x264`, `FFV1`. Changing the codec in the GUI resets preset, quality, tune and pixel format to the new codec's defaults.
- Stopping a job asks it to stop: it stops its encoder, removes its temporary files and exits within a few seconds; one that has not exited after 30 seconds is killed, and the GUI removes the temporary files it announced. A job that finished while the confirmation was open is not affected (the queue stops after the job that runs). Quitting during a job waits for it to stop.
- The queue, your own presets (`presets.json`, `encode_presets.json`) and window layout are saved in `gui/state/` (git-ignored); `FLASHVSR_GUI_STATE` overrides the folder. Built-in presets always come from the code (updates reach the GUI) and cannot be overwritten or deleted (a padlock marks them in the preset lists of the settings tab); save changes under another name.
- One GUI runs per state folder: starting it again brings the running window to the front instead (a GUI with another `FLASHVSR_GUI_STATE` runs alongside). `FLASHVSR_GUI_MULTI_INSTANCE=1` turns the check off.
- Hovering over an option's label or field shows its CLI option, what it does and, in the same order for every option, how it changes the output quality, speed, VRAM and RAM against the default (measured values where there are any, on an RTX 4070 Ti Super 16 GB), then what it needs.
- The GUI is written in English and can be translated: `gui/translations/<code>.json` maps each English text to its translation (`"_language"` holds the language's own name; `ja.json`, Japanese, is included). Pick the language in Preferences; it applies from the next start (Qt's own buttons such as Yes / Cancel follow it too).
- `python -m gui.check_options` checks that the GUI option table matches the CLI parser and that every translation covers every GUI text (`python -m gui.translation_check --missing <code>` prints the missing entries as JSON).
