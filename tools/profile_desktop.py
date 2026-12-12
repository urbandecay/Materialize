#!/usr/bin/env python3
"""Measure Materialize on the graphical Linux desktop."""
# SPDX-License-Identifier: GPL-3.0-only

import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
import platform
import select
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile


SAMPLE_INTERVAL = 1.0
IDLE_SECONDS = 10
INTERACTION_SECONDS = 5
ARCHIVE = Path("build/materialize-1.78-comparison.zip")
REFERENCE_FILES = (
    "Reference.mtz",
    "Reference_diffuseOriginal.png",
    "Reference_height.png",
    "Reference_normal.png",
    "Reference_metallic.png",
    "Reference_smoothness.png",
    "Reference_roughness.png",
    "Reference_edge.png",
    "Reference_ao.png",
)


def extract_reference(output):
    with zipfile.ZipFile(ARCHIVE) as bundle:
        bundle.extractall(output, members=[f"project/{name}" for name in REFERENCE_FILES])
    return output / "project/Reference.mtz"


def record_environment(output, binary, project):
    names = ("XDG_SESSION_TYPE", "DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM",
             "QT_SCALE_FACTOR", "MATERIALIZE_RENDERER")
    with (output / "session.txt").open("w") as log:
        print(datetime.now().astimezone().isoformat(timespec="seconds"), file=log)
        print(f"Kernel {platform.release()} on {platform.machine()}", file=log)
        print(f"Logical CPUs {os.cpu_count()}", file=log)
        print(f"Binary {binary}\nProject {project}", file=log)
        for name in names:
            print(f"{name}={os.environ.get(name, '')}", file=log)

    if shutil.which("glxinfo") and os.environ.get("DISPLAY"):
        with (output / "glxinfo.txt").open("w") as log:
            try:
                subprocess.run(["glxinfo", "-B"], stdout=log, stderr=subprocess.STDOUT, timeout=5)
            except subprocess.TimeoutExpired:
                print("glxinfo timed out", file=log)


def snapshot(process):
    if process.poll() is not None:
        raise RuntimeError(f"Materialize exited with status {process.returncode}")
    proc = Path("/proc") / str(process.pid)
    # The parenthesized command name in stat can contain spaces and parentheses.
    try:
        stat = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        memory = dict(line.split(":", 1) for line in (proc / "status").read_text().splitlines())
    except FileNotFoundError as exc:
        raise RuntimeError("Materialize exited during sampling") from exc
    return (time.monotonic(), int(stat[11]) + int(stat[12]),
            int(memory["VmRSS"].split()[0]), int(memory["VmHWM"].split()[0]))


def entered(timeout):
    # Read a single terminal line without buffering input intended for the next phase.
    if not select.select([sys.stdin], [], [], timeout)[0]:
        return False
    while char := os.read(sys.stdin.fileno(), 1):
        if char == b"\n":
            return True
    raise EOFError


def prompt(process, text):
    print(text, flush=True)
    while not entered(SAMPLE_INTERVAL):
        if process.poll() is not None:
            raise RuntimeError(f"Materialize exited with status {process.returncode}")


def measure(process, log, phase, seconds=None):
    ticks_per_second = os.sysconf("SC_CLK_TCK")
    started = previous = snapshot(process)
    peak = started[2]
    log.writerow((phase, datetime.now().astimezone().isoformat(timespec="milliseconds"), 0, "", started[2], started[3]))
    if seconds is None:
        print("Press Enter when the viewport has settled after generation.", flush=True)
    while True:
        if seconds is None:
            finished = entered(SAMPLE_INTERVAL)
        else:
            remaining = started[0] + seconds - time.monotonic()
            time.sleep(max(0, min(SAMPLE_INTERVAL, remaining)))
            finished = time.monotonic() >= started[0] + seconds
        current = snapshot(process)
        elapsed = current[0] - previous[0]
        cpu = (current[1] - previous[1]) * 100 / ticks_per_second / elapsed
        log.writerow((phase, datetime.now().astimezone().isoformat(timespec="milliseconds"),
                      f"{current[0] - started[0]:.3f}", f"{cpu:.2f}", current[2], current[3]))
        previous = current
        peak = max(peak, current[2])
        if finished:
            break
    average_cpu = (current[1] - started[1]) * 100 / ticks_per_second / (current[0] - started[0])
    print(f"{phase.replace('_', ' ')} used {average_cpu:.1f}% CPU on average and reached "
          f"{peak / 1024:.1f} MiB sampled RSS", flush=True)


def profile_tile_maps(process, log):
    measure(process, log, "tile_idle", IDLE_SECONDS)
    for label, phase in (("Overlap X", "overlap_x"), ("Overlap Y", "overlap_y"),
                         ("Edge Falloff", "edge_falloff")):
        prompt(process, f"Press Enter, then drag {label} back and forth for five seconds.")
        measure(process, log, f"drag_{phase}", INTERACTION_SECONDS)
        print("Release the slider and let the preview settle.", flush=True)
        measure(process, log, f"settle_{phase}", INTERACTION_SECONDS)

    prompt(process, "Press Enter here, then click Set Maps once.")
    measure(process, log, "set_maps")


def run(binary, project, output, tile_maps=False):
    record_environment(output, binary, project)
    environment = os.environ.copy()
    if tile_maps:
        rules = environment.get("QT_LOGGING_RULES", "")
        environment["QT_LOGGING_RULES"] = ";".join(filter(None, (rules, "materialize.tileprofile.info=true")))
    with (output / "materialize.log").open("w") as log:
        process = subprocess.Popen([binary, project], stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True, env=environment)

    print(f"Materialize PID {process.pid}. Keep the same window size during the profile.", flush=True)
    with (output / "session.txt").open("a") as metadata:
        print(f"PID {process.pid}", file=metadata)
        if tile_maps:
            print("Profile Tile Maps Overlap at 2048 × 2048", file=metadata)
    with (output / "profile.csv").open("w", newline="", buffering=1) as samples:
        log = csv.writer(samples)
        log.writerow(("phase", "timestamp", "phase_seconds", "cpu_percent", "rss_kib", "process_peak_rss_kib"))

        if tile_maps:
            prompt(process, "Open Tile Maps with Technique Overlap, set both output sizes to 2048, "
                   "enable Post Process, let the preview settle, and press Enter here.")
        else:
            prompt(process, "Open Full Material, enable Post Process, let the view settle, and press Enter here.")
        if shutil.which("wmctrl") and os.environ.get("DISPLAY"):
            try:
                windows = subprocess.run(["wmctrl", "-lpG"], capture_output=True, text=True, timeout=3)
                with (output / "session.txt").open("a") as metadata:
                    for window in windows.stdout.splitlines():
                        fields = window.split(maxsplit=7)
                        if len(fields) == 8 and fields[2] == str(process.pid):
                            print(f"Window {fields[0]} is {fields[5]} × {fields[6]} pixels", file=metadata)
            except subprocess.TimeoutExpired:
                pass
        if tile_maps:
            profile_tile_maps(process, log)
        else:
            measure(process, log, "idle_post_on", IDLE_SECONDS)

            prompt(process, "Disable Post Process, let the view settle, and press Enter here.")
            measure(process, log, "idle_post_off", IDLE_SECONDS)

            prompt(process, "Press Enter here and rotate the model for the next five seconds.")
            measure(process, log, "camera", INTERACTION_SECONDS)

            prompt(process, "After the camera settles, press Enter here and move Texture Tiling X for five seconds.")
            measure(process, log, "slider", INTERACTION_SECONDS)

            prompt(process, "Open the AO editor and let it settle. Press Enter here and change AO pixel Spread once.")
            measure(process, log, "map_generation")

    if process.poll() is None:
        print("The profiled Materialize window is still open.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/native-install/bin/materialize"))
    parser.add_argument("--project", type=Path, help="Use this project instead of the bundled reference")
    parser.add_argument("--tile-maps", action="store_true", help="Profile Overlap X, Overlap Y, Edge Falloff, and Set Maps")
    args = parser.parse_args()
    binary = args.binary.resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        parser.error(f"Materialize executable is unavailable at {binary}")
    project = args.project.resolve() if args.project else None
    if project is not None and not project.is_file():
        parser.error(f"Project is unavailable at {project}")
    if project is None and not ARCHIVE.is_file():
        parser.error(f"Reference bundle is unavailable at {ARCHIVE}. Pass --project to use a different fixture.")

    Path("build").mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="materialize-desktop-", dir="build")).resolve()
    print(f"Profile directory {output}", flush=True)
    try:
        run(binary, project if project is not None else extract_reference(output), output, tile_maps=args.tile_maps)
    except (EOFError, KeyboardInterrupt):
        print(f"Stopped recording. Partial results are in {output}")
        return 130
    except (OSError, RuntimeError, zipfile.BadZipFile, KeyError) as error:
        print(f"{error}. Check {output / 'materialize.log'}.", file=sys.stderr)
        return 1
    print(f"Profile saved in {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
