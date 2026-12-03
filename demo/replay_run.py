"""Replay a committed demo run in the terminal, at the speed it was recorded.

No model, GPU or video needed: it reads results/demo/<video>/run.json (written by run_mission.py on the
measurement laptop) and prints each window's caption after that window's recorded time. It is a replay of a
real run, not a new one; say so when showing it.

    .venv/bin/python -I demo/replay_run.py results/demo/demo_surfing_dana_point/run.json [--speed 1]
"""
import argparse
import json
import sys
import time

DIM, BOLD, YELLOW, RED, RESET = "\033[2m", "\033[1m", "\033[33m", "\033[31m", "\033[0m"


def mmss(s):  # rounded to the second, as run_mission.clock writes the report's times
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_json")
    ap.add_argument("--speed", type=float, default=1.0, help="2 = twice as fast as recorded")
    a = ap.parse_args()
    run = json.load(open(a.run_json))
    v, t = run["video"], run["timing_s"]
    wait = lambda s: time.sleep(s / a.speed)

    print(f"{BOLD}Replay of a recorded run{RESET} {DIM}({a.run_json}){RESET}")
    print(f"{v['path']}: {mmss(v['duration_s'])} of video, {v['width']}x{v['height']}, "
          f"{len(run['windows'])} windows; offline guard {'on' if run['offline_guard'] else 'off'}\n")
    wait(t["model_load"])
    for w in run["windows"]:
        if "caption" not in w:  # run_mission records a failed window with its error and no timings
            print(f"{DIM}{mmss(w['start_s'])}-{mmss(w['end_s'])}{RESET}  {RED}could not be captioned{RESET}"
                  f"  {DIM}{w.get('error', '')}{RESET}")
            continue
        wait(w["decode_s"] + w["preprocess_s"] + w["generate_s"])
        flag = f"  {YELLOW}uncertain (log-prob {w['mean_logprob']:.2f}){RESET}" if w["uncertain"] else ""
        print(f"{DIM}{mmss(w['start_s'])}-{mmss(w['end_s'])}{RESET}  {w['caption']}{flag}")
        sys.stdout.flush()

    print(f"\n{BOLD}Notable events{RESET} {DIM}(keyword matches on the captions){RESET}")
    for n in run["notable"]:
        print(f"  {mmss(n['start_s'])}-{mmss(n['end_s'])}  {n['event']}: {n['caption']}")
    if not run["notable"]:
        print("  none")
    wait(t["summary"])
    summary = run["summary"]["text"] if isinstance(run["summary"], dict) else run["summary"]
    print(f"\n{BOLD}Summary{RESET} {DIM}(written by the model from the captions){RESET}\n{summary}")
    print(f"\n{DIM}Recorded total: {t['total']:.1f} s, peak GPU memory {run['memory_mib']['torch_peak_allocated']:.0f} MiB{RESET}")


if __name__ == "__main__":
    main()
