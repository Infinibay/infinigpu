#!/usr/bin/env bash
# Deterministic terminal workload for the A113 clipped-redraw/buffer-age graphical oracle.
#
# Both modes finish with identical terminal pixels. `scroll` reaches them through thousands of
# paced scroll damages; `reference` paints only the final rows after a clear. The host captures a
# keyframe for each mode and compares the terminal viewport. Any old row retained from a recycled
# scanout therefore becomes a pixel difference instead of an OCR/visual judgement.
set -euo pipefail

mode=${1:-}
case "$mode" in
    scroll|reference) ;;
    *)
        echo "usage: $0 {scroll|reference}" >&2
        exit 2
        ;;
esac

line_count=${A113_LINE_COUNT:-5000}
hold_seconds=${A113_HOLD_SECONDS:-300}
if ! [[ $line_count =~ ^[0-9]+$ ]] || (( line_count < 100 )); then
    echo "A113_LINE_COUNT must be an integer >= 100" >&2
    exit 2
fi
if ! [[ $hold_seconds =~ ^[0-9]+$ ]] || (( hold_seconds < 1 )); then
    echo "A113_HOLD_SECONDS must be an integer >= 1" >&2
    exit 2
fi

rows=$(tput lines)
cols=$(tput cols)
if (( rows < 10 || cols < 72 || line_count < rows )); then
    echo "terminal is too small for A113: ${cols}x${rows}, lines=${line_count}" >&2
    exit 2
fi

# Fixed palette, hidden cursor, clean screen and a stable title. The line is deliberately rich in
# thin verticals, diagonals, curves and digits so both glyph coverage and row identity are visible.
printf '\033]0;INFINIGPU A113 ORACLE\007\033[?25l\033[0;97;40m\033[2J\033[H'

if [[ $mode == scroll ]]; then
    python3 - "$line_count" <<'PY'
import sys
import time

count = int(sys.argv[1])
for number in range(1, count + 1):
    sys.stdout.write(
        f"A113 {number:06d} | MWmw il1 O0Q @#% /\\ <> [] {{}} | 0123456789\n"
    )
    # Pace the workload so VTE/mutter must present many distinct partial redraws instead of
    # coalescing the entire stream into one final full repaint.
    if number % 4 == 0:
        sys.stdout.flush()
        time.sleep(0.010)
sys.stdout.flush()
PY
else
    # After `line_count` newline-terminated scrolling lines in an R-row terminal, the final viewport
    # contains lines `line_count-R+2 .. line_count` followed by one blank cursor row. Painting exactly
    # those R-1 rows after a clear yields the same logical and pixel state without buffer-age history.
    first=$((line_count - rows + 2))
    for ((number = first; number <= line_count; number++)); do
        printf 'A113 %06d | MWmw il1 O0Q @#%% /\\ <> [] {} | 0123456789\n' "$number"
    done
fi

printf '\033[?25l'
sleep "$hold_seconds"
