#!/usr/bin/env bash
set -euo pipefail

max_size=$((5000 * 1024))
exit_code=0

for file in "$@"; do
    size=$(git cat-file -s ":$file")

    if (( size > max_size )); then
        echo "$file exceeds the 5000 KB limit after filtering."
        exit_code=1
    fi
done

exit "$exit_code"
