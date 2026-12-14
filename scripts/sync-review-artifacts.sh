#!/bin/bash
# Preserve ALL roundtable transcripts + per-round answers/briefs/logs in the repo
# so context compression never loses review evidence. Run after every round.
R="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$R/reviews/transcripts" "$R/reviews/rounds"
cp ~/.local/share/flatline-roundtable/transcripts/*.json "$R/reviews/transcripts/" 2>/dev/null
for d in /home/akclark/tmp/flrt-*; do
  n=$(basename "$d"); mkdir -p "$R/reviews/rounds/$n"
  cp -r "$d/answers" "$d/brief.md" "$d/run.log" "$R/reviews/rounds/$n/" 2>/dev/null
done
echo "synced $(ls "$R/reviews/transcripts" | wc -l) transcripts, $(ls "$R/reviews/rounds" | wc -l) rounds"
