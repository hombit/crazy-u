#!/bin/bash
# Pause (SIGSTOP) processes matching a pattern while the Mac runs on battery and resume them
# (SIGCONT) on AC power, together with their child processes (joblib/loky workers, whose
# command lines do not match). Paused processes keep their state, so no work is lost.
# Usage: scripts/pause_on_battery.sh 'crazy-u-sim features'   (Ctrl-C to stop watching;
# it resumes the processes on exit, so nothing stays paused).
pattern=${1:?usage: $0 <pgrep -f pattern>}
# Matching processes (not this watcher, whose own args match) and their direct children.
targets() {
  local p
  for p in $(pgrep -f "$pattern" | grep -vx "$$"); do echo "$p"; pgrep -P "$p"; done
}
signal() { local p; p=$(targets); [ -n "$p" ] && kill "-$1" $p; }
state=running
trap 'signal CONT; exit' INT TERM
while [ -n "$(targets)" ]; do
  if pmset -g batt | grep -q "'Battery Power'"; then
    [ "$state" = running ] && { signal STOP; state=paused; echo "$(date +%T) on battery: paused"; }
  else
    [ "$state" = paused ] && { signal CONT; state=running; echo "$(date +%T) on AC: resumed"; }
  fi
  sleep 30
done
echo "$(date +%T) no matching processes left"
