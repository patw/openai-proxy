#!/usr/bin/env bash
# restore_if_down.sh — idempotent rescue for openai-proxy.
#
# WHY: openai-proxy is the LLM endpoint that Pengy thinks through
# (~/.config/pengy/settings.json -> base_url http://10.0.23.2:8086/v1, model
# "fast").  Any maintenance that stops it also stops the agent doing the
# maintenance, so recovery must not depend on that agent waking up again.
#
# SHAPE: safe to run at ANY time, including long after the fact.  It acts only
# when the proxy is unanswerable OR when a migration left its in-progress marker
# behind.  A late firing is therefore a no-op — which is what lets this be armed
# as a watchdog without needing a reliable disarm.
#
#   healthy + no marker  -> exit 0, changed nothing
#   marker present       -> the migration died mid-flight: restore the newest
#                           backups and restart
#   unhealthy            -> restart; if that fails, restore and restart again
#
# NOTE: a cold start rebuilds the moofile indexes (~10s), so health is *polled*,
# never sampled once after a fixed sleep.
set -uo pipefail

DIR=/home/beholder/openai-proxy
DATA=$DIR/data
LOGS=$DIR/logs
SVC=openai-proxy.service
MARKER=$DATA/.migration-in-progress

# The proxy binds to $BIND_HOST (see .env) and NOT to loopback, so a health
# check against 127.0.0.1 always fails — and fails in a way that is
# indistinguishable from a dead proxy.  Build the URL from .env.
[ -f "$DIR/.env" ] && { set -a; . "$DIR/.env"; set +a; }
BASE="http://${BIND_HOST:-10.0.23.2}:${PROXY_PORT:-8086}"

mkdir -p "$LOGS"
log() { echo "[$(date -Is)] rescue: $*" | tee -a "$LOGS/rescue.log"; }
healthy() { curl -sf --max-time 5 "$BASE/health" >/dev/null 2>&1; }
wait_healthy() {   # $1 = seconds to keep trying.  A cold start rebuilds the
    local i      # moofile indexes from disk (~10s), so a fixed short sleep is
    for i in $(seq 1 "${1:-45}"); do   # not a verdict on whether it is up.
        healthy && return 0
        sleep 1
    done
    return 1
}
newest() { ls -1t "$@" 2>/dev/null | head -1; }

if healthy && [ ! -f "$MARKER" ]; then
    log "proxy healthy and no migration in progress — nothing to do"
    exit 0
fi

log "ACTING (healthy=$(healthy && echo yes || echo no), marker=$([ -f "$MARKER" ] && echo present || echo absent))"

MB=$(newest "$DATA"/models.bson.bak-*)
UB=$(newest "$DATA"/usage.bson.bak-*)

if [ -f "$MARKER" ]; then
    if [ -n "$MB" ]; then
        cp -p "$MB" "$DATA/models.bson"
        rm -f "$DATA/models.bson.cache"          # disposable; force a clean rebuild
        log "restored models.bson from $(basename "$MB")"
    else
        log "WARNING: marker present but no models.bson backup found"
    fi
    if [ -n "$UB" ]; then
        cp -p "$UB" "$DATA/usage.bson"
        rm -f "$DATA/usage.bson.cache"
        log "restored usage.bson from $(basename "$UB")"
    fi
    rm -f "$MARKER"
fi

sudo systemctl restart "$SVC"

if wait_healthy 60; then
    log "OK: proxy answering again"
    exit 0
fi

log "FAIL: proxy still down after restore+restart — needs a human"
exit 1
