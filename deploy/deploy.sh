#!/usr/bin/env bash
# Same as deploy.ps1 for Linux/macOS:  deploy/deploy.sh deploy staging sha-1a2b3c4 | rollback prod | status
set -euo pipefail
ACTION=${1:?deploy|rollback|status}; ENV=${2:-staging}; TAG=${3:-latest}
IMAGE=${IMAGE:-ghcr.io/mayartahri3/medvision}
DIR=$(cd "$(dirname "$0")" && pwd)
APP_HOME=${MEDVISION_HOME:-$(dirname "$DIR")}   # project folder: secrets, reference library, deployment state
SDIR="$APP_HOME/deploy/state"; STATE="$SDIR/$ENV.json"
export KNOWLEDGE_INDEX="$APP_HOME/data/knowledge/index"
PORT=$([ "$ENV" = prod ] && echo 8000 || echo 8001)
FILES=(--env-file "$DIR/env/$ENV.env"); [ -f "$APP_HOME/deploy/.secrets.env" ] && FILES+=(--env-file "$APP_HOME/deploy/.secrets.env")
get() { [ -f "$STATE" ] && python3 -c "import json,sys;print(json.load(open('$STATE')).get('$1') or '')" || true; }
start() { IMAGE=$IMAGE TAG=$1 docker compose -f "$DIR/docker-compose.app.yml" "${FILES[@]}" pull && \
          IMAGE=$IMAGE TAG=$1 docker compose -f "$DIR/docker-compose.app.yml" "${FILES[@]}" up -d --force-recreate; }
healthy() { for _ in $(seq 60); do curl -fs "http://localhost:$PORT/health" | grep -q '"ok"' && return 0; sleep 5; done; return 1; }
save() { mkdir -p "$SDIR"; printf '{"current": "%s", "previous": "%s", "deployed_at": "%s"}\n' "$1" "$2" "$(date -Is)" > "$STATE"; }
case $ACTION in
  status) for e in staging prod; do echo "$e: $(cat "$SDIR/$e.json" 2>/dev/null || echo not deployed)"; done ;;
  deploy) CUR=$(get current); PREV=$(get previous); start "$TAG"
          if healthy; then save "$TAG" "$([ -n "$CUR" ] && [ "$CUR" != "$TAG" ] && echo "$CUR" || echo "$PREV")"; echo "$ENV healthy on $TAG"
          else echo "$ENV unhealthy on $TAG"; [ -n "$CUR" ] && { echo "rolling back to $CUR"; start "$CUR"; healthy || true; }; exit 1; fi ;;
  rollback) CUR=$(get current); PREV=$(get previous); [ -n "$PREV" ] || { echo "no previous tag for $ENV"; exit 1; }
            start "$PREV"; healthy && save "$PREV" "$CUR" ;;
esac
