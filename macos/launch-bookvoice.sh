#!/bin/zsh

set -u

# The installer replaces this placeholder with the absolute repository path.
# Keeping a fallback makes this file usable directly from the repository too.
SCRIPT_DIR="${0:A:h}"
PROJECT_DIR="__BOOKVOICE_PROJECT_DIR__"
if [[ "$PROJECT_DIR" == "__BOOKVOICE_PROJECT_DIR__" ]]; then
  PROJECT_DIR="${SCRIPT_DIR:h}"
fi

PYTHON="$PROJECT_DIR/.venv/bin/python"
DATA_DIR="$PROJECT_DIR/data"
LOG_DIR="$DATA_DIR/logs"
LOG_FILE="$LOG_DIR/bookvoice-webui.log"
URL="http://127.0.0.1:8765"
HEALTH_URL="$URL/api/health"

show_error() {
  /usr/bin/osascript -e "display alert \"BookVoice не запущен\" message \"$1\" as critical" >/dev/null 2>&1 || true
}

if [[ ! -x "$PYTHON" ]]; then
  show_error "Не найдено Python-окружение: $PYTHON. Сначала выполните установку из README."
  exit 1
fi

/bin/mkdir -p "$LOG_DIR"

# Reopening BookVoice should focus the WebUI, not start a competing server.
if /usr/bin/curl --silent --fail --max-time 2 "$HEALTH_URL" >/dev/null 2>&1; then
  /usr/bin/open "$URL"
  exit 0
fi

cd "$PROJECT_DIR" || exit 1
/usr/bin/nohup "$PYTHON" -m bookvoice serve --data-dir "$DATA_DIR" >>"$LOG_FILE" 2>&1 &

# Wait for application initialization before opening the browser.
for _attempt in {1..60}; do
  if /usr/bin/curl --silent --fail --max-time 1 "$HEALTH_URL" >/dev/null 2>&1; then
    /usr/bin/open "$URL"
    exit 0
  fi
  /bin/sleep 0.5
done

show_error "Сервер не ответил за 30 секунд. Журнал: $LOG_FILE"
/usr/bin/open -R "$LOG_FILE" >/dev/null 2>&1 || true
exit 1
