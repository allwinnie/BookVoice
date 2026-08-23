#!/bin/zsh

set -euo pipefail

SCRIPT_DIR="${0:A:h}"
PROJECT_DIR="${SCRIPT_DIR:h}"
SOURCE_LAUNCHER="$SCRIPT_DIR/launch-bookvoice.sh"
INSTALL_ROOT="${1:-$HOME/Applications}"
APP_DIR="$INSTALL_ROOT/BookVoice.app"
CONTENTS="$APP_DIR/Contents"
MACOS="$CONTENTS/MacOS"
RESOURCES="$CONTENTS/Resources"

if [[ ! -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  print -u2 "Ошибка: не найдено $PROJECT_DIR/.venv/bin/python"
  print -u2 "Сначала создайте окружение и установите BookVoice по инструкции README.md."
  exit 1
fi

/bin/mkdir -p "$MACOS" "$RESOURCES"

# Escape replacement metacharacters so paths containing spaces or '&' work.
escaped_project=${PROJECT_DIR//\\/\\\\}
escaped_project=${escaped_project//&/\\&}
escaped_project=${escaped_project//|/\\|}
/usr/bin/sed "s|__BOOKVOICE_PROJECT_DIR__|$escaped_project|g" "$SOURCE_LAUNCHER" > "$MACOS/BookVoice"
/bin/chmod +x "$MACOS/BookVoice"

/bin/cp "$SCRIPT_DIR/BookVoice.icns" "$RESOURCES/BookVoice.icns" 2>/dev/null || true

/usr/bin/plutil -create xml1 "$CONTENTS/Info.plist"
/usr/bin/plutil -insert CFBundleName -string BookVoice "$CONTENTS/Info.plist"
/usr/bin/plutil -insert CFBundleDisplayName -string BookVoice "$CONTENTS/Info.plist"
/usr/bin/plutil -insert CFBundleIdentifier -string local.bookvoice.app "$CONTENTS/Info.plist"
/usr/bin/plutil -insert CFBundleExecutable -string BookVoice "$CONTENTS/Info.plist"
/usr/bin/plutil -insert CFBundlePackageType -string APPL "$CONTENTS/Info.plist"
/usr/bin/plutil -insert CFBundleVersion -string 1 "$CONTENTS/Info.plist"
/usr/bin/plutil -insert CFBundleShortVersionString -string 0.1.0 "$CONTENTS/Info.plist"
/usr/bin/plutil -insert LSMinimumSystemVersion -string 12.0 "$CONTENTS/Info.plist"
/usr/bin/plutil -insert LSUIElement -bool true "$CONTENTS/Info.plist"
if [[ -f "$RESOURCES/BookVoice.icns" ]]; then
  /usr/bin/plutil -insert CFBundleIconFile -string BookVoice "$CONTENTS/Info.plist"
fi

/usr/bin/touch "$APP_DIR"
print "BookVoice установлен: $APP_DIR"
print "Его можно запускать из Finder или Spotlight."
/usr/bin/open -R "$APP_DIR"
