# BookVoice

[Русский](#русский) · [English](#english)

## Русский

Локальный, устойчивый к перезапускам конвейер подготовки и озвучки электронных книг.

Текущий P0-срез умеет:

- импортировать TXT, FB2, EPUB и простой RTF;
- отбрасывать оглавление и служебные разделы до первой содержательной главы;
- сохранять нормализованный документ и мелкие сегменты на диск атомарно;
- выделять реплики и делать детерминированную привязку говорящего по словам автора;
- редактировать сегменты, персонажей, тестовые фразы голосов и словарь произношений;
- ставить сегменты в перезапускаемую очередь и озвучивать через Qwen3-TTS,
  F5-TTS Russian v2 или один из 29 русских голосов Silero TTS v5;
- продолжать серверную очередь независимо от открытой вкладки и останавливать
  зависший TTS/акцентор через 10 минут; после перезапуска старые незавершённые и ошибочные задания
  снимается, а готовые WAV с валидными хэшами сохраняются и повторно используются;
- повторно использовать проверенный WAV при совпадении хэша текста, голоса,
  движка, словаря и акцентора, не выполняя повторный инференс;
- перед озвучкой раскрывать числа, даты, время и единицы словами с русским
  согласованием по роду и падежу; спортивный счёт отделяется от времени;
- запускать одну главу, диапазон или всю книгу с отдельным выбором CPU/GPU для каждого TTS-движка,
  сравнивать устройства коротким benchmark по RTF и автоматически склеивать
  полностью готовые главы в `audio/chapters/`, в том числе немедленно из кэша
  и при восстановлении отсутствующей сборки после перезапуска; перед склейкой смешанные
  Qwen/Silero WAV потоково приводятся к mono, 48 кГц, PCM 16-bit через FFmpeg;
- применять пользовательский словарь, затем RUAccent или Silero Stress; Qwen3-TTS
  получает только обычный текст без `+` и Unicode-знаков ударения (они портят
  речь), но с безопасными исправлениями акцентора вроде восстановления `ё`;
- управляться через локальный WebUI и JSON API.

## Запуск

Автоматическая подготовка окружения для Linux и macOS:

```bash
./scripts/setup-venv.sh
# Для разработки и запуска тестов:
./scripts/setup-venv.sh --dev
```

Для Windows (PowerShell):

```powershell
.\scripts\setup-venv.ps1
# Для разработки и запуска тестов:
.\scripts\setup-venv.ps1 -Dev
```

Либо окружение можно подготовить вручную:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
bookvoice serve --data-dir ./data
```

Открыть <http://127.0.0.1:8765>. Сервис намеренно привязан только к loopback.

### Приложение для macOS

После обычной установки можно создать запускаемое из Finder и Spotlight приложение:

```bash
chmod +x macos/install-bookvoice-app.sh macos/launch-bookvoice.sh
./macos/install-bookvoice-app.sh
```

По умолчанию `BookVoice.app` устанавливается в `~/Applications`. Для системной
папки приложений передайте путь явно (macOS может запросить пароль):

```bash
sudo ./macos/install-bookvoice-app.sh /Applications
```

При запуске приложение поднимает сервер в фоне, ждёт готовности и открывает
WebUI. Повторный запуск только открывает уже работающий WebUI. Журнал находится
в `data/logs/bookvoice-webui.log`. Приложение хранит абсолютный путь к текущей
папке проекта; после её перемещения запустите установщик повторно.

## Данные проекта

Каждая книга находится в `data/projects/<project-id>/`. Читаемые JSON/JSONL-файлы являются переносимым источником данных, а SQLite используется для очереди и индекса. Core не загружает PyTorch и модели в процесс WebUI: каждый TTS и акцентор работает в отдельном Python-окружении.

## Установка моделей

```bash
bookvoice backend list --data-dir ./data
bookvoice backend install qwen3-tts-0.6b-base --device mps --data-dir ./data
bookvoice backend install f5-tts-russian-v2 --device mps --accept-license --data-dir ./data
bookvoice backend install silero-v5-tts-ru --device cpu --data-dir ./data
bookvoice backend install kokoro-82m-en --device mps --data-dir ./data
bookvoice backend install silero-v3-tts-en --device cpu --accept-license --data-dir ./data
bookvoice backend install xtts-v2 --device mps --accept-license --data-dir ./data
bookvoice backend install ruaccent --device cpu --data-dir ./data
```

Для NVIDIA используется `--device cuda`, для AMD/Linux — `--device rocm`.
F5-TTS Russian v2 распространяется по некоммерческой лицензии CC-BY-NC-4.0,
поэтому её принятие требуется явно. В текущем P0 у F5 есть один встроенный
голос `Nature`, у Silero — все 29 голосов `v5_cis_base`; загрузка пользовательского
референса для этих двух движков пока не включена.

CosyVoice 3 требует официальный checkout с submodules и Python 3.10. После подготовки окружения:

```bash
bookvoice backend configure cosyvoice3-0.5b /path/to/cosyvoice/.venv/bin/python --device rocm --data-dir ./data
```

После подключения backend-а перезапустите приложение. В WebUI загрузите WAV/FLAC/MP3-референс с подтверждением права на голос — для персонажей появятся комбинации референса со всеми установленными моделями.

---

## English

BookVoice is a local, restart-safe pipeline for preparing ebooks and producing
audiobooks with multiple TTS engines.

The current P0 release can:

- import TXT, FB2, EPUB, and basic RTF documents;
- remove tables of contents and front/back matter from the narration script;
- store normalized documents and small narration segments atomically on disk;
- detect dialogue and assign lines to speakers with deterministic heuristics;
- edit segments, characters, voice preview phrases, and pronunciation rules;
- run restart-safe background synthesis with Qwen3-TTS, F5-TTS Russian v2,
  Silero TTS, Kokoro, and other configured backends;
- reuse validated WAV files when the text, voice, engine, dictionary, and
  accentor hashes match;
- synthesize one chapter, a chapter range, or an entire book on CPU or GPU;
- normalize mixed audio to mono 48 kHz PCM 16-bit and assemble chapters and a
  final audiobook automatically;
- provide a local WebUI and JSON API.

### Installation and launch

Python 3.11 or newer is required. FFmpeg is recommended for audio conversion
and MP3 export.

Automatic setup on Linux and macOS:

```bash
./scripts/setup-venv.sh
# Include test/development dependencies:
./scripts/setup-venv.sh --dev
```

On Windows, run in PowerShell:

```powershell
.\scripts\setup-venv.ps1
# Include test/development dependencies:
.\scripts\setup-venv.ps1 -Dev
```

The scripts reuse an existing `.venv`. Set `BOOKVOICE_PYTHON` to choose a
specific Python executable or `BOOKVOICE_VENV` to change the environment path.

Manual setup:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
bookvoice serve --data-dir ./data
```

Open <http://127.0.0.1:8765>. The service deliberately listens on the loopback
interface only.

### macOS application launcher

After installing BookVoice, create an application available from Finder and
Spotlight:

```bash
chmod +x macos/install-bookvoice-app.sh macos/launch-bookvoice.sh
./macos/install-bookvoice-app.sh
```

`BookVoice.app` is installed in `~/Applications` by default. To install it in
the system Applications folder, run:

```bash
sudo ./macos/install-bookvoice-app.sh /Applications
```

The launcher starts the server in the background, waits until it is ready, and
opens the WebUI. Reopening it focuses the running WebUI instead of starting a
second server. Logs are stored in `data/logs/bookvoice-webui.log`.

### Project data

Each imported book is stored in `data/projects/<project-id>/`. JSON and JSONL
files are the portable source of truth, while SQLite stores the job queue and
indexes. TTS models and accentors run in isolated Python environments and are
not loaded into the WebUI process.

The entire `data/` directory is excluded from Git. It may contain copyrighted
books, voice samples, generated audio, downloaded model weights, and local
configuration. Do not force-add it to a repository.

### Installing speech models

```bash
bookvoice backend list --data-dir ./data
bookvoice backend install qwen3-tts-0.6b-base --device mps --data-dir ./data
bookvoice backend install f5-tts-russian-v2 --device mps --accept-license --data-dir ./data
bookvoice backend install silero-v5-tts-ru --device cpu --data-dir ./data
bookvoice backend install kokoro-82m-en --device mps --data-dir ./data
bookvoice backend install silero-v3-tts-en --device cpu --accept-license --data-dir ./data
bookvoice backend install xtts-v2 --device mps --accept-license --data-dir ./data
bookvoice backend install ruaccent --device cpu --data-dir ./data
```

Use `--device cuda` for NVIDIA and `--device rocm` for AMD on Linux. Model
licenses differ; review and accept the applicable license before downloading or
redistributing model weights.

### Development

```bash
pip install -e '.[dev]'
pytest -q
```

BookVoice source code is licensed under AGPL-3.0-or-later as declared in
`pyproject.toml`. Third-party models retain their own licenses.
