# Язык реализации, библиотеки, runtime и TTS-модели

Статус: техническое решение v0.1  
Дата среза: 8 августа 2026 г.

## 1. Краткое решение

- Основной язык P0–P1: **Python 3.11** (`>=3.11,<3.13` на первом этапе).
- API и orchestration: FastAPI, Pydantic 2, SQLAlchemy 2, SQLite/WAL, asyncio/AnyIO.
- WebUI: TypeScript, React, Vite, TanStack Query и виртуализированный табличный редактор.
- Основной ML runtime на Linux: PyTorch, с отдельными окружениями/образами для CPU, NVIDIA CUDA и AMD ROCm.
- Apple Silicon: MLX/MLX-Audio как приоритетный TTS runtime; PyTorch MPS — fallback и диагностический путь.
- CPU fallback: ONNX Runtime для совместимых моделей и RHVoice как быстрый отдельный движок без клонирования.
- Основные кандидаты TTS P0: **Qwen3-TTS Base** и **Chatterbox Multilingual V3**; оба должны пройти собственный RU/EN benchmark на целевом железе.
- Быстрый fallback P0: **RHVoice** для CPU и аварийного/чернового режима, с отдельным анализом GPL и лицензий голосов.
- CosyVoice 3 — сильный P1-кандидат; XTTS v2 — полноценный опциональный P0 backend для личного некоммерческого использования.
- Английский словарь P0: CMUdict. Русский: bake-off Silero Stress/RUAccent + пользовательский словарь.

## 2. Язык реализации

### 2.1. Python 3

Python используется для:

- импортёров книг и текстового pipeline;
- API, очереди и файловой модели проекта;
- NLP, словарей, LLM- и TTS-адаптеров;
- audio QC и сборочного orchestration;
- тестов и миграций.

Начальный диапазон `>=3.11,<3.13` выбран из-за совместимости ML-зависимостей, а не из-за ограничений ядра приложения. Обновление до более нового Python выполняется после прохождения матрицы всех worker-окружений. Точная версия фиксируется `uv.lock`.

Правила:

- новые компоненты пишутся на Python, пока профилирование не покажет реальную проблему;
- CPU-intensive обработка сначала переносится в NumPy/SciPy/Rust-backed библиотеки или отдельный процесс;
- Rust/C++ допускаются для горячих циклов, безопасного парсинга, native runtime bridge и аппаратных адаптеров;
- бизнес-правила, форматы проекта и определение говорящих не дублируются в native-коде;
- внешние GPL-движки предпочтительно вызываются как отдельные исполняемые процессы, а не линкуются в ядро.

### 2.2. TypeScript

TypeScript используется только для браузерного UI. В нём не хранится источник истины и не выполняется необратимое преобразование книги. Все изменения проходят через версионированный API и сначала фиксируются сервером на диске.

### 2.3. Rust/C++ — только по необходимости

Допустимые причины:

- доказанный profiler-ом bottleneck;
- интеграция с MLX/Core ML/ggml/ONNX/нативным аудио;
- библиотека уже предоставляет стабильный native API;
- sandboxed импорт потенциально опасных контейнеров.

Для расширений Python предпочтителен PyO3/maturin. Самописный C ABI допускается только с отдельными fuzz/property tests.

## 3. Процессная архитектура runtime

```text
WebUI (React/TypeScript)
        │ HTTP + WebSocket
Core service (Python/FastAPI, без torch)
        │ local worker protocol
        ├─ text-analysis worker
        ├─ tts-pytorch-cpu worker
        ├─ tts-pytorch-cuda worker
        ├─ tts-pytorch-rocm worker
        ├─ tts-mlx worker (Apple Silicon)
        ├─ tts-onnx worker
        └─ external engines (RHVoice/FFmpeg/Calibre)
```

`torch`, ROCm, CUDA и модельные библиотеки не входят в окружение Core service. Каждый worker:

- имеет отдельный `pyproject.toml`/`uv.lock` или контейнерный image digest;
- проходит `healthcheck` и возвращает реальные device/runtime/model versions;
- общается через локальный Unix socket или loopback с одноразовым токеном;
- не имеет права напрямую менять манифесты проекта;
- получает задание и пишет артефакт во временный каталог;
- может аварийно завершиться без повреждения проекта;
- имеет лимит RAM/VRAM, таймаут, cancel и явный `release_model`.

Это позволяет устанавливать несовместимые CUDA и ROCm wheels и обновлять один движок без миграции всего приложения.

## 4. Основные библиотеки

Таблица фиксирует назначение, а не вечную привязку к версии. Конкретные версии и hashes закрепляются lockfiles после прототипирования.

### 4.1. Core и API

| Область | Выбор | Назначение |
|---|---|---|
| Package/env | `uv` | Python versions, lockfiles, воспроизводимые отдельные worker environments |
| API | `FastAPI` + `uvicorn` | локальный REST/WebSocket API, OpenAPI |
| Схемы | `Pydantic v2` | валидация API, JSON и capability manifests |
| БД | stdlib `sqlite3` или `SQLAlchemy 2` | SQLite WAL, задачи, индекс и транзакции |
| Миграции | `Alembic` | только индекс/служебная БД; файлы проекта имеют собственные schema migrations |
| Async | `asyncio` + `AnyIO` | процессы, sockets, WebSocket, cancellation |
| HTTP | `httpx` | локальные/опциональные удалённые LLM и TTS adapters |
| CLI | `Typer` | headless commands и диагностика |
| Retry | `tenacity` | ограниченные повторы только для классифицированных transient errors |
| Logs | stdlib `logging` + `structlog` | JSON logs и correlation IDs |
| Tests | `pytest`, `pytest-asyncio`, `Hypothesis` | unit/integration/property tests |

Не вводить Celery, Redis, Kafka, PostgreSQL, Kubernetes и систему аккаунтов в P0–P1.

### 4.2. Импорт документов

| Формат/задача | Выбор | Примечание |
|---|---|---|
| EPUB | `EbookLib` + `lxml` | EPUB container/spine/metadata; DOM очищается собственными правилами |
| FB2 | `lxml` + `defusedxml` policy | FB2 — XML; сохранять sections, titles, poems, epigraphs и notes |
| HTML | `lxml.html`/`BeautifulSoup4` | структура и очистка без исполнения JS |
| TXT | stdlib + `charset-normalizer` | BOM/encoding detection с ручным override |
| RTF | `striprtf` как стартовый адаптер | сложные RTF тестировать; fallback через LibreOffice/Calibre |
| DOCX | `python-docx` | P1; стили заголовков и порядок блоков |
| MOBI/AZW3 | Calibre `ebook-convert` subprocess | P1; опциональная внешняя зависимость, DRM не обходится |
| PDF | `pypdf`/`pdfplumber` | P1, только текстовый PDF; layout confidence и предпросмотр |
| OCR | отдельный adapter | P1/P2; движок выбирается после языкового benchmark |

Весь XML/ZIP импорт должен иметь лимиты размера, глубины, числа файлов и коэффициента распаковки.

### 4.3. Текст и NLP

| Задача | Выбор | Роль |
|---|---|---|
| Unicode | stdlib `unicodedata`, `regex` | NFC, grapheme-aware правила и script detection |
| RU token/sentence baseline | `razdel` + собственные книжные правила | быстрый baseline; кавычки/диалоги обрабатываются отдельной грамматикой |
| RU morphology | `pymorphy3`/OpenCorpora | lemma, POS, features для омографов и атрибуции |
| EN tokenization/POS | `spaCy` small pipeline либо Stanza worker | POS/dependencies для heteronyms и attribution; выбрать по benchmark/size |
| Language ID | `lingua-py` baseline + script/rule features | короткие spans требуют confidence и ручного подтверждения |
| JSON Schema | `jsonschema` | LLM outputs и переносимые форматы |
| Fuzzy remap | `rapidfuzz` | перенос устойчивых ID/правок после изменения текста |

Не использовать один универсальный sentence tokenizer для всех языков. Пунктуационные профили RU/EN/ES/ZH являются версионированными компонентами.

### 4.4. Аудио

| Задача | Выбор | Роль |
|---|---|---|
| Decode/encode/concat | FFmpeg/ffprobe subprocess | каноническая конвертация и M4B/MP3/chapters |
| PCM I/O | `soundfile` + NumPy | WAV/FLAC и массивы без лишней зависимости от ML runtime |
| DSP | SciPy | resampling/filters только при необходимости |
| Loudness | `pyloudnorm` + FFmpeg loudnorm | измерение и финальная нормализация |
| Анализ | `librosa` как опциональный QC dependency | F0, spectral/audio features; не нужен Core service |
| Метаданные | `mutagen` | чтение/проверка MP3/MP4 tags; запись финала желательно через FFmpeg |
| ASR QC | `faster-whisper`, `whisper.cpp` или MLX Whisper adapter | P1; выбирается по hardware profile |

Рабочий мастер хранится PCM WAV/FLAC. MP3/AAC создаются только при экспорте; повторное кодирование lossy chunks запрещено.

### 4.5. WebUI

| Область | Выбор |
|---|---|
| Framework | React + TypeScript + Vite |
| Server state | TanStack Query |
| Tables/lists | TanStack Table + virtualization |
| Forms/schema | React Hook Form + сгенерированные OpenAPI types |
| Styling | CSS variables + небольшой component layer; без зависимости бизнес-логики от UI kit |
| Waveform | wavesurfer.js либо лёгкий custom canvas adapter |
| Tests | Vitest + Testing Library; Playwright для ключевых end-to-end потоков |

## 5. Аппаратные runtime P0

| Профиль | Основной runtime | Резервный путь | Замечания |
|---|---|---|---|
| CPU x86_64/ARM64 | PyTorch CPU или ONNX Runtime CPU | RHVoice | Большие autoregressive TTS могут быть слишком медленными; UI обязан показывать benchmark/RTF |
| NVIDIA Linux | PyTorch CUDA | ONNX Runtime CUDA для совместимых моделей | Отдельный image/lock; проверять VRAM до загрузки |
| AMD Linux | PyTorch ROCm | ONNX Runtime MIGraphX только после отдельного spike | ONNX Runtime помечает старый ROCm EP deprecated; P0 не должен зависеть от него |
| Apple Silicon | MLX/MLX-Audio | PyTorch MPS, затем CPU | MLX-порт модели валидируется относительно upstream по качеству, не только скорости |

Официальные источники подтверждают PyTorch ROCm на Linux и MPS для Apple; ONNX Runtime перечисляет AMD MIGraphX, CUDA, CoreML и CPU, при этом старый AMD ROCm EP отмечен как deprecated. [PyTorch ROCm](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-6.4.0/install/3rd-party/pytorch-install.html), [PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html), [ONNX Runtime execution providers](https://onnxruntime.ai/docs/execution-providers/)

Для P0 фиксируется минимум по одной эталонной машине каждого профиля. Успешное `torch.cuda.is_available()` на ROCm или MPS недостаточно: тест должен подтвердить фактическое размещение модели, отсутствие CPU fallback для тяжёлых ops, корректный звук и измеренный RTF.

## 6. TTS-модели

### 6.1. Рекомендуемый shortlist

| Модель | Языки задачи | Клонирование | Управление | Лицензия | Предлагаемый статус |
|---|---|---|---|---|---|
| [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) Base 0.6B/1.7B | RU, EN, ES, ZH и ещё 6 | zero-shot, около 3 с reference; cross-language | natural-language instruction, streaming; отдельные VoiceDesign/CustomVoice variants | Apache 2.0 по upstream | **P0 primary candidate** |
| [Chatterbox Multilingual V3](https://github.com/resemble-ai/chatterbox) 0.5B | RU, EN, ES, ZH и 20+ | zero-shot/cross-language | exaggeration/CFG; встроенный PerTh watermark | MIT по upstream | **P0 primary/secondary candidate** |
| [RHVoice](https://github.com/RHVoice/RHVoice) | RU, US/Scottish EN; другие | нет | speed/pitch/voice, детерминированный | GPL-2.0 engine; голоса имеют отдельные лицензии | **P0 CPU fallback/preview** |
| [CosyVoice 3](https://github.com/FunAudioLLM/CosyVoice) 0.5B | RU, EN, ES, ZH и др. | zero-shot и cross-lingual | instruction/emotion, streaming | Apache 2.0 repo; проверить конкретные weights | **P1 candidate**, можно прототипировать в P0 bake-off |
| [XTTS v2](https://huggingface.co/coqui/XTTS-v2) | RU, EN, ES, ZH и ещё 13 | zero-shot/cross-language | speed/temperature и sampling | Coqui Public Model License | **P0 optional, non-commercial mode** |

### 6.2. Qwen3-TTS

Upstream заявляет десять языков — китайский, английский, японский, корейский, немецкий, французский, русский, португальский, испанский и итальянский — а также voice cloning, voice design, natural-language voice control и streaming. Код и семейство опубликованы под Apache 2.0. [Официальный репозиторий](https://github.com/QwenLM/Qwen3-TTS)

Семейство следует разделять в UI:

- `Base` — zero-shot cloning по reference audio/text; основной кандидат для пользовательских голосов;
- `CustomVoice` — преднастроенные голоса и instruction control;
- `VoiceDesign` — создание голоса по описанию; P1, не подмена consent-based cloning;
- 0.6B — приоритет для ограниченной VRAM/Apple/скорости;
- 1.7B — кандидат максимального качества после benchmark.

Плюсы: полный набор требуемых языков, Apache 2.0, короткий reference, управление стилем, официальный Python inference, MLX-порты. Риски: autoregressive hallucination/repetition, качество русских ударений, требования VRAM, различия upstream и quantized/MLX ports. Любой порт имеет собственный artifact manifest и regression test.

### 6.3. Chatterbox Multilingual V3

Официальная документация заявляет 23+ языка, включая русский, английский, испанский и китайский, zero-shot cloning и MIT-лицензию. V3 имеет 500M параметров и встроенную маркировку PerTh. [Репозиторий](https://github.com/resemble-ai/chatterbox), [описание языков и лицензии](https://www.resemble.ai/learn/models/chatterbox-multilingual)

Плюсы: одна модель покрывает все целевые языки, permissive license, небольшой относительно конкурентов размер, cross-language cloning, watermark. Риски: встроенная маркировка должна быть сохранена; нужно проверить доступность offline detector, качество длинных RU-сегментов, ROCm и соответствие MLX-порта upstream.

### 6.4. RHVoice

RHVoice — компактный статистический синтезатор с русским и английским, Linux/Windows и небольшими голосовыми моделями. Сам проект прямо отмечает высокую разборчивость, но меньшую естественность относительно современных систем. [Официальный репозиторий](https://github.com/RHVoice/RHVoice)

Назначение:

- быстрый CPU preview и доступный baseline;
- аварийный fallback при отсутствии подходящего GPU;
- тест нормализации/словаря без дорогой генерации;
- не использовать как эталон качества P1 naturalness.

GPL-2.0 и лицензии отдельных голосов требуют отдельного решения по распространению. Наиболее безопасная начальная интеграция — внешний subprocess/optional install с notices, но юридический аудит всё равно обязателен.

### 6.5. CosyVoice 3

Официальный репозиторий заявляет девять распространённых языков, включая русский, английский и испанский, а также cross-lingual zero-shot cloning и Apache-2.0 codebase. [Официальный репозиторий](https://github.com/FunAudioLLM/CosyVoice)

Это сильный кандидат по naturalness и controllability, но P0-риск выше из-за более сложного deployment stack и необходимости отдельно доказать ROCm/MLX/CPU пути. В P0 его можно включить в model bake-off, но не делать единственным движком.

### 6.6. XTTS v2

XTTS v2 поддерживает 17 языков, включая RU/EN/ES/ZH, и cross-language voice cloning. Модель распространяется по Coqui Public Model License, поэтому не должна быть bundled/default для сценария, который может стать коммерческим. [Карточка модели](https://huggingface.co/coqui/XTTS-v2/blob/main/README.md)

Назначение — полноценный вариант P0 для личного некоммерческого использования, compatibility adapter и сравнительный baseline. CPML ограничивает не только использование весов, но и коммерческое использование результатов; поэтому открытый исходный код приложения сам по себе не снимает ограничение. UI обязан получить явное согласие с CPML до загрузки, показывать режим `non-commercial only` рядом с движком и включать ссылку на лицензию в отчёт экспорта. Веса не включаются в дистрибутив приложения и загружаются пользователем из `coqui/XTTS-v2`.

### 6.7. Kokoro и русский язык

Официальный Kokoro-82M остаётся привлекательным благодаря размеру 82M, Apache-2.0 и быстрым ONNX/MLX реализациям, но официальный набор голосов не содержит русского. [Официальная карточка/voices](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md)

Найден [igorshmukler/kokoro-ruslan](https://github.com/igorshmukler/kokoro-ruslan) — training pipeline для корпуса RUSLAN с MPS/CUDA/CPU, MFA alignment и inference из обученного checkpoint. Однако на дату исследования:

- это pipeline обучения, а не готовый поддерживаемый русский model package;
- в репозитории нет стабильного релиза производственных весов/голосов;
- лицензионный раздел говорит об educational/research use и предлагает связаться по commercial usage, но не содержит достаточно ясной стандартной лицензии для дистрибуции;
- не подтверждены production-grade русский G2P, обработка омографов, пользовательский лексикон, качество и стабильность длинной книги;
- название Kokoro не означает совместимость checkpoint/phone set с официальным Kokoro v1.0 runtime.

Поэтому `kokoro-ruslan` получает статус **P2 research spike**, а не P0/P1 backend. Он может стать вариантом после появления или самостоятельного получения весов, аудита лицензии корпуса/кода/весов и прохождения общего RU benchmark.

Для английского официальный Kokoro остаётся сильным **P1 fast preview candidate**. Misaki поддерживает inline phoneme notation, изменяемый English lexicon и espeak fallback для OOD. [Misaki](https://github.com/hexgrad/misaki) В sherpa-onnx Kokoro имеет отдельные `tokens`, `lexicon` и `espeak-ng-data`, что удобно для CPU/ONNX deployment. [sherpa-onnx example](https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/offline-tts.py)

Не следует подавать русскую кириллицу в English Kokoro через транслитерацию и называть это русской поддержкой: voice/acoustic model не обучена русской фонетике. Близкий по deployment-профилю, но **не Kokoro**, вариант — Vosk-TTS Russian/VITS с ONNX и большим pronunciation dictionary; его можно отдельно оценить как быстрый RU CPU backend.

### 6.8. Не включать в основной P0 shortlist

| Модель/движок | Причина |
|---|---|
| Kokoro official | Быстрый и качественный, но не закрывает русский; P1 English/Spanish/Chinese preview |
| kokoro-ruslan | Пока training/research pipeline без готового проверенного model package и ясной лицензии; P2 spike |
| MMS-TTS Russian | Нет voice cloning; вес `facebook/mms-tts-rus` помечен CC BY-NC 4.0 |
| Piper/Piper1 | Отличный CPU-класс, но актуальный fork и интеграция GPL, а лицензии каждого voice model нужно проверять; оценить рядом с RHVoice |
| Fish Speech | Сильные cloning/quality возможности, но code/weights используют Fish Audio Research License; не permissive default |
| F5-TTS | Основной upstream не является надёжным готовым RU/EN/ES/ZH пакетом; многие weights имеют отдельные ограничения |
| OpenVoice/GPT-SoVITS | Полезны для voice conversion/cross-language экспериментов, но не лучший единый P0 TTS для русского книжного текста |

### 6.9. Совместимость русских моделей с акцентором

Наличие русского языка в model card не означает, что TTS понимает разметку
ударений. Безопасными считаются только модели, для которых карточка или штатный
frontend прямо задаёт формат. Базовый формат RUAccent — `+` непосредственно
перед ударной гласной (`з+амок`, `зам+ок`).

| Модель на Hugging Face | Передача ударения | Голоса / клонирование | Лицензия | Решение |
|---|---|---|---|---|
| [Misha24-10/F5-TTS_RUSSIAN](https://huggingface.co/Misha24-10/F5-TTS_RUSSIAN) (`F5TTS_v1_Base_v2` и `accent_tune`) | Нативный `+`; автор прямо рекомендует RUAccent, обе новые версии обучены на полностью размеченном тексте | zero-shot reference / voice cloning | CC BY-NC 4.0 | **P0 первый кандидат для bake-off**; не bundle, явный non-commercial режим |
| [frappuccino/dialogs-ru-vits2](https://huggingface.co/frappuccino/dialogs-ru-vits2) | Нативный `+` в 73-символьном vocabulary; штатный frontend уже интегрирует RUAccent | 3 голоса, 13 эмоций; произвольного cloning нет | OpenRAIL | **P0/P1 expressive candidate**; особенно для реплик персонажей |
| [utrobinmv/tts_ru_free_hf_vits_low_multispeaker](https://huggingface.co/utrobinmv/tts_ru_free_hf_vits_low_multispeaker) | Нативный `+`; model card содержит полный пример с RUAccent | 2 фиксированных голоса; 15.1M; PyTorch/Transformers/ONNX | Apache 2.0 | **P0 быстрый CPU/ONNX baseline** |
| [Dimitrius174/silero-v5-tts-ru](https://huggingface.co/Dimitrius174/silero-v5-tts-ru) | Нативный `+`; встроенный accentor можно отключить при внешнем RUAccent | 29 фиксированных голосов; заявлен быстрый CPU inference | MIT по карточке | **P0 CPU baseline**, но качество обязательно сравнить вслепую |
| [nakash1987/subly-ru-tts](https://huggingface.co/nakash1987/subly-ru-tts) | Не подавать `+` в акустическую модель: штатный путь `RUAccent → rule-based G2P → IPA → StyleTTS2` | один голос Natasha, reference задаёт стиль | CC BY 4.0 | **P1 Apple/Core ML candidate**, CPU-only по карточке |
| [TeraTTS/*-g2p-vits](https://huggingface.co/TeraTTS) | Демонстрационный Space использует RUAccent перед G2P/ONNX | несколько отдельных одноголосых ONNX checkpoints | у model repos нет достаточной ясной карточки | **Research only** до аудита лицензии и frontend-а |

Для F5-TTS нужно сравнить `Base_v2` и `Base_accent_tune` на одном наборе
омографов, имён, чисел и длинных реплик. Это единственный найденный кандидат,
который одновременно прямо документирует RUAccent-совместимую разметку и
клонирование голоса, поэтому он имеет наивысший приоритет интеграции.

`Qwen3-TTS`, `CosyVoice`, `XTTS v2`, стандартный `Kokoro` и найденные
мультиязычные Chatterbox-модели не документируют `+` как управляющий токен
русского ударения. Для них `+` и combining acute нельзя передавать напрямую:
адаптер оставляет только безопасное восстановление `ё`, пользовательское
respelling и обычный текст. В частности, наблюдавшееся произнесение плюса в
Qwen3-TTS является ожидаемой несовместимостью frontend-а, а не ошибкой RUAccent.

Отдельный [RUAccent-stressed-encoder](https://huggingface.co/ruaccent/RUAccent-stressed-encoder)
не является TTS-моделью. Это char-level encoder для будущего обучения или
дообучения собственного TTS, понимающего `+`; подключить его к произвольной
готовой акустической модели без совместного обучения нельзя.

Исключение из shortlist не означает запрет адаптера. Plugin/backend может быть установлен пользователем, если capability manifest и лицензия корректны.

## 7. Словари и language frontend

Подробный обзор находится в [LEXICON_RESEARCH.md](LEXICON_RESEARCH.md).

### P0

| Язык | Компонент | Назначение |
|---|---|---|
| English US | CMUdict | ARPAbet pronunciation + lexical stress; bundled с license notice |
| Russian | Silero Stress или RUAccent после bake-off | контекстное ударение, омографы, `е/ё` |
| Russian morphology | pymorphy3 + OpenCorpora-derived data | POS/lemma/features; не источник нормативной фонетики |
| Все | project/user lexicon | authoritative overrides, names, phrases, abbreviations |
| Все | engine compiler | IPA/ARPAbet/stress → SSML/phonemes/respelling конкретного TTS |

Словари не должны напрямую менять `source_text`. Результаты хранятся в `tts_text` и transformation trace. Если модель не принимает внешние фонемы, adapter использует безопасное respelling или сообщает, что правило невозможно передать без деградации.

### English: pronunciation, stress and prosody

Для английского нет точного аналога русского акцентора как единственного
обязательного прохода. Лексическое ударение является частью произношения:
CMUdict хранит ARPAbet-варианты и помечает гласные `0` (без ударения), `1`
(основное) и `2` (вторичное). Проектный словарь должен позволять выбрать
вариант для имени, топонима или омографа, но передавать ARPAbet/IPA можно
только backend-у, который явно принимает фонемный ввод.

Рекомендуемый P1 pipeline: CMUdict (`en-US`) → fallback G2P через eSpeak NG
→ пользовательские overrides → backend-specific compiler. eSpeak NG имеет
расширяемые pronunciation rules/dictionary, знаки primary/secondary stress,
пауз и фонемное представление, поэтому подходит как детерминированный frontend,
но не как источник художественной интонации.

Интонация, темп, эмоция и смысловое выделение относятся к просодии уровня
фразы. Их нужно хранить отдельно от словарной транскрипции в scene/delivery
profile и передавать только моделям с документированным управлением. Например,
в Qwen3-TTS instruction control есть у вариантов 1.7B VoiceDesign и CustomVoice;
используемый 0.6B Base предназначен прежде всего для клонирования и не заявляет
instruction control. Поэтому вставлять IPA, SSML или произвольные inline-теги
в текст Base-модели нельзя: неизвестная разметка может быть озвучена буквально.

Источники: [CMUdict tools и формат ударений](https://github.com/cmusphinx/cmudict-tools/blob/master/README.md),
[eSpeak NG dictionaries](https://github.com/espeak-ng/espeak-ng/blob/master/docs/dictionary.md),
[eSpeak NG suprasegmentals](https://github.com/espeak-ng/espeak-ng/blob/master/docs/phonemes.md),
[Qwen3-TTS model capabilities](https://github.com/QwenLM/Qwen3-TTS#released-models-description-and-download).

## 8. LLM и ASR как вспомогательные runtime

### LLM

Core интегрируется с OpenAI-compatible HTTP API. Конкретная LLM не является обязательной зависимостью P0: rule-based pipeline работает без неё. Локальные серверы (llama.cpp/Ollama/vLLM и аналоги) находятся за одним adapter и не встраиваются в Core.

### ASR

P1 ASR используется только для QC:

- обнаружение пропусков, повторов и галлюцинаций;
- примерное сравнение TTS-текста с аудио;
- автотранскрипция voice reference.

ASR не определяет нормативность ударения надёжно и не заменяет listening review. Для переносимости предпочтителен Whisper-compatible adapter с реализациями faster-whisper/whisper.cpp/MLX.

## 9. Версионирование и supply chain

Каждый backend manifest содержит:

```yaml
backend_id: qwen3-tts-pytorch-rocm
backend_version: 1
python: "3.11.x"
runtime:
  name: pytorch
  version: exact-version
  accelerator: rocm
  accelerator_version: exact-version
model:
  repo: Qwen/Qwen3-TTS-12Hz-0.6B-Base
  revision: immutable-commit
  sha256_manifest: "..."
license:
  code: Apache-2.0
  weights: Apache-2.0
capabilities:
  languages: [ru-RU, en-US, es-ES, zh-CN]
  voice_cloning: true
  phoneme_input: false
```

Требования:

- запрещены mutable `main`/`latest` в release profile;
- hashes весов и контейнеров проверяются;
- код, weights, voices и словари имеют отдельные license fields;
- загрузка модели показывает размер, источник и лицензию;
- telemetry внешних библиотек выключена;
- optional backend не может менять Core dependencies.

### 9.1. Источники весов и Model Registry

**Hugging Face Hub является основным источником весов**, потому что предоставляет model cards, license metadata, immutable revisions, version-aware cache, докачку и стандартную Python-библиотеку `huggingface_hub`. Загрузка выполняется через `snapshot_download()`/`hf_hub_download()`, а не самостоятельно собранные `resolve/main` URL. Официальная библиотека поддерживает полный commit hash в `revision`, фильтры `allow_patterns`/`ignore_patterns` и предварительную оценку через `dry_run`. [Документация загрузки](https://huggingface.co/docs/huggingface_hub/guides/download)

Hugging Face — не единственный разрешённый источник:

| Источник | Роль |
|---|---|
| Hugging Face Hub | default для Qwen3-TTS, Chatterbox, XTTS и проверенных производных форматов |
| ModelScope | официальный/резервный upstream для моделей Alibaba, когда он указан авторами |
| GitHub Releases/официальный package repository | RHVoice, словари и небольшие runtime assets |
| Локальный каталог/архив | air-gapped установка и пользовательские fine-tunes |
| Произвольный URL | не поддерживается в P0 из-за отсутствия доверенного manifest и provenance |

Зеркало не выбирается автоматически только потому, что основной Hub недоступен. Для каждого зеркала заранее фиксируются одинаковая logical model version, список файлов и hashes. Если эквивалентность не доказана, это отдельный model artifact.

### 9.2. Манифест загрузки

Registry хранится в подписанном/версионированном файле приложения и содержит не только `repo_id`:

```yaml
artifact_id: xtts-v2-official
display_name: XTTS v2
source:
  provider: huggingface
  repo_id: coqui/XTTS-v2
  revision: <full-immutable-commit-sha>
files:
  allow_patterns:
    - config.json
    - vocab.json
    - model.pth
    - speakers_xtts.pth
  expected:
    - path: model.pth
      sha256: <verified-sha256>
license:
  id: coqui-public-model-license-1.0.0
  url: https://coqui.ai/cpml.txt
  usage_class: non-commercial-only
  acceptance_required: true
security:
  trust_remote_code: false
  pickle_allowed: true
  pickle_reason: upstream XTTS artifact required by audited adapter
```

Commit hashes и file hashes заполняются только после аудита конкретного release; `main`, короткий SHA и floating tag запрещены в release registry.

### 9.3. Процесс установки модели

1. Registry получает metadata и выполняет `dry_run`: список/размер файлов и наличие revision.
2. UI показывает источник, размер загрузки и распаковки, лицензию, ограничения, поддерживаемые языки/устройства и требуемое свободное место.
3. Для gated/restricted модели пользователь принимает условия на странице владельца и, если требуется, вводит read-only token. Hugging Face указывает, что доступ к gated model выдаётся конкретному пользователю и требует аутентификации. [Gated models](https://huggingface.co/docs/hub/models-gated)
4. Файлы скачиваются в staging/cache с поддержкой resume; проект и готовая модель не видят частичный snapshot.
5. Проверяются commit, размеры, SHA-256, допустимые имена/типы, license files и обязательная структура.
6. Выполняются offline load и короткий smoke synthesis без `trust_remote_code`.
7. Только после проверки snapshot атомарно регистрируется как installed.
8. Неудачная установка сохраняет диагностический отчёт и может безопасно продолжиться; staging доступен для управляемой очистки.

### 9.4. Кэш и offline-режим

- Кэш моделей находится в настраиваемом каталоге приложения, а не внутри проекта книги.
- Несколько backend-ов ссылаются на один immutable snapshot, если формат действительно общий.
- MLX/ONNX/quantized conversion — отдельные производные artifacts со своим source revision, converter version, parameters и hashes.
- Проект хранит только `artifact_id` и revision, а не абсолютный путь машины.
- Есть режим `local_files_only` и экспорт/import manifest для переноса весов на air-gapped машину.
- UI показывает занятое место по модели и безопасно удаляет только snapshot, не используемый активным заданием; готовое аудио и проекты при этом не удаляются.
- Обновление модели никогда не происходит автоматически во время проекта. Новая revision устанавливается рядом и явно переводит затронутые сегменты в `stale` только после выбора пользователя.

### 9.5. Безопасность весов

Предпочтительный формат — `safetensors`. Pickle/PyTorch `.pt`/`.pth` может выполнять опасную десериализацию; Hugging Face также рекомендует доверенные организации/commits и предоставляет pickle scanning, но сканирование Hub не заменяет локальную allowlist. [HF Pickle Scanning](https://huggingface.co/docs/hub/security-pickle)

Политика P0:

- `trust_remote_code=false` по умолчанию и в bundled registry;
- исполняемые `.py`, native libraries и model code не скачиваются из случайного model repo;
- pickle запрещён, кроме явно перечисленного официального artifact-а, необходимого конкретному audited adapter-у (например, XTTS v2);
- загрузка pickle происходит только в изолированном worker-процессе;
- токены хранятся в системном keychain, не в проекте, логах или manifest;
- принимаются только read-only tokens минимального scope;
- model card license metadata является подсказкой, но registry фиксирует проверенный license document; Hugging Face отдельно напоминает пользователям проверять и соблюдать лицензию модели. [Licenses](https://huggingface.co/docs/hub/repositories-licenses)

### 9.6. Предварительная карта источников

| Модель | Основной источник | Альтернатива | Bundling |
|---|---|---|---|
| Qwen3-TTS Base/CustomVoice/VoiceDesign | официальный Qwen repository на Hugging Face, точный commit | официальный ModelScope | веса скачиваются после выбора; не в installer |
| Chatterbox Multilingual V3 | официальный Resemble AI repository на Hugging Face, точный commit | GitHub указывает актуальный upstream | скачивание после выбора |
| XTTS v2 | [`coqui/XTTS-v2`](https://huggingface.co/coqui/XTTS-v2), точный commit | отсутствует автоматический fallback | только после принятия CPML; non-commercial mode |
| CosyVoice 3 | официальный FunAudioLLM Hugging Face/ModelScope artifact | второй официальный Hub после проверки эквивалентности | P1/experimental download |
| MLX-порты | проверенный `mlx-community` artifact | локальная воспроизводимая конвертация upstream | отдельный artifact, не считать идентичным upstream |
| RHVoice | официальный package/voice repository или GitHub release | системный package manager | лицензия проверяется отдельно для engine и каждого voice |

## 10. План технического выбора

### Spike A — четыре аппаратных профиля

Qwen3-TTS 0.6B Base и Chatterbox Multilingual V3 запускаются на:

1. CPU x86_64;
2. NVIDIA CUDA;
3. AMD Linux/ROCm;
4. Apple Silicon/MLX.

Измеряются install success, peak RAM/VRAM, warm/cold start, RTF, стабильность 1 000 сегментов и идентичность capability behavior.

### Spike B — качество RU/EN

Набор включает рассказчика, диалоги, эмоции, имена, омографы, числа, сокращения и иноязычные вставки. Сравниваются:

- intelligibility/ASR consistency;
- слышимые ошибки произношения;
- speaker similarity;
- naturalness и стабильность тембра;
- repetition/hallucination/truncation rate;
- чувствительность к длине сегмента;
- воспроизводимость seed.

### Spike C — лицензии и packaging

Для каждого кандидата фиксируются лицензии code/weights/tokenizer/vocoder/voices, NOTICE, commercial-use status и возможность offline redistribution. Модель без однозначного результата не может быть default/bundled.

### Gate P0

Основным становится не «самая впечатляющая демо-модель», а кандидат, который:

- проходит RU и EN quality threshold;
- работает минимум на CUDA и ROCm;
- имеет рабочий Apple MLX port либо эквивалентный адаптер;
- не имеет неразрешённых лицензионных вопросов;
- восстанавливается после crash и стабильно генерирует короткие сегменты;
- принимает внешний словарный pipeline хотя бы через безопасный text frontend.

Если один кандидат не проходит все профили, допускается два default backend-а с одинаковым контрактом.

## 11. Источники

- [Qwen3-TTS official repository](https://github.com/QwenLM/Qwen3-TTS)
- [Chatterbox official repository](https://github.com/resemble-ai/chatterbox)
- [Chatterbox Multilingual languages/license](https://www.resemble.ai/learn/models/chatterbox-multilingual)
- [CosyVoice official repository](https://github.com/FunAudioLLM/CosyVoice)
- [XTTS v2 model card](https://huggingface.co/coqui/XTTS-v2/blob/main/README.md)
- [RHVoice official repository](https://github.com/RHVoice/RHVoice)
- [MLX-Audio](https://github.com/Blaizzy/mlx-audio)
- [PyTorch MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html)
- [AMD ROCm — PyTorch installation](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-6.4.0/install/3rd-party/pytorch-install.html)
- [ONNX Runtime execution providers](https://onnxruntime.ai/docs/execution-providers/)
- [CMUdict](https://github.com/cmusphinx/cmudict)
- [Silero Stress](https://github.com/snakers4/silero-stress)
- [RUAccent](https://github.com/Den4ikAI/ruaccent)
