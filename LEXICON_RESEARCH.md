# Исследование словарей произношения для русского и английского TTS

Статус: исследовательская записка v0.1  
Дата среза: 8 августа 2026 г.

## 1. Вывод

Для приложения нужен не один «словарь языка», а композиция источников с явным приоритетом:

1. ручные правила пользователя и проекта;
2. утверждённые варианты конкретной книги/персонажа;
3. контекстное разрешение омографов;
4. словарь произношений или ударённых словоформ;
5. G2P/акцентор для неизвестных слов;
6. собственный frontend выбранной TTS-модели;
7. очередь проверки для неоднозначных и подозрительных слов.

Рекомендация для P0:

- **английский:** встроенный [CMUdict](https://github.com/cmusphinx/cmudict) для `en-US`, пользовательский лексикон и G2P выбранного TTS-движка для OOV; диалект `en-GB` хранить отдельно, не выдавая CMUdict за британский словарь;
- **русский:** пользовательский лексикон как окончательный authority, затем контекстный акцентор. Провести bake-off [Silero Stress](https://github.com/snakers4/silero-stress) и [RUAccent](https://github.com/Den4ikAI/ruaccent); статический словарь использовать как часть акцентора, а не как единственный источник истины;
- **морфология русского:** OpenCorpora может помогать выбирать часть речи и словоформу, но не является готовым словарём произношения;
- **Wiktionary:** полезен как обновляемый дополнительный пакет, но не должен молча смешиваться с permissive core из-за CC BY-SA и неоднородности данных.

## 2. Почему обычного словаря недостаточно

### Русский

Главная проблема — не только отсутствие редких слов, но и выбор произношения по контексту:

- `за́мок` / `замо́к`;
- `му́ка` / `мука́`;
- `сто́ит` / `стои́т`;
- подвижное ударение в разных словоформах;
- обязательное восстановление `ё` там, где исходный текст использует `е`;
- имена, фамилии, топонимы, вымышленные слова и авторская норма.

Следовательно, lookup по строке без контекста не может безопасно выбрать вариант для омографа.

### Английский

Английский лексикон должен учитывать:

- различия `en-US` и `en-GB`;
- несколько нормативных вариантов одного слова;
- heteronyms: `record`, `present`, `read`, `lead`, `minute`;
- имена и заимствования, которых нет в базовом словаре;
- раскрытие сокращений, чисел и символов до фонемизации.

CMUdict может хранить несколько произношений, но сам по себе не выбирает вариант по синтаксическому и смысловому контексту.

## 3. Русские ресурсы

| Ресурс | Что даёт | Лицензия по публичной документации | Применение | Ограничения/проверки |
|---|---|---|---|---|
| [Silero Stress](https://github.com/snakers4/silero-stress) | Ударения, восстановление `ё`, контекстное разрешение омографов; заявлено около 4 млн известных словоформ | MIT | Сильный кандидат на основной P0-акцентор | Документация указывает x86-64 и AVX для примеров; требуется тест ARM64/Apple и аудит состава модели |
| [RUAccent](https://github.com/Den4ikAI/ruaccent) | Словарь + модели омографов, пользовательский `custom_dict`, CPU/CUDA через ONNX Runtime | MIT для системы v1 | Второй кандидат для bake-off; удобный custom dictionary | Словари/веса скачиваются отдельно с Hugging Face — проверить лицензию каждого артефакта и offline packaging |
| [OpenCorpora](https://opencorpora.org/?page=downloads) | Морфологический словарь и частично снятая морфологическая неоднозначность | CC BY-SA 3.0 | POS/lemma/features как признаки для омографов и нормализации | Не является фонемным/орфоэпическим словарём; share-alike и атрибуция требуют отдельного пакета/NOTICE |
| [Русский Викисловарь / Wikimedia dumps](https://dumps.wikimedia.org/backup-index.html) | Ударения, варианты, иногда IPA и сведения о словоформах | Текст обычно CC BY-SA 4.0/GFDL; проверять правила конкретного проекта | Дополнительный обновляемый пакет, поиск редких слов и ручная верификация | Парсинг шаблонов нестабилен; неоднородное покрытие; нельзя терять provenance и условия ShareAlike |
| [stress-russian-books](https://github.com/FreeLanguageTools/stress-russian-books) | Расстановка ударений и `ё` в книгах на основе Wiktionary и грамматического анализа | Проверить код и отдельно данные перед использованием | Полезный reference implementation и источник тестовых идей | Не принимать заявление о качестве без собственного benchmark; возможна наследуемая лицензия словарных данных |

Публичная документация Silero Stress заявляет отдельную обработку омографов, поддержку CPU/GPU и метрики около F1 0,85 на омографах. Это делает его хорошим кандидатом, но числа должны рассматриваться как self-reported до независимого теста. [Источник](https://github.com/snakers4/silero-stress)

RUAccent позволяет отключать/включать словарь и задавать `custom_dict`, что близко к нужной архитектуре overrides. Однако репозиторий сообщает, что модели и словари размещены отдельно; лицензия репозитория не гарантирует автоматически лицензию каждого внешнего файла. [Источник](https://github.com/Den4ikAI/ruaccent)

OpenCorpora распространяет морфологический словарь и корпус под CC BY-SA 3.0. Его следует использовать как лингвистический слой, а не обещать пользователю, что он содержит нормативное произношение. [Скачивания и формат](https://opencorpora.org/?page=downloads)

### 3.1. Рекомендуемый русский pipeline

```text
исходный токен + контекст
  → пользовательский exact/phrase override
  → book/name lexicon
  → морфологический анализ (lemma/POS/features)
  → словарь известных ударённых словоформ
  → модель разрешения омографов
  → предсказание ударения для OOV
  → восстановление ё по контексту
  → компиляция результата под конкретный TTS
  → флаг уверенности и trace
```

Важно хранить ударение канонически как позицию ударной гласной и Unicode-представление с `U+0301`. Форматы `сл+ово`, `сло́во`, SSML и движок-специфичные маркеры должны быть только результатом компиляции адаптера. Это предотвращает привязку проектного словаря к одной модели.

## 4. Английские ресурсы

| Ресурс | Что даёт | Лицензия | Применение | Ограничения/проверки |
|---|---|---|---|---|
| [CMUdict](https://www.speech.cs.cmu.edu/cgi-bin/cmudict) | Более 134 тыс. слов, General American, ARPAbet, primary/secondary stress, варианты произношения | Permissive CMU license с сохранением notice | Базовый встроенный `en-US` lexicon P0 | Не `en-GB`; ограничены имена/неологизмы; варианты не разрешаются по контексту |
| [MFA English US ARPA](https://mfa-models.readthedocs.io/en/latest/dictionary/English/English%20%28US%29%20ARPA%20dictionary%20v3_0_0.html) | Около 199 858 слов, ARPA, вероятности вариантов | CC BY 4.0 | Опциональный расширенный пакет и материал для сравнения покрытия | Предназначен прежде всего для forced alignment; нужна атрибуция и проверка пользы для TTS |
| [MFA English UK](https://mfa-models.readthedocs.io/en/latest/dictionary/index.html) | Отдельные британские словари и phone sets | CC BY 4.0 | P1-пакет `en-GB` | Не смешивать phone set и варианты с `en-US` без конвертера |
| [English Wiktionary](https://en.wiktionary.org/wiki/Wiktionary:Pronunciation) | IPA/enPR, региональные пометы, варианты | CC BY-SA 4.0/GFDL для текста dump | Дополнительный источник редких слов и диалектов | Сложный парсинг, неоднородность и ShareAlike; provenance обязателен |

Официальная страница CMU сообщает о более чем 134 тыс. словах, 39 фонемах и маркерах lexical stress `0/1/2`. [Описание CMUdict](https://www.speech.cs.cmu.edu/cgi-bin/cmudict) Репозиторий разрешает перераспространение с сохранением copyright notice и условий лицензии. [LICENSE](https://github.com/cmusphinx/cmudict/blob/master/LICENSE)

MFA English US ARPA v3 заявляет 199 858 слов и CC BY 4.0, но предназначен для forced alignment. Его больший размер ещё не означает автоматически лучшую TTS-дикцию: варианты редуцированного разговорного произношения могут быть полезны для alignment и нежелательны для книжного чтения. [Карточка модели](https://mfa-models.readthedocs.io/en/latest/dictionary/English/English%20%28US%29%20ARPA%20dictionary%20v3_0_0.html)

### 4.1. Рекомендуемый английский pipeline

```text
исходный токен + locale + контекст
  → пользовательский phrase/word override
  → book/name lexicon
  → text normalization (numbers, abbreviations, symbols)
  → POS/context rule for known heteronyms
  → locale-specific pronunciation lexicon
  → G2P for OOV
  → engine phone-set conversion or safe respelling
  → confidence, alternatives and trace
```

Каноническое хранение желательно в IPA плюс исходный формат ресурса (`ARPAbet` для CMUdict). Преобразование ARPAbet ↔ IPA не всегда полностью сохраняет диалектные и фонетические детали, поэтому запись должна содержать `locale`, `source`, `source_phoneset` и исходную транскрипцию.

## 5. Рекомендуемая архитектура пакетов

Не следует объединять все найденные данные в один бинарный файл без происхождения. Предлагается registry:

```yaml
id: cmudict-en-us
version: upstream-commit-or-release
language: en-US
kind: pronunciation_lexicon
phoneset: arpabet
license: CMU-permissive
source_url: https://github.com/cmusphinx/cmudict
source_revision: "..."
bundled: true
attribution_file: notices/cmudict.txt
```

Для каждого пакета сохраняются:

- точная версия/commit и SHA-256;
- URL и дата получения;
- язык/локаль и phone set;
- лицензия, notice и необходимость атрибуции/share-alike;
- число записей и варианты;
- приоритет и область применения;
- отчёт валидации и конфликтов;
- разрешение на bundled distribution либо статус optional download.

Рекомендуемое разделение:

- `core`: код приложения и собственный формат словаря;
- `bundled-permissive`: CMUdict и прошедшие аудит permissive модели/данные;
- `optional-attributed`: MFA CC BY и аналогичные пакеты;
- `optional-sharealike`: Wiktionary/OpenCorpora-derived данные с отдельными notices и экспортными условиями;
- `user`: пользовательские записи, всегда имеющие высший приоритет.

## 6. Схема одной записи

```json
{
  "id": "lex_book_000142",
  "language": "ru-RU",
  "scope": {"project_id": "book-1", "character_id": null},
  "match": {"kind": "word", "value": "замок", "case_sensitive": false},
  "conditions": {"lemma": "замок", "pos": "NOUN", "sense_tag": "door_lock"},
  "pronunciations": [
    {
      "graphemes": "замо́к",
      "stress_vowel_index": 3,
      "ipa": null,
      "preferred": true
    }
  ],
  "source": {"kind": "user", "reference": null},
  "status": "approved",
  "revision": 3
}
```

Для английского `conditions` могут содержать `locale`, lemma и POS, а pronunciation — `arpabet`, IPA и variant label. Для имён полезны контекст книги, персонаж и выбранный язык происхождения.

## 7. Интеграция словарей с TTS-движками

### 7.1. Уровни поддержки

- **L3 — нативный контроль:** движок принимает фонемы/лексикон или имеет документированный пользовательский словарь.
- **L2 — управляемый frontend:** внешний G2P может передать модели её собственные phoneme tokens, но требуется адаптер и проверка допустимого алфавита.
- **L1 — text rewrite:** движок принимает только обычный текст; словарь реализуется заменой на ударённое написание, `ё`, respelling или разбиением по языкам.
- **L0 — нет безопасного пути:** неизвестное слово можно только перегенерировать/дообучить либо заменить голосом/движком.

Один движок может иметь разные уровни по языкам. Наличие IPA-символов в tokenizer vocabulary не означает, что модель обучена понимать произвольный IPA.

### 7.2. Матрица

| Движок | EN | RU | Нативный словарь/фонемы | Как расширять при OOV | Вывод |
|---|---:|---:|---|---|---|
| Qwen3-TTS | L1 | L1 | В официальном inference API не найден документированный SSML, IPA или custom lexicon | внешний словарь → обычный `tts_text`/respelling; A/B-проверка; при неудаче другой backend | instruction control не считать гарантией произношения |

Практическая проверка Qwen3-TTS 0.6B показала, что ни формат RUAccent
`сл+ово`, ни массовые комбинируемые ударения `сло́во` нельзя передавать модели:
первый произносится как «плюс», второй сильно искажает русскую речь. Адаптер
Qwen удаляет маркеры ударения, сохраняя `ё` и пользовательское respelling.
| Chatterbox Multilingual V3 | L1 | L1 | SSML остаётся открытым feature request; IPA-ввод не подтверждён | внешний text rewrite, отдельный сегмент с `language_id`, A/B | code-switching внутри вызова не полагать автоматическим |
| XTTS v2 | L1 | L1 | XTTS использует собственный BPE tokenizer; общая phonemizer-инфраструктура Coqui не доказывает phoneme input именно для XTTS; SSML не завершён | только `ё` и проверенное respelling; `+` и Unicode-ударения удалять | пользовательский словарь реализуется перед XTTS, не внутри модели; RUAccent нельзя передавать напрямую |
| CosyVoice 3 | L3 | L1 | Документировано pronunciation inpainting для Chinese Pinyin и English CMU phonemes | EN: CMU phonемы; RU: только обычный текст, `ё` и проверенное respelling | лучший нативный EN-контроль среди cloning shortlist, но для RU маркеры акцентора удаляются |
| RHVoice | L3 | L3 | user dictionary, stress marker для русского/украинского, SSML `phoneme` с native phones | добавить/перезагрузить словарь; скомпилировать правило в native phones | самый предсказуемый словарный fallback, хотя голос менее естественный |
| Kokoro + Misaki (English) | L3 | — | inline phoneme markup, mutable English lexicon `golds`, espeak fallback для OOD | CMU/IPA → Kokoro phone set, либо запись в Misaki lexicon | очень хорошая расширяемость для EN |
| Kokoro multilingual/espeak | L2/L1 | нет готовых RU-весов | у неанглийских профилей обычно EspeakG2P; прямой ручной `generate_from_tokens()` возможен, но требует phone-set adapter | внешний G2P и проверка tokens | нельзя считать поддержкой русского без обученных весов |

Основания:

- В репозитории Chatterbox запрос SSML остаётся открытым, а обсуждение mixed-language режима указывает на один `language_id` на генерацию и отсутствие поддержанного IPA. [SSML issue](https://github.com/resemble-ai/chatterbox/issues/320), [code-switching issue](https://github.com/resemble-ai/chatterbox/issues/346)
- Документация Coqui описывает phonemizers для ряда моделей, но запрос прямого phoneme/SSML input не был завершён; XTTS-код использует `VoiceBpeTokenizer`. [Phoneme feature request](https://github.com/coqui-ai/TTS/issues/2235), [XTTS implementation](https://github.com/coqui-ai/TTS/blob/dev/TTS/tts/models/xtts.py)
- CosyVoice 3 прямо заявляет pronunciation inpainting для Chinese Pinyin и English CMU phonemes. [Официальный репозиторий](https://github.com/FunAudioLLM/CosyVoice)
- RHVoice поддерживает stress marker, импорт user dictionary и SSML phoneme с native phones. [Configuration](https://github.com/RHVoice/RHVoice/blob/master/doc/en/Configuration-file.md), [release notes](https://github.com/RHVoice/RHVoice/releases)
- Misaki показывает inline phoneme notation для английского и espeak fallback для OOD. [Misaki](https://github.com/hexgrad/misaki) В Kokoro English также доступно изменение `g2p.lexicon.golds`; для других языков этот объект не гарантирован. [Обсуждение](https://github.com/hexgrad/kokoro/issues/156)
- Для Qwen3-TTS не найден стабильный документированный production API для user lexicon/SSML/IPA. Обсуждения фонем относятся к fine-tuning новых языков и не являются гарантией inference control. [Обсуждение адаптации языка](https://github.com/QwenLM/Qwen3-TTS/discussions/189)
- Прямой формат `+` подтверждён для RHVoice и Silero TTS. Для Qwen3-TTS,
  XTTS v2 и русского CosyVoice такого контракта нет: акцентор используется
  только для восстановления `ё`/анализа, а stress markers удаляются адаптером.

### 7.3. Обязательный engine compiler

Каноническая запись словаря не должна отправляться всем моделям одинаково. Для каждого backend/language компилятор выбирает один из путей:

```text
canonical pronunciation
  ├─ native lexicon/phonemes       → CosyVoice EN, RHVoice, Kokoro EN
  ├─ supported stress orthography  → движок, понимающий U+0301/ё/свой marker
  ├─ safe respelling               → Qwen3-TTS, Chatterbox, XTTS, CosyVoice RU
  ├─ language-specific subsegment  → foreign word/phrase другим языком или backend-ом
  └─ cannot represent             → needs_review, без молчаливой деградации
```

Capability manifest должен объявлять это отдельно для языка:

```yaml
pronunciation:
  ru-RU:
    mode: text_rewrite
    accepts_combining_stress: test_required
    accepts_yo: true
  en-US:
    mode: native_phonemes
    phoneset: cmu_arpabet
```

Значение `test_required` означает, что поддержка проверяется короткой пробой конкретной model revision. Нельзя предполагать, что Unicode-ударение влияет на модель только потому, что tokenizer его не отклоняет.

### 7.4. OOV workflow

1. До генерации собрать слова, которых нет в выбранных пакетах и project lexicon.
2. Добавить имена/топонимы, редкие слова, mixed-script tokens и конфликтные омографы в очередь произношения.
3. Предложить вариант из G2P/акцентора, но не утверждать его автоматически при низкой уверенности.
4. Скомпилировать вариант под выбранный TTS и создать короткую A/B-пробу.
5. Если модель не воспроизводит правило, попробовать безопасное respelling, затем другой совместимый backend/языковой сегмент.
6. Утверждённое решение записать в словарь проекта и инвалидировать только затронутые аудиосегменты.

Для L1-моделей приложение обязано сохранять одновременно нормальную запись, каноническое произношение и фактический `engine_text`. Пользователь никогда не должен видеть respelling как исправление исходного текста книги.

## 8. Что тестировать до выбора

### 8.1. Русский benchmark

Не менее 1 000 контекстных примеров:

- частотные омографы в обоих значениях;
- падежные формы с подвижным ударением;
- `е/ё`;
- имена, фамилии и топонимы;
- вымышленные слова и транслитерации;
- дореформенная/стилизованная орфография, если она входит в scope;
- поэзия как отдельный набор, поскольку обычный контекстный акцентор может нарушать метр.

Метрики: accuracy позиции ударения на всех многосложных токенах; отдельная accuracy/F1 по омографам; `ё`; OOV recall; скорость и память на CPU x86_64 и ARM64. Финальная метрика — число слышимых ошибок в TTS на 10 тыс. слов.

### 8.2. Английский benchmark

- heteronyms с POS/контекстом;
- варианты `en-US`/`en-GB`;
- имена собственные и заимствования;
- сокращения, числа, даты и единицы;
- несколько словарных вариантов и выбор нормативного книжного чтения;
- OOV G2P.

Метрики: phoneme error rate на эталоне, contextual variant accuracy, OOV coverage и число слышимых ошибок на 10 тыс. слов.

## 9. Решение для спецификации

### P0

- CMUdict как bundled `en-US` lexicon после сохранения license notice.
- Русский accentor interface и bake-off Silero Stress/RUAccent; победитель становится default только после проверки качества, ARM64/x86_64 и лицензий всех артефактов.
- Пользовательский словарь выше всех автоматических источников.
- Trace каждой подстановки и возможность прослушать A/B.
- Неизвестные слова и конфликтные омографы попадают в очередь проверки.
- Версионированные lexicon packages; смена версии не переписывает утверждённые пользовательские решения.

### P1

- отдельный `en-GB` package;
- MFA dictionaries как опциональные attributed packages, если benchmark покажет пользу;
- Wiktionary-derived optional packs для редких слов и диалектов;
- обучение/адаптация G2P на утверждённых пользователем исправлениях без изменения исходного текста;
- автоматический поиск вероятно неправильных произношений через ASR и акустические проверки.

## 10. Лицензионная оговорка

Это технический обзор, не юридическое заключение. До включения ресурса в дистрибутив необходимо проверить лицензию **конкретной версии кода, данных, весов и производных файлов**, сформировать NOTICE и протестировать экспорт проекта. Особенно важно не считать лицензию GitHub-репозитория автоматической лицензией файлов, скачиваемых им с Hugging Face или других хранилищ.

## 11. Источники

- [CMU Pronouncing Dictionary — описание и фонемы](https://www.speech.cs.cmu.edu/cgi-bin/cmudict)
- [CMUdict repository и license](https://github.com/cmusphinx/cmudict)
- [MFA English US ARPA dictionary v3](https://mfa-models.readthedocs.io/en/latest/dictionary/English/English%20%28US%29%20ARPA%20dictionary%20v3_0_0.html)
- [MFA pronunciation dictionaries index](https://mfa-models.readthedocs.io/en/latest/dictionary/index.html)
- [Silero Stress](https://github.com/snakers4/silero-stress)
- [RUAccent](https://github.com/Den4ikAI/ruaccent)
- [OpenCorpora downloads](https://opencorpora.org/?page=downloads)
- [Wikimedia dump licensing](https://dumps.wikimedia.org/legal.html)
- [English Wiktionary pronunciation conventions](https://en.wiktionary.org/wiki/Wiktionary:Pronunciation)
- [stress-russian-books](https://github.com/FreeLanguageTools/stress-russian-books)
- [CosyVoice pronunciation inpainting](https://github.com/FunAudioLLM/CosyVoice)
- [RHVoice configuration and user dictionary](https://github.com/RHVoice/RHVoice/blob/master/doc/en/Configuration-file.md)
- [Misaki G2P for Kokoro](https://github.com/hexgrad/misaki)
