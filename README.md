# Детектор сгенерированного текста

## Материалы для проверки

[Отчёт](REPORT.md) · [Карточка данных](DATA_CARD.md) · [Оценка долей по годам](cc_share.csv)

В архиве `Бонус_NLP_Ефимов.zip`, который сдаётся вместе со ссылкой на репозиторий, лежат `artifacts/detector.joblib`, `artifacts/pairs.parquet`, входные примеры и результаты. Для проверки распакуйте архив в отдельную папку, там есть код и зависимости. Если используете клон этого репозитория, перенесите в него папку `artifacts` и входные файлы из архива.

SHA-256 архива: `c58d314c372153f78d8142c667fd7db8766b17441314e0f73239c3f1e51a81fe`. SHA-256 весов: `4f42cb53ba6e546b175ec7751f8479bca54cb5789364bb2babf70470e81a29f2`.

## Разметка закрытой выборки

Python 3.10, CPU. CUDA не нужна. Файл `artifacts/detector.joblib` входит в архив с весами проекта. Использовать нужно именно свой файл весов из этого комплекта.

```bash
python -m pip install -r requirements.txt
python predict.py --input input.jsonl --output predictions.csv
```

На входе JSONL в UTF-8 со строковыми `id` и `text`, на выходе CSV `id,score,pred`. Скор больше у текстов, похожих на LLM. Порог хранится в весах. Повторный запуск с теми же версиями зависимостей даёт тот же CSV. В процессе разметки модель и токенизаторы читаются локально, сеть не нужна.

Детектор объединяет словные и символьные TF-IDF признаки с моделью на длине слов, предложений и абзацев, повторяемости и пунктуации. Для текстов длиннее 10 тысяч символов берёт фрагменты с начала, из середины и с конца. URL, домен, id, разметка генератора и язык из внешних полей в модель не попадают.

## Самопроверка

Файлы `sample_input.jsonl`, `public.parquet` и `evaluate.py` выданы преподавателем. В архиве проверки они лежат рядом со скриптами.

```bash
python predict.py --model artifacts/detector.joblib --input sample_input.jsonl --output sample_predictions.csv
python export_public.py --public public.parquet --output public.jsonl
python predict.py --model artifacts/detector.joblib --input public.jsonl --output public_predictions.csv
python evaluate.py --labels public.parquet --predictions public_predictions.csv
```

Разметка всей публичной выборки включает документы обучения и годится для проверки формата. Сравнение качества приведено на отложенной части в `REPORT.md`.

## Воспроизведение исследования

```bash
python train.py --public public.parquet --out artifacts
python fetch_pairs.py --output raw/pairs
python prepare_pairs.py --raw raw/pairs --output artifacts/pairs.parquet
python collect_cc.py --output raw/cc --per-lang 120 --records-per-file 6500
python estimate_cc.py --data raw/cc --model artifacts/detector.joblib --output artifacts/cc_share.csv
```

Для исследования эмбеддингов установить `requirements-research.txt`, скачать [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) в отдельную папку и передать её через `--model`.

```bash
python embedding_eval.py --model models/e5-small --public public.parquet --out artifacts
python augmentation_eval.py --artifacts artifacts --public public.parquet
python robustness.py --artifacts artifacts --public public.parquet
python edit_benchmarks.py --raw raw/pairs --artifacts artifacts
```

Для исследования с LLM используется [Qwen3-0.6B-Q8_0.gguf](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a) и [llama.cpp b13054](https://github.com/ggml-org/llama.cpp/releases/tag/b13054).

```bash
llama-server --model models/Qwen3-0.6B-Q8_0.gguf --host 127.0.0.1 --port 17891 --n-gpu-layers 0 --threads 3 --threads-batch 3 --ctx-size 1536 --parallel 2 --jinja --reasoning off
python judge_eval.py --out artifacts --public public.parquet
python robustness.py --artifacts artifacts --public public.parquet --stage compare
```

LLM-судья нужен только для сравнения. Финальная команда `predict.py` не использует его и не требует установки исследовательских зависимостей.
