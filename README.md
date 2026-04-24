# docs-intelligence-mcp

MCP-сервер для **document intelligence** над папками с md/docx/xlsx/pdf/html-файлами: семантический поиск, извлечение сущностей и URL, темы, похожие документы.

Используется Claude Code (и другими MCP-клиентами) как навигационный слой над исследовательскими/SEO-корпусами — чтобы Claude не читал весь корпус целиком, а ходил точечно.

## Что внутри

- **LanceDB** — векторный индекс по чанкам.
- **SQLite** — метаданные файлов, сущностей, URL.
- **OpenAI embeddings** (по умолчанию `text-embedding-3-small`) или любой OpenAI-совместимый эндпоинт (OpenRouter).
- **Парсеры**: markdown, docx, xlsx, pdf, html.

## MCP-инструменты

| Tool | Назначение |
|------|------------|
| `docs_search` | Семантический поиск по чанкам |
| `docs_find_related` | Похожие документы к заданному |
| `docs_get_keywords` | TF-IDF + сущности + URL для документа |
| `docs_find_by_entity` | Все документы, упоминающие сущность |
| `docs_url_inventory` | Инвентарь URL-ов по доменам |
| `docs_topic_clusters` | KMeans-кластеризация тем |
| `docs_compare` | Семантическая близость двух доков |

## Установка

```bash
git clone https://github.com/orlanqur/docs-intelligence-mcp
cd docs-intelligence-mcp
python3.11 -m venv venv
source venv/bin/activate          # macOS/Linux
# venv\Scripts\activate           # Windows PowerShell
pip install -e .
```

Проверка:
```bash
docs-intel --help
```

## Конфигурация

Скопируй `.env.example` → `.env` и заполни:
```
OPENAI_API_KEY=sk-...
EMBEDDING_MODEL=text-embedding-3-small
# опционально, чтобы идти через OpenRouter:
# OPENAI_BASE_URL=https://openrouter.ai/api/v1
```

## CLI

```bash
docs-intel index /path/to/folder       # проиндексировать
docs-intel stats /path/to/folder       # статистика индекса
docs-intel search /path/to/folder "запрос" -k 10
docs-intel serve /path/to/folder       # запустить MCP-сервер (stdio)
```

Индекс хранится в `.docs-intel/` внутри индексируемой папки.

## Подключение к Claude Code

В `mcp.json` проекта:
```json
{
  "mcpServers": {
    "docs-intel": {
      "command": "docs-intel",
      "args": ["serve", "."],
      "env": { "DOCS_INTEL_ROOTS": "." }
    }
  }
}
```

## Стоимость

Индексация всей папки — считай по `text-embedding-3-small` $0.02 / 1M токенов. Реальный замер: аудит на 167 файлов / 1139 чанков / 852к токенов = $0.02.

## Лицензия

MIT.
