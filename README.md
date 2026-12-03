# Навигатор по кампусу МГТУ

Учебный навигатор по московскому кампусу МГТУ им. Н. Э. Баумана. Интерфейс Streamlit и граф LangGraph работают в одном процессе. В каркасе чат принимает вопрос на русском, хранит историю в памяти на время сессии и показывает ответ-заглушку из графа.

## Локальный запуск

Установите Python 3.14 и [Poetry 2](https://python-poetry.org/docs/#installation). Выполните команды из корня репозитория `bmstu-navigation-agent`.

```powershell
poetry env use 3.14
poetry install
poetry run streamlit run streamlit_app.py
```

Poetry создаст окружение в `.venv`. Чат откроется по адресу `http://localhost:8501`. Для демонстрационного режима ключ API не нужен.

## Запуск в VS Code

1. Откройте папку `bmstu-navigation-agent` и установите предложенные расширения Python и Python Debugger.
2. Выполните `poetry env use 3.14` и `poetry install` во встроенном терминале. Если в VS Code уже выбран другой интерпретатор, укажите `.venv` через **Python: Select Interpreter**.
3. В **Run and Debug** выберите **Навигатор МГТУ (Streamlit)** и нажмите `F5`.

## Настройка OpenRouter

Для подключения модели скопируйте `.env.example` в `.env` и укажите `OPENROUTER_API_KEY`. Параметр `OPENROUTER_MODEL` по умолчанию указывает на [бесплатную модель NVIDIA Nemotron 3 Nano Omni](https://openrouter.ai/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning%3Afree), указанную в ТЗ. Клиент использует [OpenAI-совместимый API OpenRouter](https://openrouter.ai/docs/quickstart). Демонстрационный граф пока не вызывает модель.

## Модули

| Файл | Назначение |
| --- | --- |
| `streamlit_app.py` | Интерфейс чата и история диалога |
| `src/bmstu_navigation_agent/agent.py` | Состояние и сборка графа LangGraph |
| `src/bmstu_navigation_agent/openrouter.py` | Конфигурация модели и создание API-клиента |
| `src/bmstu_navigation_agent/knowledge.py` | Заготовка для поиска по текстовой базе, чтения схем и проверки мест |
| `src/bmstu_navigation_agent/handoff.py` | Заготовка для локальной очереди обращений |
| `src/bmstu_navigation_agent/event_log.py` | Заготовка для журнала и данных команды `/report` |

По ТЗ хэш-цепочку SHA-256 и скрипт проверки студент реализует самостоятельно.
