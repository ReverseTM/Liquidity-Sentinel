.PHONY: help build up up-demo down logs restart status shell \
        init init-demo update backtest \
        local-install local-init local-init-demo local-dashboard \
        test test-fast test-docker coverage \
        clean clean-data clean-all \
        env-example check-health

# ── Config ────────────────────────────────────────────────────────────────────
COMPOSE  = docker compose
PYTHON   = python
CONTAINER = ru_liquidity_sentinel

help: ## Показать список команд
	@echo ""
	@echo "  RU Liquidity Sentinel — управление проектом"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  Быстрый старт:  make build && make up"
	@echo "  Офлайн-демо:    make build && make up-demo"
	@echo ""

# ── Docker: запуск ────────────────────────────────────────────────────────────
build: ## Собрать Docker-образ
	$(COMPOSE) build --no-cache

up: ## Пересобрать образ и запустить с реальными данными
	rm -f data/processed/data_status.json
	DEMO_MODE=0 $(COMPOSE) up -d --build
	@echo ""
	@echo "  Режим:     реальные данные (ЦБ РФ, Минфин)"
	@echo "  Дашборд:   http://localhost:8501"
	@echo "  Логи:      make logs"
	@echo ""

up-demo: ## Пересобрать образ и запустить в офлайн-режиме (только синтетика)
	rm -f data/processed/data_status.json
	DEMO_MODE=1 $(COMPOSE) up -d --build
	@echo ""
	@echo "  Режим:     демо / офлайн (синтетические данные)"
	@echo "  Дашборд:   http://localhost:8501"
	@echo "  Логи:      make logs"
	@echo ""

stop: ## Приостановить контейнер (данные сохраняются, быстрый старт)
	$(COMPOSE) stop

start: ## Возобновить после stop (без пересборки)
	DEMO_MODE=0 $(COMPOSE) start
	@echo "  Дашборд: http://localhost:8501"

down: ## Остановить и удалить контейнеры (полный снос)
	$(COMPOSE) down -v

restart: stop start ## Перезапустить без пересборки образа

restart-demo: down up-demo ## Пересобрать и запустить в демо-режиме

logs: ## Смотреть логи контейнера в реальном времени
	$(COMPOSE) logs -f sentinel

status: ## Статус контейнера и healthcheck
	$(COMPOSE) ps

shell: ## Открыть bash внутри контейнера
	docker exec -it $(CONTAINER) bash

check-health: ## Проверить, что дашборд отвечает
	@curl -sf http://localhost:8501/_stcore/health > /dev/null && \
		echo "  Дашборд работает: http://localhost:8501" || \
		echo "  Дашборд недоступен (ещё запускается или упал)"

# ── Пайплайн (внутри запущенного контейнера) ─────────────────────────────────
init: ## Пересчёт: реальные данные + синтетика как fallback
	docker exec $(CONTAINER) python pipeline.py

init-demo: ## Пересчёт: только синтетика, без HTTP-запросов
	docker exec $(CONTAINER) python pipeline.py --demo

update: ## Инкрементальное обновление данных
	docker exec $(CONTAINER) python pipeline.py --update

backtest: ## Запустить только бэктест (без пересчёта данных)
	docker exec $(CONTAINER) python pipeline.py --backtest

# ── Локальная разработка (без Docker) ────────────────────────────────────────
local-install: ## Установить зависимости локально
	pip install -r requirements.txt

local-init: ## Запустить пайплайн локально (реальные данные + fallback)
	$(PYTHON) pipeline.py

local-init-demo: ## Запустить пайплайн локально в демо-режиме (только синтетика)
	$(PYTHON) pipeline.py --demo

local-dashboard: ## Запустить Streamlit локально (запустить local-init сначала)
	streamlit run dashboard/app.py

local-all: local-init local-dashboard ## Полный локальный запуск: данные + дашборд

local-all-demo: local-init-demo local-dashboard ## Локальный демо-режим: синтетика + дашборд

# ── Тесты ─────────────────────────────────────────────────────────────────────
test: ## Все тесты локально
	pytest tests/ -v --tb=short

test-fast: ## Только unit-тесты модулей (быстро, ~25 сек)
	pytest tests/test_modules.py -v --tb=short

test-docker: ## Все тесты внутри Docker
	docker exec $(CONTAINER) pytest tests/ -v --tb=short

coverage: ## Тесты с отчётом покрытия (HTML)
	pytest tests/ --cov=. --cov-report=html --cov-report=term-missing
	@echo "  Отчёт: htmlcov/index.html"

# ── Очистка ───────────────────────────────────────────────────────────────────
clean: ## Удалить контейнеры и локальный Docker-образ
	$(COMPOSE) down --rmi local --volumes

clean-data: ## Удалить пересчитанные данные (кэш raw остаётся)
	rm -f data/processed/*.csv data/processed/*.pkl data/processed/*.json
	@echo "  Обработанные данные удалены. Для пересчёта: make init"

clean-raw: ## Удалить скачанные сырые данные (принудит к повторному HTTP)
	rm -rf data/raw/m1/* data/raw/m2/* data/raw/m3/* data/raw/m4/* data/raw/m5/*
	@echo "  Сырые данные удалены. Следующий make init заново скачает с источников."

clean-all: clean clean-data clean-raw ## Полная очистка: образ + все данные

# ── Утилиты ───────────────────────────────────────────────────────────────────
env-example: ## Создать шаблон .env файла
	@cp .env.example .env
	@echo "  .env создан. Заполните API-ключи при необходимости."
