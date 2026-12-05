.PHONY: up mock-up down test train manifest export logs status data local-test dashboard

up:            ## boot the stack (mode from .env)
	docker compose up --build -d

mock-up:       ## boot the stack + student mock instructor API (set DATA_MODE=replay, MARKET_API_URL=http://mock-market:9000)
	docker compose --profile mock up --build -d

down:          ## stop without deleting named volumes
	docker compose --profile mock down

test:          ## run the test suite inside the deployment
	docker compose exec app python -m pytest -q

train:         ## train + gate + promote/reject on currently visible data, inside the deployment
	docker compose exec app python -m nvda.cli train

manifest:
	docker compose exec app python -m nvda.cli manifest

export:        ## copy runtime evidence out of the named volume into ./evidence/runtime
	docker compose exec app python -m nvda.cli export
	docker compose cp app:/evidence/export ./evidence/runtime

logs:
	docker compose logs -f app

status:
	curl -s localhost:8000/agent/status

data:          ## restore the versioned dataset from the in-repo DVC remote
	dvc pull data/nvda.csv.dvc

local-test:
	python -m pytest -q

dashboard:
	python scripts/build_dashboard.py
