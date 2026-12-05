import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from nvda.config import load_settings  # noqa: E402
from nvda.data import bars_to_frame, load_csv_bars  # noqa: E402
from nvda.market import MarketClient  # noqa: E402
from nvda.mock_market import MockMarket, create_mock_app  # noqa: E402

import os  # noqa: E402

# Repo copy (dvc pull) on the host/CI; the mounted development CSV inside the container.
DATASET = next((p for p in (ROOT / "data" / "nvda.csv", Path(os.environ.get("DATASET_PATH", "/data/nvda.csv")))
                if p.exists()), ROOT / "data" / "nvda.csv")
TOKEN = "test-token"


@pytest.fixture(scope="session")
def dev_bars():
    bars, rep = load_csv_bars(DATASET)
    assert not rep.invalid
    return bars


@pytest.fixture(scope="session")
def dev_df(dev_bars):
    return bars_to_frame(dev_bars)


def make_settings(tmp_path, mode="replay", **extra):
    env = {"ROLL_NO": "21I-0683", "DATA_MODE": mode, "DATASET_PATH": str(DATASET), "EVIDENCE_PATH": str(tmp_path),
           "MARKET_API_URL": "http://mock", "MARKET_API_TOKEN": TOKEN, "SESSION_ID": "mock-01", "POLL_SECONDS": "1",
           "BARS_LIMIT": "750", "MLFLOW_TRACKING_URI": ""}
    env.update(extra)
    return load_settings(env)


def make_client(mock: MockMarket, token: str = TOKEN) -> MarketClient:
    c = MarketClient("http://mock", token)
    c.http = TestClient(create_mock_app(mock, TOKEN), base_url="http://mock",
                        headers={"Authorization": f"Bearer {token}"})
    return c


@pytest.fixture
def mock_factory(dev_bars):
    def _make(scenario: str = "", n_events: int = 4, open_s: float = 30):
        return MockMarket(dev_bars, n_events=n_events, scenario=scenario, manual=True, open_s=open_s)
    return _make
