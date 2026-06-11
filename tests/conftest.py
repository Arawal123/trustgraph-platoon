from pathlib import Path

import pytest
import yaml


@pytest.fixture
def base_config():
    with open(Path(__file__).parents[1] / "configs" / "base.yaml", "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)
