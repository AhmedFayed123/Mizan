
from mizan.config import load_config


def test_load_config():
    config = load_config()

    assert config["project"]["name"] == "Mizan"
    assert config["project"]["seed"] == 42
    assert config["retrieval"]["top_k"] == 10


def test_data_directories_configured():
    config = load_config()

    assert config["data"]["raw_dir"] == "data/raw"
    assert config["data"]["processed_dir"] == "data/processed"
    assert config["data"]["corpus_dir"] == "data/corpus"
