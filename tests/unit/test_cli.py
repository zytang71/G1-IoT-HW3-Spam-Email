from pathlib import Path
from types import SimpleNamespace

import pytest

from src import cli


def test_cli_main_commands(temp_config, monkeypatch):
    monkeypatch.setattr(cli, "load_config", lambda: temp_config)

    parser = cli.build_parser()
    prepare_args = parser.parse_args(["prepare-data", "--force"])
    assert prepare_args.command == "prepare-data"
    prepare_args.func(prepare_args)

    cli.main(["train"])

    artefact_dirs = list(temp_config.artifacts_dir.iterdir())
    assert artefact_dirs
    latest = sorted(artefact_dirs)[-1]

    cli.main(["evaluate"])
    cli.main(["predict", "--artifacts", str(latest), "--text", "free", "tickets", "now"])


def test_cli_predict_requires_input(temp_config, monkeypatch):
    monkeypatch.setattr(cli, "load_config", lambda: temp_config)
    cli.cmd_prepare_data(SimpleNamespace(force=False))
    cli.cmd_train(SimpleNamespace(force=False))

    artefact_dirs = list(temp_config.artifacts_dir.iterdir())
    assert artefact_dirs
    artefact_dir = artefact_dirs[0]

    with pytest.raises(ValueError):
        cli.cmd_predict(SimpleNamespace(text=None, batch_file=None, artifacts=artefact_dir))
