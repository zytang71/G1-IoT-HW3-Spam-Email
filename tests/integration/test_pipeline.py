from types import SimpleNamespace

from src import cli


def test_cli_pipeline_end_to_end(temp_config, monkeypatch):
    monkeypatch.setattr(cli, "load_config", lambda: temp_config)

    cli.cmd_prepare_data(SimpleNamespace(force=False))
    cli.cmd_prepare_data(SimpleNamespace(force=True))
    cli.cmd_train(SimpleNamespace(force=False))

    artefact_dirs = list(temp_config.artifacts_dir.iterdir())
    assert artefact_dirs
    artefact_dir = artefact_dirs[0]

    cli.cmd_evaluate(SimpleNamespace(artifacts=artefact_dir))

    metrics_path = artefact_dir / temp_config.artifact_files.get("metrics_filename", "metrics.json")
    report_path = artefact_dir / temp_config.artifact_files.get("report_filename", "report.md")

    assert metrics_path.exists()
    assert report_path.exists()

    predictions = cli._predict_texts(["win a free ticket"], artefact_dir, temp_config)
    assert predictions

    cli.cmd_predict(SimpleNamespace(text=["win", "cash", "now"], batch_file=None, artifacts=artefact_dir))
