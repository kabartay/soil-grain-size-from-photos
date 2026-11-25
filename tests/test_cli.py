"""Command-line parsing helpers and error reporting."""

import pytest

from soilgsd.domain.errors import ConfigurationError
from soilgsd.interfaces.cli import build_model, main, parse_params


def test_parse_params():
    assert parse_params(["alpha=30", "eps=0.01", "tag=x"]) == {"alpha": 30, "eps": 0.01, "tag": "x"}
    with pytest.raises(ConfigurationError):
        parse_params(["alpha"])


def test_build_model_rejects_unknown():
    assert build_model("ridge", {"alpha": 3}).name.startswith("ridge")
    with pytest.raises(ConfigurationError):
        build_model("forest", {})
    with pytest.raises(ConfigurationError):
        build_model("knn", {"alpha": 1})


def test_errors_exit_with_status_2(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json")])
    assert exc.value.code == 2
    assert "DataError" in capsys.readouterr().err
