"""Tests for the CLI interface."""

from __future__ import annotations

from click.testing import CliRunner

from small_model_big_infra.cli import cli


class TestCLI:
    def test_help(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "SLM Benchmark" in result.output

    def test_run_default(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["run"])
        assert result.exit_code == 0
        assert '"results"' in result.output

    def test_run_with_quantization(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["run", "-q", "q8"])
        assert result.exit_code == 0
        assert '"Q8_0"' in result.output

    def test_run_with_output(self, tmp_path) -> None:
        runner = CliRunner()
        out = str(tmp_path / "out.json")
        result = runner.invoke(cli, ["run", "-o", out])
        assert result.exit_code == 0

    def test_compare_table(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["compare"])
        assert result.exit_code == 0
        assert "Model Comparison" in result.output

    def test_compare_json(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["compare", "--format", "json"])
        assert result.exit_code == 0
        assert "model_id" in result.output

    def test_report_default(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["report"])
        assert result.exit_code == 0
        assert '"pareto_frontier"' in result.output
        assert '"deployment_recommendations"' in result.output

    def test_invalid_quantization(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["run", "-q", "invalid"])
        assert result.exit_code != 0
