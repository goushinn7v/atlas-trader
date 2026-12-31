"""Safety and contract tests for the standalone paper dashboard."""
from pathlib import Path


def test_paper_dashboard_is_read_only_and_separate_from_existing_pages():
    root = Path(__file__).resolve().parents[1]
    dashboard = root / "dashboard" / "app_paper_dashboard.py"
    source = dashboard.read_text(encoding="utf-8")
    assert dashboard.exists()
    assert "load_snapshot_read_only" in source
    assert "paper_state._remote_load()" in source
    assert "paper_state.save_state" not in source
    assert "broker.execute(" not in source
    assert "submit_order" not in source
    assert "真实账户连接" in source
    assert "不连接券商或交易所账户" in source


def test_existing_dashboard_entrypoints_are_preserved():
    root = Path(__file__).resolve().parents[1]
    assert (root / "dashboard" / "app_cloud.py").is_file()
    assert (root / "dashboard" / "app_benchmark_diagnostics.py").is_file()
