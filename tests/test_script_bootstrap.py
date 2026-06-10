"""Ensure runnable scripts can import project packages from the project root."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[1]
SCRIPTS_PATH = PROJECT_ROOT / "scripts"


def test_all_runnable_scripts_include_safe_project_root_bootstrap() -> None:
    for script_path in SCRIPTS_PATH.glob("*.py"):
        if script_path.name == "__init__.py":
            continue

        content = script_path.read_text(encoding="utf-8")
        assert "PROJECT_ROOT = Path(__file__).resolve().parents[1]" in content
        assert "if str(PROJECT_ROOT) not in sys.path:" in content
        assert "sys.path.insert(0, str(PROJECT_ROOT))" in content


def test_required_app_packages_have_init_files() -> None:
    required_packages = [
        "app",
        "app/config",
        "app/ingestion",
        "app/retrieval",
        "app/generation",
        "app/evaluation",
        "app/observability",
    ]

    for package in required_packages:
        assert (PROJECT_ROOT / package / "__init__.py").is_file()
