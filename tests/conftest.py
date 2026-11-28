import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))

# 會匯入 asr／jobs／server（因而匯入 mlx）的測試檔。
# 沒有 Metal 的沙盒裡，mlx 第一次匯入拋 ImportError，同一行程再匯入一次就會在 C++ 層 abort（SIGABRT），
# try/except 與 pytest.skip 都攔不住，整個 pytest 會崩潰。所以先在獨立子行程探測，不能用就整檔不收集。
MLX_TESTS = ["test_asr_pipeline.py", "test_jobs.py", "test_server.py", "test_updater.py"]


def _mlx_usable() -> bool:
    try:
        r = subprocess.run([sys.executable, "-c", "import mlx.core as mx; mx.eval(mx.array([1]) + 1)"],
                           capture_output=True, timeout=60)
    except Exception:  # noqa: BLE001
        return False
    return r.returncode == 0


collect_ignore = [] if _mlx_usable() else MLX_TESTS


def pytest_report_header(config):
    if collect_ignore:
        return f"無法使用 Metal GPU（mlx）：略過 {', '.join(collect_ignore)}"
