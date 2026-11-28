"""本機 HTTP 伺服器的來源檢查（M5：一般網頁不可呼叫本機 API）。需要能匯入 mlx；沙盒無 GPU 時自動跳過。"""
import pytest

try:
    import server
except Exception as e:  # noqa: BLE001
    pytest.skip(f"無法匯入 server/mlx：{e}", allow_module_level=True)

HOST = f"127.0.0.1:{server.PORT}"


@pytest.mark.parametrize("origin,host,ok", [
    (None, HOST, True),                                   # curl / ytsub
    ("chrome-extension://abcdefghijklmnop", HOST, True),  # popup / manager / background
    (None, f"localhost:{server.PORT}", True),
    ("https://evil.example", HOST, False),                # 任意網頁
    ("https://www.youtube.com", HOST, False),             # content script 必須經 background 轉發
    ("null", HOST, False),
    (None, f"evil.example:{server.PORT}", False),         # DNS rebinding
    (None, None, False),
])
def test_request_allowed(origin, host, ok):
    assert server.request_allowed(origin, host) is ok
