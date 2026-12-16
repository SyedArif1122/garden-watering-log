"""v4.17: the PSX stock list survives a PSX outage (library → direct download → saved copy). Offline.

    python -m pytest tests/test_psx_list.py -q
"""
import os
import sys

import pytest
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import data  # noqa: E402

PAGE = """<table><tr><th>SYMBOL</th><th>NAME</th></tr>
<tr><td><a class="tbl__symbol" href="/company/AABS"><strong>AABS</strong></a></td><td>Al-Abbas Sugar</td></tr>
<tr><td><a href="/company/ABOT"><strong>ABOT</strong></a></td><td>Abbott</td></tr>
<tr><td><a href="/company/ACPL"><strong>ACPL</strong></a></td><td>Attock Cement</td></tr>
<tr><td><a href="/company/LUCK"><strong>LUCK</strong></a></td><td>Lucky</td></tr>
<tr><td><a href="/company/MEBL"><strong>MEBL</strong></a></td><td>Meezan</td></tr>
<tr><td><a href="/company/SYS"><strong>SYS</strong></a></td><td>Systems</td></tr></table>"""


class Resp:
    def __init__(self, text="", js=None, code=200):
        self.text, self._js, self.status_code = text, js, code

    def json(self):
        return self._js

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "PSX_LISTS_FILE", str(tmp_path / "lists.json"))
    data.clear_cache()
    data._PSX_LIST_INFO.clear()
    yield monkeypatch
    data.clear_cache()
    data._PSX_LIST_INFO.clear()


def lib_down(index):
    try:
        raise requests.ConnectTimeout("timed out")
    except requests.ConnectTimeout as e:
        raise RuntimeError("PSX unreachable after 3 attempts: https://dps.psx.com.pk/indices/" + index) from e


def test_library_works_and_list_is_saved(env):
    env.setattr(data, "_psx_list_library", lambda i: ["LUCK", "MEBL", "SYS", "HUBC", "PPL"])
    assert data.psx_universe("KMI30") == ["LUCK", "MEBL", "SYS", "HUBC", "PPL"]
    assert data.psx_list_info("KMI30")["source"] == "psx"
    assert data._psx_lists_read()["KMI30"]["symbols"] == ["LUCK", "MEBL", "SYS", "HUBC", "PPL"]


def test_direct_download_when_the_library_fails(env):
    env.setattr(data, "_psx_list_library", lib_down)
    seen = {}

    def get(url, headers=None, timeout=None, **kw):
        seen.update(url=url, ua=headers["User-Agent"])
        return Resp(PAGE)
    env.setattr(data.requests, "get", get)
    assert data.psx_universe("KMIALLSHR") == ["AABS", "ABOT", "ACPL", "LUCK", "MEBL", "SYS"]
    assert seen["url"].endswith("/indices/KMIALLSHR") and "Chrome" in seen["ua"]
    assert data.psx_list_info("KMIALLSHR")["source"] == "direct"


def test_all_stocks_direct_skips_debt(env):
    env.setattr(data, "_psx_list_library", lib_down)
    rows = [dict(symbol=s) for s in ("LUCK", "MEBL", "SYS", "HUBC", "PPL")] + [dict(symbol="TFC1", isDebt=True)]
    env.setattr(data.requests, "get", lambda url, **kw: Resp(js=rows))
    out = data.psx_universe(data.ALL_PSX)
    assert "TFC1" not in out and len(out) == 5


def test_saved_copy_when_psx_is_unreachable(env):
    env.setattr(data, "_psx_list_library", lambda i: ["LUCK", "MEBL", "SYS", "HUBC", "PPL"])
    data.psx_universe("KMI30")                                         # a good day: saved to disk
    data.clear_cache()
    env.setattr(data, "_psx_list_library", lib_down)

    def dead(url, **kw):
        raise requests.ConnectionError("Connection refused")
    env.setattr(data.requests, "get", dead)
    assert data.psx_universe("KMI30") == ["LUCK", "MEBL", "SYS", "HUBC", "PPL"]
    info = data.psx_list_info("KMI30")
    assert info["source"] == "saved" and info["saved"] > 0 and "did not answer in time" in info["why"]


def test_clear_reason_when_nothing_is_available(env):
    env.setattr(data, "_psx_list_library", lib_down)

    def dead(url, **kw):
        raise requests.exceptions.SSLError("certificate verify failed")
    env.setattr(data.requests, "get", dead)
    with pytest.raises(RuntimeError) as e:
        data.psx_universe("KMI30")
    assert "did not answer in time" in str(e.value)                     # the first failure is the one reported
    assert data.psx_list_info("KMI30")["source"] == "none"
    assert "secure connection" in data._why(requests.exceptions.SSLError("certificate verify failed"))
    assert "could not be looked up" in data._why(OSError("getaddrinfo failed"))
    assert "403" in data._why(RuntimeError("PSX auth error (403)"))


def test_page_without_symbols_is_not_accepted(env):
    env.setattr(data, "_psx_list_library", lib_down)
    env.setattr(data.requests, "get", lambda url, **kw: Resp("<html>maintenance</html>"))
    with pytest.raises(RuntimeError):
        data.psx_universe("KMI30")
