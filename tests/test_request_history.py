import stat
import subprocess
import sys
from pathlib import Path

from inference_manager.request_history import RequestHistory


def test_rotation_exact_bytes_and_private_files(tmp_path):
    h = RequestHistory(tmp_path / 'history', limit=2)
    for i in range(3):
        ident = h.call('begin', str(i).encode(), {'instance_id': 'load1'})
        h.call('chunk', ident, b'data: first\n')
        h.call('chunk', ident, b'data: [DONE]\n')
        h.call('finish', ident, 200, None)
    assert h.db.execute('SELECT request FROM requests ORDER BY id').fetchall() == [(b'1',), (b'2',)]
    assert h.db.execute('SELECT count(*) FROM chunks').fetchone()[0] == 4
    assert stat.S_IMODE((tmp_path / 'history').stat().st_mode) == 0o700
    assert stat.S_IMODE((tmp_path / 'history/history.sqlite3').stat().st_mode) == 0o600


def test_error_freezes_across_restart(tmp_path):
    h = RequestHistory(tmp_path)
    ident = h.call('begin', b'{}', {})
    h.call('chunk', ident, b'partial')
    h.call('finish', ident, 200, 'broken stream')
    h.db.close()
    h = RequestHistory(tmp_path)
    assert h.call('begin', b'new', {}) is None
    assert h.db.execute('SELECT data FROM chunks').fetchone()[0] == b'partial'


def test_unfinished_request_freezes_on_restart(tmp_path):
    h = RequestHistory(tmp_path)
    h.call('begin', b'{}', {})
    h.db.close()
    h = RequestHistory(tmp_path)
    assert h.call('begin', b'new', {}) is None


def test_capacity_never_deletes_active_request(tmp_path):
    h = RequestHistory(tmp_path, limit=1, max_bytes=300_000)
    ident = h.call('begin', b'active', {})
    assert h.call('begin', b'next', {}) is None
    assert h.db.execute('SELECT id FROM requests').fetchone()[0] == ident
    assert h.db.execute('SELECT value FROM state').fetchone()


def test_byte_budget_rotates_completed_requests(tmp_path):
    h = RequestHistory(tmp_path, max_bytes=300_000)
    ident = h.call('begin', b'a' * 60000, {})
    h.call('finish', ident, 200, None)
    h.call('begin', b'b' * 60000, {})
    assert h.db.execute('SELECT count(*) FROM requests').fetchone()[0] == 1


def test_export_is_exact_and_refuses_overwrite(tmp_path):
    h = RequestHistory(tmp_path / 'history')
    ident = h.call('begin', b'{"messages": []}', {})
    h.call('chunk', ident, b'data: [DONE]\n\n')
    h.call('finish', ident, 200, None)
    command = [sys.executable, str(Path(__file__).parents[1] / 'tools/export_request_history.py'),
               str(tmp_path / 'history/history.sqlite3'), '--id', str(ident), '--out', str(tmp_path / 'export')]
    subprocess.run(command, check=True, capture_output=True)
    assert (tmp_path / 'export/request.json').read_bytes() == b'{"messages": []}'
    assert (tmp_path / 'export/response.bin').read_bytes() == b'data: [DONE]\n\n'
    assert subprocess.run(command, capture_output=True).returncode != 0
