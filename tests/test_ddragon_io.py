import json
from pathlib import Path

import httpx
import pytest

import main
from src.collector import ddragon
from src.common import files


def mock_http(monkeypatch, handler):
    client_class = httpx.Client
    monkeypatch.setattr(ddragon.httpx, 'Client', lambda **kwargs: client_class(transport=httpx.MockTransport(handler), **kwargs))


def test_http_endpoints_and_payload_validation(monkeypatch):
    fixture = json.loads((Path(__file__).parent / 'fixtures/ddragon/16.22.1.json').read_text())
    paths = []

    def handler(request):
        paths.append(request.url.path)
        if request.url.path.endswith('versions.json'):
            return httpx.Response(200, json=['16.9.1', '16.22.1', '16.21.1', 'lolpatch_7.20'])
        if request.url.path.endswith('item.json'):
            return httpx.Response(200, json={'version': '16.22.1', 'data': {'1001': {'name': 'Boots'}}})
        return httpx.Response(200, json=fixture)

    mock_http(monkeypatch, handler)
    assert ddragon.get_latest_version() == '16.22.1'
    assert ddragon.fetch_champion_data('16.22.1', full=True)['data']['Ahri']['key'] == '103'
    assert ddragon.fetch_item_data('16.22.1')['data']['1001']['name'] == 'Boots'
    assert paths == ['/api/versions.json', '/cdn/16.22.1/data/en_US/championFull.json', '/cdn/16.22.1/data/en_US/item.json']


@pytest.mark.parametrize('payload', [{}, [], {'data': {}}, {'data': {'Ahri': {'name': 'Ahri'}}}])
def test_malformed_response_does_not_replace_map(monkeypatch, tmp_path, payload):
    mock_http(monkeypatch, lambda request: httpx.Response(200, json=payload))
    path = tmp_path / 'champion_map.json'
    path.write_text('existing artifact')
    with pytest.raises(ValueError):
        ddragon.build_champion_map('16.22.1', path)
    assert path.read_text() == 'existing artifact'


@pytest.mark.parametrize('failure', ['404', 'timeout'])
def test_network_failure_preserves_existing_map(monkeypatch, tmp_path, failure):
    def handler(request):
        if failure == 'timeout':
            raise httpx.ReadTimeout('test timeout', request=request)
        return httpx.Response(404)

    mock_http(monkeypatch, handler)
    path = tmp_path / 'champion_map.json'
    path.write_text('existing artifact')
    with pytest.raises(httpx.HTTPError):
        ddragon.build_champion_map('16.22.1', path)
    assert path.read_text() == 'existing artifact'


def test_failed_atomic_replace_preserves_artifact(monkeypatch, tmp_path):
    path = tmp_path / 'artifact.json'
    files.write_json(path, {'old': True})

    def fail_replace(*args):
        raise OSError('simulated write failure')

    monkeypatch.setattr(files.os, 'replace', fail_replace)
    with pytest.raises(OSError):
        files.write_json(path, {'new': True})
    assert json.loads(path.read_text()) == {'old': True}
    assert list(tmp_path.iterdir()) == [path]


def test_wrong_payload_version_is_rejected(monkeypatch):
    payload = json.loads((Path(__file__).parent / 'fixtures/ddragon/16.21.1.json').read_text())
    mock_http(monkeypatch, lambda request: httpx.Response(200, json=payload))
    with pytest.raises(ValueError, match='version'):
        ddragon.fetch_champion_data('16.22.1')


def test_cli_reports_failure_without_creating_artifacts(monkeypatch, tmp_path, capsys):
    def unavailable(*args, **kwargs):
        raise httpx.ConnectError('Metadata service unavailable')

    monkeypatch.setattr(main, 'build_patch_report', unavailable)
    assert main.main(['metadata', '--output-dir', str(tmp_path / 'out')]) == 1
    assert 'Metadata service unavailable' in capsys.readouterr().err
    assert not (tmp_path / 'out').exists()
