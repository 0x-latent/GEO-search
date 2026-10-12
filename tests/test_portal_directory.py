import json
import urllib.error
from unittest.mock import patch

import pytest

from backend.app.services import portal_directory as directory


@pytest.fixture
def authority(monkeypatch):
    monkeypatch.setenv('GEO_PORTAL_URL', 'https://portal.example.test/portal')
    monkeypatch.setenv('GEO_PORTAL_IDENTITY_CLIENT_ID', 'geo')
    monkeypatch.setenv('GEO_PORTAL_IDENTITY_CLIENT_KEY', 'directory-test-key-' * 3)
    return {'users': [{'sub': 'sub-a', 'username': 'Alice', 'role': 'user', 'active': True},
                      {'sub': 'sub-b', 'username': 'Bob', 'role': 'user', 'active': False}]}


def mock_response(payload):
    response = patch('backend.app.services.portal_directory.urllib.request.OpenerDirector.open')
    mocked = response.start()
    mocked.return_value.__enter__.return_value.read.return_value = json.dumps(payload).encode()
    return response, mocked


def test_directory_is_service_authenticated_scoped_and_filters_disabled(authority):
    response, opened = mock_response(authority)
    try:
        assert directory.reviewers() == [{'subject': 'sub-a', 'username': 'Alice'}]
        request = opened.call_args.args[0]
        assert request.full_url == 'https://portal.example.test/portal/api/identity/users'
        assert json.loads(request.data) == {'aud': 'geo'}
        assert request.get_header('X-portal-client') == 'geo'
        assert request.get_header('X-portal-client-key') == 'directory-test-key-' * 3
        assert opened.call_args.kwargs['timeout'] == 3
        assert directory._NoRedirect().redirect_request(None, None, 302, '', {}, 'https://other.test') is None
    finally:
        response.stop()


@pytest.mark.parametrize('kind', ['missing_subject', 'duplicate_subject', 'duplicate_name', 'invalid_active', 'missing_users'])
def test_invalid_directory_is_rejected(authority, kind):
    if kind == 'missing_subject':
        authority['users'][0].pop('sub')
    elif kind == 'duplicate_subject':
        authority['users'][1]['sub'] = 'sub-a'
    elif kind == 'duplicate_name':
        authority['users'][1]['username'] = ' ALICE '
    elif kind == 'invalid_active':
        authority['users'][0]['active'] = 'true'
    else:
        authority = {}
    response, _ = mock_response(authority)
    try:
        with pytest.raises(directory.DirectoryUnavailable):
            directory.reviewers()
    finally:
        response.stop()


def test_missing_configuration_and_authority_failure_deny(authority, monkeypatch):
    with patch.object(directory.urllib.request.OpenerDirector, 'open', side_effect=urllib.error.URLError('offline')):
        with pytest.raises(directory.DirectoryUnavailable):
            directory.reviewers()
    monkeypatch.delenv('GEO_PORTAL_IDENTITY_CLIENT_KEY')
    with patch.object(directory.urllib.request.OpenerDirector, 'open') as opened:
        with pytest.raises(directory.DirectoryUnavailable):
            directory.reviewers()
        opened.assert_not_called()


@pytest.mark.parametrize('url', ['https://[invalid', 'https://name:password@portal.example.test', 'file:///tmp/portal'])
def test_invalid_directory_url_fails_closed(authority, monkeypatch, url):
    monkeypatch.setenv('GEO_PORTAL_URL', url)
    with patch.object(directory.urllib.request.OpenerDirector, 'open') as opened:
        with pytest.raises(directory.DirectoryUnavailable):
            directory.reviewers()
        opened.assert_not_called()
