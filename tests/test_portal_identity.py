import json

from backend.app.portal_identity import resolve
from backend.app.api.auth_routes import me
from types import SimpleNamespace

SECRET = 'geo-gateway-test-' * 3


def headers(name='alice', subject='subject-1'):
    return {'x-portal-secret': SECRET, 'x-portal-user': name, 'x-portal-subject': subject, 'x-portal-role': 'user'}


def test_stable_subject_owns_data_even_after_rename(monkeypatch):
    monkeypatch.delenv('GEO_PORTAL_OWNER_BINDINGS', raising=False)
    first = resolve(headers(), SECRET)
    assert first['username'] == resolve(headers('renamed'), SECRET)['username']
    assert first['username'] != resolve(headers(subject='subject-2'), SECRET)['username']
    assert first['username'] != 'alice'
    assert me(SimpleNamespace(state=SimpleNamespace(user=first)))['username'] == 'alice'


def test_missing_or_forged_subject_and_gateway_rejected():
    assert resolve(headers(subject=''), SECRET) is None
    assert resolve(headers(), 'wrong') is None
    assert resolve({**headers(), 'x-portal-secret': 'wrong'}, SECRET) is None


def test_only_explicit_unique_mapping_can_use_legacy_data(monkeypatch):
    monkeypatch.setenv('GEO_PORTAL_OWNER_BINDINGS', json.dumps({'subject-1': 'old-name'}))
    assert resolve(headers(), SECRET)['username'] == 'old-name'
    monkeypatch.setenv('GEO_PORTAL_OWNER_BINDINGS', json.dumps({'subject-1': 'alice', 'subject-2': 'ALICE'}))
    assert resolve(headers(), SECRET) is None


def test_legacy_approval_requires_reviewed_owner_mapping(monkeypatch):
    from backend.app.services.project_store import is_approver
    step = {'name': 'Review', 'username': 'alice'}
    monkeypatch.delenv('GEO_PORTAL_OWNER_BINDINGS', raising=False)
    assert not is_approver(step, resolve(headers(), SECRET))
    monkeypatch.setenv('GEO_PORTAL_OWNER_BINDINGS', json.dumps({'subject-1': 'alice'}))
    user = resolve(headers(name='renamed'), SECRET)
    assert is_approver(step, user)
    assert not is_approver(step, resolve(headers(subject='subject-2'), SECRET))
    assert me(SimpleNamespace(state=SimpleNamespace(user=user)))['owner_key'] == 'alice'
