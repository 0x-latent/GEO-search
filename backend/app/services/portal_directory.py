"""Application-scoped portal directory for explicit reviewer selection."""
import json
import os
import urllib.request
from urllib.parse import urlsplit


class DirectoryUnavailable(RuntimeError):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def reviewers():
    base = os.environ.get('GEO_PORTAL_URL', '').rstrip('/')
    client = os.environ.get('GEO_PORTAL_IDENTITY_CLIENT_ID', 'geo')
    key = os.environ.get('GEO_PORTAL_IDENTITY_CLIENT_KEY', '')
    try:
        parsed = urlsplit(base)
    except ValueError as exc:
        raise DirectoryUnavailable('审批人员目录地址无效，请联系管理员') from exc
    if (parsed.scheme not in {'http', 'https'} or not parsed.hostname or parsed.username
        or parsed.query or parsed.fragment or not client or len(key) < 32):
        raise DirectoryUnavailable('审批人员目录尚未配置，请联系管理员')
    request = urllib.request.Request(base + '/api/identity/users', method='POST',
        data=json.dumps({'aud': 'geo'}).encode(), headers={'Content-Type': 'application/json',
            'X-Portal-Client': client, 'X-Portal-Client-Key': key})
    try:
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=3) as response:
            raw = response.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError
        data = json.loads(raw)
        rows = data['users']
        if not isinstance(rows, list):
            raise ValueError
        result, subjects, names = [], set(), set()
        for row in rows:
            sub, name = row['sub'], row['username']
            if (not isinstance(sub, str) or not sub.strip() or len(sub) > 128
                or not isinstance(name, str) or not name.strip()
                or type(row.get('active')) is not bool or row.get('role') not in {'user', 'admin'}
                or sub in subjects or name.strip().casefold() in names):
                raise ValueError
            subjects.add(sub)
            names.add(name.strip().casefold())
            if row['active']:
                result.append({'subject': sub, 'username': name.strip()})
        return sorted(result, key=lambda row: row['username'].casefold())
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise DirectoryUnavailable('审批人员目录暂不可用，请稍后重试') from exc
