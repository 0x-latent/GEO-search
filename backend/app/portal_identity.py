"""Gateway-authenticated subject and explicit legacy data ownership mapping."""
import hmac
import json
import os


def resolve(headers, secret):
    if len(secret) < 32 or not hmac.compare_digest(headers.get('x-portal-secret', ''), secret):
        return None
    subject = headers.get('x-portal-subject', '').strip()
    name = headers.get('x-portal-user', '').strip()
    role = headers.get('x-portal-role', 'user').strip()
    if not subject or len(subject) > 128 or not name or role not in {'user', 'admin'}:
        return None
    try:
        bindings = json.loads(os.environ.get('GEO_PORTAL_OWNER_BINDINGS', '{}'))
        if (not isinstance(bindings, dict) or any(not isinstance(k, str) or not k or
            not isinstance(v, str) or not v.strip() or v.startswith('portal-sub:') for k, v in bindings.items())
            or len({v.strip().casefold() for v in bindings.values()}) != len(bindings)):
            return None
    except (ValueError, TypeError):
        return None
    # Existing tables call this field username; it is now an immutable ownership key.
    owner = bindings.get(subject, 'portal-sub:' + subject)
    return {'username': owner, 'display_username': name, 'subject': subject, 'role': role}
