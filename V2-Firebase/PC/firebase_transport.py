"""Small authenticated Firebase RTDB REST client (one instance per worker)."""
import json
import time
from pathlib import Path
from urllib.parse import urlparse

import requests


class FirebaseError(RuntimeError):
    pass


def load_config(path=None):
    path = Path(path or Path(__file__).with_name('firebase_config.json'))
    with path.open(encoding='utf-8-sig') as f:
        cfg = json.load(f)
    for key in ('database_url', 'api_key', 'email', 'password'):
        if not isinstance(cfg.get(key), str) or not cfg[key].strip() or cfg[key].startswith('REPLACE_'):
            raise FirebaseError(f'Fill in {key} in {path.name}')
    url = urlparse(cfg['database_url'])
    if (url.scheme != 'https' or not url.hostname or
        not url.hostname.endswith(('.firebaseio.com', '.firebasedatabase.app')) or
        url.path not in ('', '/') or url.query or url.fragment or url.username or url.password or url.port):
        raise FirebaseError('database_url must be the HTTPS Realtime Database root URL')
    cfg['database_url'] = cfg['database_url'].rstrip('/')
    return cfg


class Firebase:
    def __init__(self, cfg):
        self.cfg = cfg
        self.session = requests.Session()
        self.token = None
        self.refresh_token = None
        self.expiry = 0

    def close(self):
        self.session.close()

    def _request(self, method, url, **kwargs):
        try:
            return self.session.request(method, url, timeout=(4, 6), **kwargs)
        except requests.RequestException as exc:
            # Requests errors may contain the URL with a credential: never log it.
            raise FirebaseError(f'Network error: {type(exc).__name__}') from None

    @staticmethod
    def _json(response, context):
        if not response.ok:
            try:
                error = response.json().get('error', '')
                message = error.get('message', '') if isinstance(error, dict) else str(error)
                # Only expose a small known set of safe error codes.
                safe = {'INVALID_LOGIN_CREDENTIALS', 'EMAIL_NOT_FOUND', 'INVALID_PASSWORD',
                        'USER_DISABLED', 'OPERATION_NOT_ALLOWED', 'INVALID_REFRESH_TOKEN',
                        'TOKEN_EXPIRED', 'API_KEY_INVALID', 'Permission denied'}
                hint = f' ({message})' if message in safe else ''
            except (ValueError, AttributeError):
                hint = ''
            raise FirebaseError(f'{context}: HTTP {response.status_code}{hint}')
        try:
            return response.json()
        except ValueError:
            raise FirebaseError(f'{context}: invalid JSON response') from None

    def _sign_in(self):
        r = self._request('POST', 'https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword',
                          params={'key': self.cfg['api_key']}, json={'email': self.cfg['email'],
                          'password': self.cfg['password'], 'returnSecureToken': True})
        data = self._json(r, 'Firebase sign-in')
        self.token, self.refresh_token = data['idToken'], data['refreshToken']
        self.expiry = time.monotonic() + int(data['expiresIn']) - 60

    def _ensure_token(self):
        if self.token and time.monotonic() < self.expiry:
            return
        if self.refresh_token:
            r = self._request('POST', 'https://securetoken.googleapis.com/v1/token',
                              params={'key': self.cfg['api_key']}, data={'grant_type': 'refresh_token',
                              'refresh_token': self.refresh_token})
            if r.ok:
                data = self._json(r, 'Firebase token refresh')
                self.token, self.refresh_token = data['id_token'], data['refresh_token']
                self.expiry = time.monotonic() + int(data['expires_in']) - 60
                return
            self.refresh_token = None
        self._sign_in()

    def _db(self, method, path, value=None):
        url = self.cfg['database_url'] + '/' + path.strip('/') + '.json'
        for attempt in range(2):
            self._ensure_token()
            params = {'auth': self.token}
            kwargs = {}
            if method == 'PUT':
                params['print'] = 'silent'  # avoid downloading the uploaded image again
                kwargs['json'] = value
            r = self._request(method, url, params=params, **kwargs)
            if r.status_code == 401 and attempt == 0:
                self.expiry = 0
                continue
            if method == 'PUT' and r.status_code == 204:
                return None
            return self._json(r, f'Firebase {method} {path}')

    def get(self, path):
        return self._db('GET', path)

    def put(self, path, value):
        return self._db('PUT', path, value)
