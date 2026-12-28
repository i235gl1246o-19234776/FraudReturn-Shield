#E2E-проверка RAG-режима через Go (/api/chat, /api/chat/rag)
import io
import sys
import time

import httpx

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
BASE = 'http://localhost:8083'


def ask(message, mode=None, path='/api/chat'):
    payload = {'message': message}
    if mode:
        payload['mode'] = mode
    t0 = time.time()
    r = httpx.post(BASE + path, json=payload, timeout=120)
    return r.json(), time.time() - t0


cases = [
    ('Какой порог BLOCK в политике решений?', None, '/api/chat/rag'),
    ('Как формируется накладная?', 'rag', '/api/chat'),
    ('Как формируется накладная?', None, '/api/chat'),
    ('Как приготовить борщ с пампушками?', 'rag', '/api/chat'),
    ('привет', 'rag', '/api/chat'),
]
for msg, mode, path in cases:
    data, dt = ask(msg, mode, path)
    sources = data.get('sources') or []
    print(f'\n[{path} mode={mode}] {msg}  ({dt:.2f}s)')
    print('  mode:', data.get('mode'), '| response:', (data.get('response') or '')[:200].replace('\n', ' '))
    if sources:
        print('  sources:', [(s.get('title', '')[:50], s.get('source')) for s in sources[:3]])

health = httpx.get(BASE + '/api/stats', timeout=10)
print('\nGo /api/stats status:', health.status_code)
