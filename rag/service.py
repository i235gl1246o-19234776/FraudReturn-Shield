#RAG-сервис: гибридный retrieval + генерация ответа по найденному контексту.
import json
import os
import re
import threading
from typing import Callable, Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi

TOKEN_RE = re.compile(r'[\wа-яё]+')
GREETING_RE = re.compile(r'^\s*(привет|здравствуй(те)?|добрый (день|вечер)|доброе утро|хай|hello|hi)\b', re.I)

#стоп-слова (функциональные слова), чтобы BM25 не матчил «вопросы» по предлогам и союзам
STOPWORDS = frozenset('''
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было
вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас
нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть надо ней для мы тебя их
чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот того потому этого какой
совсем ним здесь этом один почти мой тем чтобы ее сейчас были куда зачем всех никогда можно при
наконец два об другой хоть после над больше тот через эти нас про всего них какая много разве три
эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой им более всегда конечно
всю между это какое какие каком какую каким которая которое которые которого которой которых
котором которую данный данная данное данные данного данной также тоже ещё еще даже лишь только
него неё них нём вами нами ими тобой собой своё свои своя своих своим своей свою будет будем будете
будут являться является являются должен должна должно должны можно нужно надо
'''.split())


def tokenize(text: str) -> List[str]:
    return [t for t in TOKEN_RE.findall((text or '').lower()) if len(t) > 1 and t not in STOPWORDS]


ABSTAIN_ANSWER = ('В базе знаний нет точного ответа на этот вопрос. '
                  'Попробуйте переформулировать, используя термины из документации '
                  '(например: «штраф», «накладная», «приёмка», «порог», «граф»).')

SYSTEM_PROMPT = (
    'Ты — ассистент системы FraudReturn Shield (обнаружение мошеннических возвратов). '
    'Отвечай на русском языке, кратко и по делу. Используй ТОЛЬКО предоставленный контекст. '
    'Если в контексте нет ответа — ответь ровно: «В базе знаний нет точного ответа на этот вопрос.». '
    'Не придумывай факты. В конце укажи использованные источники в формате [1], [2].'
)


def chunk_markdown(text: str, source: str, max_chars: int = 900) -> List[Dict]:
    """Режет markdown на чанки по заголовкам/абзацам (без разрыва абзаца)."""
    chunks = []
    sections = re.split(r'\n(?=#{1,4}\s)', text or '')
    n = 0
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        m = re.match(r'#{1,4}\s*(.+)', sec)
        title = m.group(1).strip() if m else os.path.basename(source)
        body = re.sub(r'^#{1,4}\s*.*\n?', '', sec, count=1, flags=re.M).strip()
        if not body:
            continue
        parts = [p.strip() for p in re.split(r'\n\s*\n', body) if p.strip()]
        cur = ''
        for p in parts:
            candidate = (cur + '\n\n' + p).strip() if cur else p
            if len(candidate) <= max_chars:
                cur = candidate
            else:
                if cur:
                    chunks.append({'id': f'doc-{n}', 'title': title, 'text': cur,
                                   'source': os.path.basename(source), 'kind': 'doc'})
                    n += 1
                cur = p
        if cur:
            chunks.append({'id': f'doc-{n}', 'title': title, 'text': cur,
                           'source': os.path.basename(source), 'kind': 'doc'})
            n += 1
    return chunks


def _default_llm_fn() -> Optional[Callable[[str, str], str]]:
    """OpenAI-совместимый Chat Completions, если заданы env-переменные."""
    base_url = os.getenv('RAG_LLM_BASE_URL', '').strip()
    if not base_url:
        return None
    api_key = os.getenv('RAG_LLM_API_KEY', '').strip()
    model = os.getenv('RAG_LLM_MODEL', 'gpt-4o-mini').strip()

    def call(prompt: str, system: str) -> str:
        import httpx
        headers = {'Content-Type': 'application/json'}
        if api_key:
            headers['Authorization'] = f'Bearer {api_key}'
        resp = httpx.post(
            base_url.rstrip('/') + '/chat/completions', headers=headers, timeout=30.0,
            json={
                'model': model, 'temperature': 0.1, 'max_tokens': 500,
                'messages': [{'role': 'system', 'content': system},
                             {'role': 'user', 'content': prompt}],
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return (data['choices'][0]['message'].get('content') or '').strip()

    return call


class RagService:
    def __init__(self, qa_path: str = 'other/qa.json', docs_dir: str = 'other/rag_docs',
                 embedding_fn: Optional[Callable[[str], np.ndarray]] = None,
                 llm_fn: Optional[Callable[[str, str], str]] = None,
                 use_llm: Optional[bool] = None,
                 top_k: int = 4):
        self.qa_path = qa_path
        self.docs_dir = docs_dir
        self.embedding_fn = embedding_fn
        self.llm_fn = llm_fn if llm_fn is not None else (_default_llm_fn() if use_llm is not False else None)
        self.top_k = top_k
        self.docs: List[Dict] = []
        self.source_counts: Dict[str, int] = {}
        self._doc_embeddings: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._load_corpus()

    #--- корпус ---
    def _load_corpus(self):
        docs: List[Dict] = []
        if self.qa_path and os.path.exists(self.qa_path):
            try:
                with open(self.qa_path, 'r', encoding='utf-8-sig') as f:
                    qa = json.load(f)
                for i, item in enumerate(qa or []):
                    q = str(item.get('question', '')).strip()
                    a = str(item.get('answer', '')).strip()
                    if q and a:
                        docs.append({'id': f'qa-{i}', 'title': q, 'text': a,
                                     'source': os.path.basename(self.qa_path), 'kind': 'qa'})
            except Exception as e:
                print(f'[WARN] RAG: не удалось загрузить QA {self.qa_path}: {e}')
        if self.docs_dir and os.path.isdir(self.docs_dir):
            for name in sorted(os.listdir(self.docs_dir)):
                if not name.lower().endswith(('.md', '.txt')):
                    continue
                path = os.path.join(self.docs_dir, name)
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        raw = f.read()
                    if name.lower().endswith('.md'):
                        docs.extend(chunk_markdown(raw, name))
                    else:
                        for j, part in enumerate(p for p in re.split(r'\n\s*\n', raw) if p.strip()):
                            docs.append({'id': f'{name}-{j}', 'title': name, 'text': part.strip(),
                                         'source': name, 'kind': 'doc'})
                except Exception as e:
                    print(f'[WARN] RAG: не удалось прочитать {path}: {e}')
        self.docs = docs
        self.source_counts = {}
        for d in docs:
            self.source_counts[d['source']] = self.source_counts.get(d['source'], 0) + 1
        #BM25 по заголовку+тексту (заголовок QA — сам вопрос, поэтому вес вопроса учтён)
        corpus = [tokenize(d['title'] + ' ' + d['text']) or ['_'] for d in docs]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def set_embedding_fn(self, fn: Optional[Callable[[str], np.ndarray]]):
        """Подключает/меняет функцию эмбеддингов (например, после загрузки BERT)."""
        with self._lock:
            self.embedding_fn = fn
            self._doc_embeddings = None

    def _ensure_embeddings(self) -> Optional[np.ndarray]:
        if self.embedding_fn is None or not self.docs:
            return None
        with self._lock:
            if self._doc_embeddings is not None:
                return self._doc_embeddings
            try:
                arr = np.array([self.embedding_fn(d['title'] + '\n' + d['text']) for d in self.docs],
                               dtype=np.float64)
                #L2-нормализация на случай не-единичных векторов
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                self._doc_embeddings = arr / norms
            except Exception as e:
                print(f'[WARN] RAG: эмбеддинги недоступны ({e}), остаёмся на BM25')
                self._doc_embeddings = None
            return self._doc_embeddings

    #--- поиск ---
    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        """Гибридный поиск: BM25 + dense. Возвращает top-k с оценками и флагом релевантности."""
        top_k = top_k or self.top_k
        if not self.docs or self.bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        bm25_raw = np.asarray(self.bm25.get_scores(tokens), dtype=float)
        max_bm25 = float(bm25_raw.max()) if bm25_raw.size else 0.0
        bm25_norm = bm25_raw / max_bm25 if max_bm25 > 0 else np.zeros_like(bm25_raw)

        dense = None
        embs = self._ensure_embeddings()
        if embs is not None:
            try:
                q = np.asarray(self.embedding_fn(query), dtype=np.float64)
                qn = np.linalg.norm(q)
                if qn > 0:
                    dense = embs @ (q / qn)
            except Exception as e:
                print(f'[WARN] RAG: ошибка query-эмбеддинга ({e}), только BM25')
                dense = None

        if dense is not None:
            final = 0.55 * np.clip(dense, 0.0, 1.0) + 0.45 * bm25_norm
        else:
            final = bm25_norm

        order = np.argsort(-final)[:top_k]
        out = []
        for idx in order:
            b = float(bm25_raw[idx])
            d = float(dense[idx]) if dense is not None else None
            #порог релевантности: сильный BM25, или сильный dense, или их сочетание
            relevant = (b >= 3.0) or (d is not None and d >= 0.62) or \
                       (d is not None and d >= 0.45 and b >= 1.5)
            doc = self.docs[idx]
            out.append({
                'id': doc['id'], 'title': doc['title'], 'text': doc['text'],
                'source': doc['source'], 'kind': doc['kind'],
                'score': round(float(final[idx]), 4), 'bm25': round(b, 4),
                'dense': round(d, 4) if d is not None else None,
                'relevant': bool(relevant),
            })
        return out

    #--- генерация ---
    def _build_prompt(self, query: str, contexts: List[Dict]) -> str:
        lines = ['Контекст (фрагменты базы знаний):']
        for i, c in enumerate(contexts, 1):
            lines.append(f'[{i}] ({c["source"]}) {c["title"]}\n{c["text"]}')
        lines.append('')
        lines.append(f'Вопрос пользователя: {query}')
        return '\n'.join(lines)

    def answer(self, query: str) -> Dict:
        """Полный RAG-ответ: {answer, sources, mode, retrieved, llm_used}."""
        query = (query or '').strip()
        if not query:
            return {'answer': 'Пожалуйста, задайте вопрос словами.', 'sources': [],
                    'mode': 'empty', 'retrieved': 0, 'llm_used': False}
        if GREETING_RE.match(query):
            return {'answer': 'Привет! Я AI-помощник FraudReturn Shield. '
                              'Задайте вопрос по документации или о работе системы.',
                    'sources': [], 'mode': 'greeting', 'retrieved': 0, 'llm_used': False}

        candidates = self.retrieve(query)
        relevant = [c for c in candidates if c['relevant']]
        if not relevant:
            return {'answer': ABSTAIN_ANSWER, 'sources': [], 'mode': 'abstain',
                    'retrieved': len(candidates), 'llm_used': False}

        sources = [{'id': c['id'], 'title': c['title'], 'source': c['source'],
                    'score': c['score']} for c in relevant[:3]]

        #1) LLM-генерация по контексту (если настроена)
        if self.llm_fn is not None:
            try:
                prompt = self._build_prompt(query, relevant)
                text = (self.llm_fn(prompt, SYSTEM_PROMPT) or '').strip()
                if text:
                    return {'answer': text, 'sources': sources, 'mode': 'llm',
                            'retrieved': len(candidates), 'llm_used': True}
            except Exception as e:
                print(f'[WARN] RAG: LLM недоступна ({e}), extractive fallback')

        #2) Extractive fallback: предпочитаем QA-пары, иначе лучший документ
        qa = [c for c in relevant if c['kind'] == 'qa']
        best = qa[0] if qa else relevant[0]
        answer = best['text'].strip()
        return {'answer': answer, 'sources': sources, 'mode': 'extractive',
                'retrieved': len(candidates), 'llm_used': False}
