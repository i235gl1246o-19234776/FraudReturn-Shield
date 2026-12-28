#Тесты RAG-варианта ассистента: retrieval, extractive-ответ, abstain, LLM-путь (мок)
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag.service import RagService, chunk_markdown, ABSTAIN_ANSWER

QA_PATH = os.path.join(ROOT, 'other', 'qa.json')
DOCS_DIR = os.path.join(ROOT, 'other', 'rag_docs')


@pytest.fixture(scope='module')
def rag():
    return RagService(qa_path=QA_PATH, docs_dir=DOCS_DIR, llm_fn=None, use_llm=False)


def test_corpus_loaded(rag):
    assert len(rag.docs) > 100
    #в qa.json 100 записей, одна с пустым вопросом — она пропускается
    assert rag.source_counts.get('qa.json') == 99
    assert rag.source_counts.get('model_facts.md', 0) >= 3
    ids = [d['id'] for d in rag.docs]
    assert len(ids) == len(set(ids))


def test_retrieval_finds_known_qa(rag):
    q = 'Какой штраф уплачивает Продавец, если Товар не соответствует требованиям к упаковке и маркировке?'
    res = rag.retrieve(q, top_k=3)
    assert res and res[0]['relevant']
    assert res[0]['kind'] == 'qa'
    assert 'упаковк' in res[0]['title'].lower()


def test_extractive_answer(rag):
    ans = rag.answer('Как формируется накладная?')
    assert ans['mode'] == 'extractive'
    assert 'накладная' in ans['answer'].lower()
    assert ans['sources'] and ans['llm_used'] is False


def test_answers_from_docs_corpus(rag):
    ans = rag.answer('Какой порог BLOCK в политике решений?')
    assert ans['mode'] == 'extractive'
    assert '0.1765' in ans['answer']
    assert any(s['source'] == 'model_facts.md' for s in ans['sources'])


def test_abstain_on_irrelevant_question(rag):
    ans = rag.answer('Как приготовить борщ с пампушками?')
    assert ans['mode'] == 'abstain'
    assert ans['answer'] == ABSTAIN_ANSWER
    assert ans['sources'] == []


def test_greeting(rag):
    ans = rag.answer('привет')
    assert ans['mode'] == 'greeting'
    assert 'Привет' in ans['answer']


def test_empty_query(rag):
    ans = rag.answer('   ')
    assert ans['mode'] == 'empty'


def test_llm_generation_uses_context(rag):
    seen = {}

    def fake_llm(prompt: str, system: str) -> str:
        seen['prompt'] = prompt
        seen['system'] = system
        return 'Транспортная накладная [1].'

    svc = RagService(qa_path=QA_PATH, docs_dir=DOCS_DIR, llm_fn=fake_llm)
    ans = svc.answer('Как формируется накладная?')
    assert ans['mode'] == 'llm' and ans['llm_used'] is True
    assert ans['answer'] == 'Транспортная накладная [1].'
    assert 'накладная' in seen['prompt'].lower()
    assert 'ТОЛЬКО предоставленный контекст' in seen['system']
    assert ans['sources']


def test_llm_failure_falls_back_to_extractive(rag):
    def broken_llm(prompt: str, system: str) -> str:
        raise RuntimeError('LLM unavailable')

    svc = RagService(qa_path=QA_PATH, docs_dir=DOCS_DIR, llm_fn=broken_llm)
    ans = svc.answer('Как формируется накладная?')
    assert ans['mode'] == 'extractive'
    assert 'накладная' in ans['answer'].lower()


def test_llm_not_called_on_abstain():
    calls = []

    def fake_llm(prompt: str, system: str) -> str:
        calls.append(prompt)
        return 'выдуманный ответ'

    svc = RagService(qa_path=QA_PATH, docs_dir=DOCS_DIR, llm_fn=fake_llm)
    ans = svc.answer('Как приготовить борщ с пампушками?')
    assert ans['mode'] == 'abstain' and not calls


def test_dense_retrieval_with_fake_embeddings():
    #простая детерминированная эмбеддинг-функция: вектор по наличию ключевых слов
    vocab = ['накладная', 'штраф', 'порог', 'граф', 'возврат', 'приемка', 'модель', 'блог']

    def fake_embed(text: str) -> np.ndarray:
        low = text.lower()
        return np.array([1.0 if w in low else 0.0 for w in vocab] + [0.01], dtype=np.float64)

    svc = RagService(qa_path=QA_PATH, docs_dir=DOCS_DIR, embedding_fn=fake_embed, use_llm=False)
    res = svc.retrieve('Какой порог BLOCK?', top_k=3)
    assert res and res[0]['dense'] is not None
    assert any(d['dense'] is not None for d in res)
    ans = svc.answer('Какой порог BLOCK в политике решений?')
    assert ans['mode'] == 'extractive' and '0.1765' in ans['answer']


def test_set_embedding_fn_resets_cache():
    svc = RagService(qa_path=QA_PATH, docs_dir=DOCS_DIR, use_llm=False)
    assert svc._doc_embeddings is None
    svc.set_embedding_fn(lambda t: np.ones(4, dtype=np.float64))
    res = svc.retrieve('накладная', top_k=2)
    assert svc._doc_embeddings is not None
    assert res


def test_chunk_markdown():
    md = '# Раздел 1\n\nПервый абзац.\n\nВторой абзац.\n\n## Раздел 2\n\nТекст раздела два.'
    chunks = chunk_markdown(md, 'doc.md')
    assert len(chunks) == 2
    assert chunks[0]['title'] == 'Раздел 1' and 'Второй абзац' in chunks[0]['text']
    assert chunks[1]['title'] == 'Раздел 2'
