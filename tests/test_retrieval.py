"""Small deterministic vectors test retrieval mechanics without network downloads."""

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pytest
from typer.testing import CliRunner

from codeqa.api import create_app
from codeqa.chunker import Chunk
from codeqa.cli import app
from codeqa.generator import generate_answer
from codeqa.indexer import CodeIndex, fit_token_budget, tokenize_code
from codeqa.retriever import Retriever, reciprocal_rank_fusion


class CharacterTokenizer:
    def encode(self, text, **kwargs):
        return list(text) + [0, 0]


class FakeEmbedder:
    tokenizer = CharacterTokenizer()
    max_seq_length = 100

    def encode(self, texts, **kwargs):
        return np.array([[1.0, 0.0] if 'retry' in text else [0.0, 1.0] for text in texts])


@pytest.fixture
def index():
    chunks = [Chunk('def retry(): pass', 'retry.py', 1, 1, 'function'),
              Chunk('def login(): pass', 'auth.py', 1, 1, 'function'),
              Chunk('def logout(): pass', 'auth.py', 3, 3, 'function')]
    return CodeIndex(chunks, [[1, 0], [0, 1], [0, 1]], 'test-model', FakeEmbedder())


def test_identifier_tokenization():
    tokens = tokenize_code('retry_with_backoff retryWithBackoff')
    assert {'retry_with_backoff', 'retrywithbackoff', 'retry', 'with', 'backoff'} <= set(tokens)


def test_rank_fusion_rewards_agreement_and_ignores_duplicate_ids():
    fused = reciprocal_rank_fusion([[0, 1], [2, 1]])
    assert max(fused, key=fused.get) == 1
    assert fused[1] == pytest.approx(2 / 62)
    assert reciprocal_rank_fusion([[0, 0]])[0] == pytest.approx(1 / 61)


@pytest.mark.parametrize('mode', ['bm25', 'dense', 'hybrid'])
def test_modes_find_expected_source_and_report_scores(index, mode):
    hit = Retriever(index).search('retry', mode=mode, top_k=1)[0]
    assert hit.chunk.file_path == 'retry.py'
    assert hit.chunk.start_line == 1
    assert ('fusion' if mode == 'hybrid' else mode) in hit.scores


def test_reranker_changes_order_and_preserves_traces(index):
    reranker = SimpleNamespace(predict=lambda pairs: [0 if 'retry' in text else 1 for _, text in pairs])
    hits = Retriever(index, reranker).search('retry', top_k=3)
    assert hits[-1].chunk.file_path == 'retry.py'
    assert all('fusion' in h.scores and 'rerank' in h.scores for h in hits)


def test_persistence_roundtrip(index, tmp_path):
    path = tmp_path / 'index'
    index.save(path)
    loaded = CodeIndex.load(path, FakeEmbedder())
    assert loaded.ids == index.ids
    assert loaded.chunks == index.chunks
    assert Retriever(loaded).search('retry', mode='dense')[0].chunk.file_path == 'retry.py'
    with pytest.raises(FileExistsError):
        index.save(path)


def test_token_splitting_preserves_exact_columns():
    source = '    first = 123\n    second = 456\n'
    chunks = fit_token_budget([Chunk(source, 'test.py', 4, 5, 'function')], CharacterTokenizer(), 12)
    assert ''.join(c.text for c in chunks) == source
    assert all(len(c.text) + 2 <= 12 for c in chunks)
    lines = source.splitlines(keepends=True)
    for chunk in chunks:
        selected = lines[chunk.start_line - 4:chunk.end_line - 3]
        selected[-1] = selected[-1][:chunk.end_column]
        selected[0] = selected[0][chunk.start_column:]
        assert ''.join(selected) == chunk.text


@pytest.mark.parametrize('options', [{'mode': 'wrong'}, {'top_k': 0}, {'top_k': 40, 'candidates': 30}])
def test_invalid_search_options(index, options):
    with pytest.raises(ValueError):
        Retriever(index).search('retry', **options)


def fake_client(answer):
    return SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(
        stop_reason='end_turn', content=[SimpleNamespace(type='text', text=json.dumps(answer))])))


def test_generation_resolves_citations_from_retrieval(index):
    hits = Retriever(index).search('retry', mode='bm25', top_k=1)
    output = generate_answer('retry?', hits, model='test', client=fake_client(
        {'answer': 'The retry function is here [C1].', 'insufficient_evidence': False}))
    assert output['citations'][0]['file_path'] == 'retry.py'
    assert output['citations'][0]['chunk_id'] == hits[0].chunk_id


@pytest.mark.parametrize('answer', ['Unknown source [C9].', 'No citation.'])
def test_generation_rejects_invalid_citations(index, answer):
    hits = Retriever(index).search('retry', mode='bm25', top_k=1)
    with pytest.raises(ValueError):
        generate_answer('retry?', hits, model='test', client=fake_client(
            {'answer': answer, 'insufficient_evidence': False}))


def test_api_retrieval_and_errors(index):
    with TestClient(create_app(Retriever(index))) as client:
        assert client.get('/health').json()['index_loaded']
        result = client.post('/query', json={'question': 'retry', 'mode': 'dense'})
        assert result.status_code == 200
        assert result.json()['results'][0]['chunk']['file_path'] == 'retry.py'
        assert client.post('/query', json={'question': ' '}).status_code == 400
        assert client.post('/query', json={'question': 'retry', 'top_k': 0}).status_code == 422


def test_cli_reads_saved_index_without_loading_models(index, tmp_path):
    path = tmp_path / 'index'
    index.save(path)
    result = CliRunner().invoke(app, ['query', 'retry', '--index', str(path), '--mode', 'bm25'])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)['results'][0]['chunk']['file_path'] == 'retry.py'


def test_nonfinite_reranker_scores_are_rejected(index):
    reranker = SimpleNamespace(predict=lambda pairs: [float('nan')] * len(pairs))
    with pytest.raises(ValueError, match='invalid scores'):
        Retriever(index, reranker).search('retry')


def test_overlong_question_is_not_silently_truncated(index):
    with pytest.raises(ValueError, match='token limit'):
        Retriever(index).search('x' * 101, mode='dense')


def test_generation_missing_configuration_is_actionable(index, monkeypatch):
    monkeypatch.delenv('CODEQA_LLM_MODEL', raising=False)
    with pytest.raises(ValueError, match='CODEQA_LLM_MODEL'):
        generate_answer('retry', Retriever(index).search('retry', mode='bm25'))


def test_metric_values_and_source_evidence_matching(index):
    from scripts.evaluate import first_relevant_rank, metrics
    scores = metrics([1, 6, None, 10])
    assert scores['recall@5'] == 0.25
    assert scores['recall@10'] == 0.75
    assert scores['mrr@30'] == pytest.approx((1 + 1 / 6 + 1 / 10) / 4)
    hits = Retriever(index).search('retry', mode='bm25')
    assert first_relevant_rank(hits, 'retry.py', 1, 'def retry') == 1
    assert first_relevant_rank(hits, 'retry.py', 2, 'def retry') is None
    assert first_relevant_rank(hits, 'retry.py', 1, 'not present') is None


def test_anthropic_sdk_request_and_response_contract(index):
    """Exercise the real SDK over an in-memory HTTP transport, without API spend."""
    import httpx
    from anthropic import Anthropic

    def handle(request):
        assert request.url.path == '/v1/messages'
        body = json.loads(request.content)
        assert body['model'] == 'test-model'
        evidence = json.loads(body['messages'][0]['content'])
        assert evidence['excerpts'][0]['chunk']['file_path'] == 'retry.py'
        assert evidence['excerpts'][0]['label'] == 'C1'
        return httpx.Response(200, json={
            'id': 'msg_test', 'type': 'message', 'role': 'assistant', 'model': 'test-model',
            'content': [{'type': 'text', 'text': json.dumps({
                'answer': 'The function is defined here [C1].', 'insufficient_evidence': False})}],
            'stop_reason': 'end_turn', 'stop_sequence': None,
            'usage': {'input_tokens': 20, 'output_tokens': 10},
        })

    with httpx.Client(transport=httpx.MockTransport(handle)) as transport:
        client = Anthropic(api_key='test-only', http_client=transport)
        answer = generate_answer('retry?', Retriever(index).search('retry', mode='bm25', top_k=1),
                                 model='test-model', client=client)
    assert answer['citations'][0]['start_line'] == 1


def test_provider_auth_failure_has_actionable_message(index):
    import httpx
    from anthropic import Anthropic

    def reject(request):
        return httpx.Response(401, json={'type': 'error', 'error': {
            'type': 'authentication_error', 'message': 'invalid x-api-key'}})

    with httpx.Client(transport=httpx.MockTransport(reject)) as transport:
        client = Anthropic(api_key='test-only', http_client=transport, max_retries=0)
        with pytest.raises(RuntimeError, match='credentials'):
            generate_answer('retry?', Retriever(index).search('retry', mode='bm25'),
                            model='test-model', client=client)


def test_cli_generation_checks_configuration_before_loading_index(monkeypatch, tmp_path):
    monkeypatch.delenv('CODEQA_LLM_MODEL', raising=False)
    result = CliRunner().invoke(app, [
        'query', 'retry', '--generate', '--index', str(tmp_path / 'missing-index'),
    ])
    assert result.exit_code == 1
    assert 'CODEQA_LLM_MODEL' in result.output
    assert 'No such file' not in result.output


def test_api_generation_checks_configuration_before_search(monkeypatch):
    monkeypatch.setenv('CODEQA_LLM_MODEL', 'test-model')
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)

    def unexpected_search(*args, **kwargs):
        pytest.fail('Missing credentials should be detected before retrieval')

    with TestClient(create_app(SimpleNamespace(search=unexpected_search))) as client:
        response = client.post('/query', json={'question': 'retry', 'generate': True})
    assert response.status_code == 400
    assert 'ANTHROPIC_API_KEY' in response.json()['detail']


@pytest.mark.parametrize('provider_fails', [False, True])
def test_owned_generation_client_is_closed(index, monkeypatch, provider_fails):
    from unittest.mock import Mock
    import httpx
    from anthropic import APIConnectionError

    monkeypatch.setenv('CODEQA_LLM_MODEL', 'test-model')
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test-only')
    client = fake_client({'answer': 'The function is here [C1].', 'insufficient_evidence': False})
    client.close = Mock()
    if provider_fails:
        client.messages.create = Mock(side_effect=APIConnectionError(
            request=httpx.Request('POST', 'https://api.anthropic.com/v1/messages')))
    monkeypatch.setattr('anthropic.Anthropic', lambda **kwargs: client)
    hits = Retriever(index).search('retry', mode='bm25')
    if provider_fails:
        with pytest.raises(RuntimeError, match='LLM request failed'):
            generate_answer('retry', hits)
    else:
        assert generate_answer('retry', hits)['citations']
    client.close.assert_called_once()
