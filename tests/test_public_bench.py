import json
from pathlib import Path

from prism_memory.eval import public_bench as pb
from prism_memory.eval.matched_baselines import _episode_docs, run_matched_bench


def test_deterministic_match_handles_case_and_articles():
    assert pb.deterministic_match('The GPS system is not functioning correctly', 'GPS system not functioning correctly')
    assert pb.deterministic_match('yes', 'yes')
    assert not pb.deterministic_match('no', 'yes')
    assert not pb.deterministic_match('', 'yes')


def test_session_text_includes_speakers_and_dia_ids():
    text = pb._session_text([
        {'speaker': 'Caroline', 'dia_id': 'D1:1', 'text': 'Hello'},
        {'role': 'user', 'content': 'Hi there'},
    ])
    assert 'Caroline [D1:1]: Hello' in text
    assert 'user: Hi there' in text


def test_retrieve_in_process_synthetic():
    sessions = [
        {'session_id': 's1', 'date': '2023-05-07', 'text': 'Caroline went to the LGBTQ support group.'},
        {'session_id': 's2', 'date': '2023-05-08', 'text': 'Caroline bought groceries.'},
    ]
    hits = pb.retrieve_in_process(sessions, 'When did Caroline go to the LGBTQ support group?', 'bm25', top_k=2)
    assert hits and hits[0]['session_id'] == 's1'
    prism_hits = pb.retrieve_in_process(sessions, 'LGBTQ support group', 'prism_retrieval', top_k=2)
    assert prism_hits and prism_hits[0]['session_id'] == 's1'


def test_loaders_and_runner_with_monkeypatched_tmp_data(tmp_path, monkeypatch):
    longmemeval = [{
        'question_id': 'q1',
        'question_type': 'single-session-user',
        'question': 'Where did the user go?',
        'answer': 'the park',
        'question_date': '2024-01-01',
        'haystack_dates': ['2024-01-01'],
        'haystack_session_ids': ['s1'],
        'haystack_sessions': [[{'role': 'user', 'content': 'I went to the park.'}]],
        'answer_session_ids': ['s1'],
    }]
    locomo = [{
        'sample_id': 'conv-x',
        'conversation': {
            'speaker_a': 'A', 'speaker_b': 'B',
            'session_1_date_time': '2023-05-07',
            'session_1': [{'speaker': 'A', 'dia_id': 'D1:1', 'text': 'I went to the park.'}],
        },
        'qa': [{'question': 'Where did A go?', 'answer': 'the park', 'evidence': ['D1:1'], 'category': 4}],
    }]
    lme = tmp_path / 'longmemeval_oracle.json'
    loc = tmp_path / 'locomo10.json'
    lme.write_text(json.dumps(longmemeval), encoding='utf-8')
    loc.write_text(json.dumps(locomo), encoding='utf-8')
    mapping = {'longmemeval_oracle': lme, 'locomo10': loc}
    monkeypatch.setattr(pb, 'download_public_data', lambda name, dest_dir=None: mapping[name])

    lme_samples = pb.load_longmemeval(limit_samples=1)
    assert lme_samples[0]['questions'][0]['evidence_session_ids'] == ['s1']
    loc_samples = pb.load_locomo(limit_samples=1, questions_per_sample=1)
    assert loc_samples[0]['questions'][0]['evidence_session_ids'] == ['session_1']

    out = tmp_path / 'public.json'
    res = pb.run_public_bench(
        benchmarks=('longmemeval',),
        limit_samples=1,
        questions_per_sample=1,
        systems=('bm25', 'prism_retrieval'),
        client=None,
        out_path=out,
    )
    assert out.exists()
    assert res['metrics']['bm25']['questions'] == 1
    assert res['metrics']['bm25']['errors'] == 0
    assert res['metrics']['bm25']['retrieval_hit_rate'] == 1.0
    assert res['rows'][0]['error'] is None


def test_matched_bench_offline_bm25_slice(tmp_path):
    out = tmp_path / 'matched.json'
    res = run_matched_bench(
        split='dev', personas=1, limit=1, systems=('bm25',), client=None,
        use_dense=False, out_path=out,
    )
    assert out.exists()
    assert res['metrics']['bm25']['questions'] == 1
    assert res['rows'][0]['system'] == 'bm25'
    assert res['scope'].startswith('reduced matched-protocol')


def test_episode_docs_shape():
    from datetime import datetime, timezone
    eps = [{
        'id': 'e1', 'text': 'hello', 'observed_at': datetime(2024, 1, 1, tzinfo=timezone.utc),
        'evidence': [{'predicate': 'p1'}, {'predicate': 'p1'}, {'predicate': 'p2'}],
    }]
    docs = _episode_docs(eps)
    assert docs[0]['id'] == 'e1'
    assert docs[0]['predicates'] == ['p1', 'p2']


class _FakeClient:
    model = 'fake-local'
    calls = 0
    tokens = 0

    def chat(self, messages):
        self.calls += 1
        self.tokens += 10
        return {'answer': 'yes'}


def test_matched_bench_external_adapter_path(tmp_path, monkeypatch):
    from prism_memory.ledger.episodes import episodes
    from prism_memory.schema.models import Observation

    # Use the real dev dataset to get one persona and patch the external
    # subprocess runner to return its first episode for every question.
    import json
    from prism_memory.eval import matched_baselines as mb
    data = json.loads((mb.ROOT / 'data' / 'dev.json').read_text(encoding='utf-8'))
    persona = data['personas'][0]
    eps = episodes([Observation.model_validate(e) for e in persona['events']])

    def fake_external(system, _eps, questions, **kwargs):
        return ([[{'id': 'm1', 'episode_id': eps[0]['id'], 'text': 'declared memory', 'score': 1.0}] for _ in questions],
                {'stats': {'adds': 1}, 'adapter_errors': 0})

    monkeypatch.setattr(mb, '_run_external_persona', fake_external)
    client = _FakeClient()
    out = tmp_path / 'matched-ext.json'
    res = mb.run_matched_bench(split='dev', personas=1, limit=1, systems=('mem0',), client=client,
                               use_dense=False, out_path=out)
    assert out.exists()
    assert res['metrics']['mem0']['questions'] == 1
    assert res['rows'][0]['answer'] == 'yes'
    assert res['system_meta']['mem0']['stats']['adds'] == 1
