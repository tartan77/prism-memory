"""Multi-memory retrieval and grounded-answer fallback checks."""
import subprocess

import pytest

from prism_memory.eval import runner
from prism_memory.eval.runner import ABSTAIN, answer_rule
from prism_memory.retrieval.search import requested_groups, select_multi_memory


def _doc(i, group, value, *, time='2026-10-01', fallback=False):
    d = {'id': i, 'group': group, 'value': value, 'text': f'{group} {value}',
         'time': time, 'context': {}, 'evidence': [f'ev-{i}'], 'source': 'belief'}
    if fallback:
        d['fallback'] = True
        d['source'] = 'user_action'
    return d


def test_requested_groups_and_select_one_memory_per_predicate():
    docs = [
        _doc('1', 'declines_calls_in_meetings', 'no'),
        _doc('2', 'cycles_to_work', 'yes'),
        _doc('3', 'reads_after_dinner', 'yes'),
    ]
    query = 'Current states: declines_calls_in_meetings, cycles_to_work, reads_after_dinner'
    ranked = [docs[2], docs[0], docs[1]]
    assert requested_groups(query, docs) == ['declines_calls_in_meetings', 'cycles_to_work', 'reads_after_dinner']
    selected = select_multi_memory(query, ranked, k=5)
    assert [d['group'] for d in selected] == ['declines_calls_in_meetings', 'cycles_to_work', 'reads_after_dinner']


def test_single_fact_query_selects_single_best_memory():
    docs = [_doc('1', 'drinks_tea', 'yes'), _doc('2', 'cycles_to_work', 'yes')]
    query = 'What is the current drinks_tea?'
    assert [d['id'] for d in select_multi_memory(query, docs, k=5)] == ['1']


def test_fallback_evidence_is_retrieved_but_answer_stays_grounded():
    fallback = _doc('raw', 'drinks_tea', 'yes', fallback=True)
    belief = _doc('belief', 'drinks_tea', 'no')
    query = {'query': 'What is the current drinks_tea?', 'context': {}, 'type': 'current'}
    selected = select_multi_memory(query['query'], [fallback, belief], k=5)
    assert len(selected) == 1 and selected[0]['id'] == 'belief'
    assert answer_rule([fallback, belief], query) == 'no'
    assert answer_rule([fallback], query) == ABSTAIN


def test_bundle_answer_uses_belief_and_abstains_for_uncovered_fact():
    docs = [
        _doc('b1', 'declines_calls_in_meetings', 'no'),
        _doc('raw', 'cycles_to_work', 'no', fallback=True),
    ]
    query = {
        'query': 'Current states: declines_calls_in_meetings, cycles_to_work',
        'context': {},
        'type': 'bundle',
    }
    assert answer_rule(select_multi_memory(query['query'], docs, k=5), query) == 'no | ' + ABSTAIN


def test_bundle_rule_abstains_when_paraphrase_omits_predicate_list():
    docs = [_doc('b1', 'declines_calls_in_meetings', 'no')]
    query = {
        'query': 'In order, report whether the user currently turns down calls; drinks tea.',
        'context': {},
        'type': 'bundle',
    }
    assert answer_rule(select_multi_memory(query['query'], docs, k=5), query) == ABSTAIN


def test_frozen_config_check_fails_closed_when_git_cannot_verify(monkeypatch):
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ['git', 'show'])

    monkeypatch.setattr(runner.subprocess, 'run', fail)
    with pytest.raises(RuntimeError, match='could not be verified'):
        runner.verify('test')


def test_frozen_config_check_fails_closed_on_empty_git_output(monkeypatch):
    monkeypatch.setattr(runner.subprocess, 'run', lambda *a, **k: subprocess.CompletedProcess(a[0], 0, b'', b''))
    with pytest.raises(RuntimeError, match='could not be verified'):
        runner.verify('test')
