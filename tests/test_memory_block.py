"""Tests for the read-only extended memory block view (tiers, attributes, L1-L4, anomalies)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json

from fastapi.testclient import TestClient
import pytest

from prism_memory.api.app import create_app
from prism_memory.memory_block import (
    AUTHORIZATION,
    LEVEL_DEFS,
    build_memory_block,
    relationship_level,
    render_memory_block_html,
)
from prism_memory.schema.models import Claim, Observation, Policy
from prism_memory.storage.store import Store

D = datetime(2026, 12, 10, 9, tzinfo=timezone.utc)


def obs(event_id, claims, *, context=None, start=D, activity='call', place='home', channel='authenticated_user', user='u'):
    return Observation(
        event_id=event_id,
        user_id=user,
        recording_id=event_id,
        recording_start=start,
        media_start_s=0,
        duration_s=30,
        activity=activity,
        place=place,
        context=context or {},
        quality=1.0,
        consent=True,
        claims=claims,
        channel=channel,
    )


def claim(predicate, value, memory_type='behavioural', *, source='user_action', polarity=1, quality=0.9):
    return Claim(predicate=predicate, value=value, memory_type=memory_type, source_class=source,
                 polarity=polarity, quality=quality, quote=f'{predicate}={value}')


@pytest.mark.parametrize('name,level', [
    ('mom', 'L1'), ('MOM', 'L1'), ('contact:mom', 'L1'),
    ('dad', 'L1'),
    ('close friend', 'L1'), ('close_friend', 'L1'), ('Close-Friend', 'L1'),
    ('friend', 'L2'),
    ('school_friend', 'L2'), ('school friend', 'L2'), ('school-friend', 'L2'),
    ('colleague', 'L2'), ('contact:colleague', 'L2'),
    ('relative', 'L2'),
    ('family_doctor', 'L3'), ('family doctor', 'L3'), ('family-doctor', 'L3'),
    ('delivery_partner', 'L3'), ('delivery partner', 'L3'), ('delivery-partner', 'L3'),
    ('delivery_person', 'L3'),
    ('unknown', 'L3'), (None, 'L3'), ('', 'L3'),
    ('spam', 'L4'), ('scam', 'L4'),
    ('business partner', 'L3'),
])
def test_relationship_levels(name, level):
    info = relationship_level(name)
    assert info['level'] == level
    assert info['label'] == LEVEL_DEFS[level]['label']
    assert info['affection'] == LEVEL_DEFS[level]['affection']
    assert info['long_term_protected'] == LEVEL_DEFS[level]['long_term_protected']


@pytest.mark.parametrize('name', ['business partner', 'stranger', 'promo', 'family'])
def test_unlisted_label_becomes_unknown(name):
    unlisted = relationship_level(name)
    assert unlisted['level'] == 'L3'
    assert unlisted['relationship'] == 'unknown'


def test_delivery_person_is_aliased_to_delivery_partner():
    alias = relationship_level('delivery_person')
    assert alias['level'] == 'L3'
    assert alias['relationship'] == 'delivery_partner'
    assert relationship_level('Delivery-Person')['relationship'] == 'delivery_partner'


def test_level_policy_ordering():
    l1, l2, l3, l4 = (relationship_level(x) for x in ('mom', 'colleague', 'delivery_partner', 'spam'))
    assert l1['affection'] == 1.0 > l2['affection'] > l3['affection'] > l4['affection'] < 0
    assert l1['long_term_protected'] and l2['long_term_protected']
    assert not l3['long_term_protected'] and not l4['long_term_protected']
    assert 'anomalies_short_term_only' in l1['long_term_memory_policy']
    assert 'promote_only_by_explicit_user' in l3['long_term_memory_policy']
    assert 'never_store_as_relationship' in l4['long_term_memory_policy']
    assert 'auto_decline' in l4['handling']


def test_memory_block_extra_attributes_tiers_and_html(tmp_path):
    s = Store(tmp_path / 'block.sqlite')
    try:
        s.ingest(obs('pref', [claim('drink', 'tea', 'preference', source='explicit_user', quality=1)], start=D), 'pref')
        s.ingest(obs('working', [claim('current_task', 'email', 'working', source='explicit_user', quality=1)], start=D), 'working')
        s.ingest(obs('sem', [claim('profession', 'engineer', 'semantic', source='explicit_user', quality=1)], start=D), 'sem')
        s.policy_put(Policy(user_id='u', policy_id='mute-night', scope='general', text='Mute after 22:00'))

        # Current (<= 2h)
        cur = build_memory_block(s, 'u', ['general'], ['general'], as_of=D + timedelta(hours=1), owner=True)
        by_pred = {r['predicate']: r for r in cur['memories']}
        pref = by_pred['drink']
        assert pref['memory_id'] == pref['id']
        assert pref['record_type'] == 'preference'
        assert pref['tier'] == 'current'
        assert pref['summary'] == pref['statement']
        assert pref['review_status'] == 'approved'
        assert pref['evidence_count'] == 1 and pref['supporting_count'] == 1 and pref['contradicting_count'] == 0
        assert pref['source_class'] == 'explicit_user'
        assert isinstance(pref['detectors'], list)
        assert 0.0 <= pref['confidence'] <= 1.0
        assert pref['age_seconds'] == pytest.approx(3600.0)
        assert pref['age_days'] == pytest.approx(0.04)
        # Working memory is current and carries an expiry + TTL.
        work = by_pred['current_task']
        assert work['tier'] == 'current' and work['ttl_s'] == 7200 and work['expires_at']
        # Timeless semantic memory is long_term.
        assert by_pred['profession']['tier'] == 'long_term'
        # Rules / policies are part of the memory block view.
        rule = next(r for r in cur['rules'] if r['memory_id'] == 'policy:mute-night')
        assert rule['record_type'] == 'policy' and rule['tier'] == 'long_term' and rule['summary'] == 'Mute after 22:00'
        assert cur['authorization'] == AUTHORIZATION and cur['store_persisted'] is False
        assert cur['view'] == 'read_only_projection'
        assert cur['summary']['by_tier']['current'] >= 2
        assert all(r['authorization'] == AUTHORIZATION for r in cur['memories'])

        # Short-term (<= 7 days)
        short = build_memory_block(s, 'u', ['general'], ['general'], as_of=D + timedelta(days=3), owner=True)
        assert {r['predicate']: r['tier'] for r in short['memories']}['drink'] == 'short_term'

        # Long-term (> 7 days for time-based types)
        long = build_memory_block(s, 'u', ['general'], ['general'], as_of=D + timedelta(days=10), owner=True)
        assert {r['predicate']: r['tier'] for r in long['memories']}['drink'] == 'long_term'

        # HTML view renders the extended attributes, escapes content, and includes relationships/rules.
        page = render_memory_block_html(cur, title='PRISM test memory block')
        for needle in ('relationship levels', 'anomaly', 'tier', 'confidence', 'evidence (sup/contra)',
                       'detectors', 'relationship level', 'what it says', 'rules / policies'):
            assert needle in page
        assert 'Mute after 22:00' in page
        assert '<script>function f()' in page
    finally:
        s.close()


def test_html_escapes_model_controlled_text(tmp_path):
    s = Store(tmp_path / 'esc.sqlite')
    try:
        s.ingest(obs('x', [claim('note', '<b>unsafe</b>', 'preference', source='explicit_user', quality=1)]), 'x')
        block = build_memory_block(s, 'u', ['general'], ['general'], owner=True)
        page = render_memory_block_html(block)
        assert '&lt;b&gt;unsafe&lt;/b&gt;' in page
        assert '<b>unsafe</b>' not in page
    finally:
        s.close()


def test_fight_and_missed_call_is_transient_anomaly_not_long_term(tmp_path):
    s = Store(tmp_path / 'anomaly.sqlite')
    try:
        # Explicit friendship memory (long-term, approved).
        s.ingest(obs(
            'seed-friend',
            [claim('friend_status', 'friend', 'relationship', source='explicit_user', quality=1)],
            context={'relationship': 'friend', 'counterpart': 'Sam'},
            start=D - timedelta(days=3), activity='statement',
        ), 'seed-friend')

        # One fight + two missed/declined calls over two days (same user action evidence).
        s.ingest(obs(
            'fight-1',
            [
                claim('conflict_with_friend', 'fight', 'episodic', source='explicit_user', quality=1),
                claim('call_action_friend', 'decline', 'behavioural', source='user_action', quality=0.9),
            ],
            context={'relationship': 'friend', 'counterpart': 'Sam'}, start=D,
        ), 'fight-1')
        s.ingest(obs(
            'fight-2',
            [claim('call_action_friend', 'decline', 'behavioural', source='user_action', quality=0.9)],
            context={'relationship': 'friend', 'counterpart': 'Sam'}, start=D + timedelta(days=1),
        ), 'fight-2')

        beliefs = s.scoped('beliefs', 'u', ['general'], ['general'])
        friend = next(b for b in beliefs if b['predicate'] == 'friend_status' and b['value'] == 'friend')
        assert friend['epistemic_status'] == 'active' and friend['approval_status'] == 'approved'
        # The new negative call behaviour is unapproved candidate evidence, not an active long-term fact.
        call_decline = next(b for b in beliefs if b['predicate'] == 'call_action_friend' and b['value'] == 'decline')
        assert call_decline['epistemic_status'] == 'candidate' and call_decline['approval_status'] == 'pending'
        # No active relationship-type belief negates the friendship.
        assert not [b for b in beliefs if b['memory_type'] == 'relationship' and b['asserted_polarity'] == -1
                    and b['epistemic_status'] == 'active']

        block = build_memory_block(s, 'u', ['general'], ['general'], owner=True)
        rel = next(r for r in block['relationship_levels'] if r['relationship'] == 'friend')
        assert rel['level'] == 'L2' and rel['effective_level'] == 'L2'
        assert rel['anomaly'] is True and rel['anomaly_kind'] == 'transient_negative_interaction'
        assert rel['anomaly_count'] >= 1 and rel['anomaly_tier'] in ('current', 'short_term')
        assert rel['long_term_memory_affected'] is False
        assert rel['relationship_memory_changed'] is False
        assert rel['long_term_protected'] is True
        assert 'Do not change the stable L2 relationship memory' in rel['recommended_handling']

        conflict_record = next(r for r in block['memories'] if r['predicate'] == 'conflict_with_friend')
        assert conflict_record['anomaly'] is True
        assert conflict_record['relationship'] == 'friend'
        assert conflict_record['relationship_level']['level'] == 'L2'
        assert conflict_record['effective_relationship_level'] == 'L2'
        assert conflict_record['anomaly_detail']['long_term_memory_affected'] is False
        assert conflict_record['anomaly_detail']['relationship_memory_changed'] is False
        assert conflict_record['tier'] != 'long_term' or conflict_record['approval_status'] != 'approved'
        assert call_decline['id'] in rel['anomaly_belief_ids']

        # Explicit user correction is the only thing that changes the relationship memory.
        s.ingest(obs(
            'correction',
            [claim('friend_status', 'friend', 'relationship', source='user_correction', polarity=-1, quality=1)],
            context={'relationship': 'friend', 'counterpart': 'Sam'},
            start=D + timedelta(days=2), activity='statement',
        ), 'correction')
        after = build_memory_block(s, 'u', ['general'], ['general'], owner=True)
        changed = next(r for r in after['relationship_levels'] if r['relationship'] == 'friend')
        assert changed['relationship_memory_changed'] is True and changed['changed_by'] == 'explicit_user'
        assert changed['effective_level'] == 'L3'
        assert changed['explicit_change_evidence_ids']
        assert changed['anomaly'] is False
    finally:
        s.close()


def test_l1_anomaly_keeps_level_and_relationship_belief(tmp_path):
    s = Store(tmp_path / 'l1.sqlite')
    try:
        s.ingest(obs(
            'mom-seed',
            [claim('mom_priority', 'always_answer', 'relationship', source='explicit_user', quality=1)],
            context={'relationship': 'mom', 'counterpart': 'Mom'}, start=D - timedelta(days=5), activity='statement',
        ), 'mom-seed')
        # A missed/ignored call from mom after a conflict.
        s.ingest(obs(
            'mom-fight',
            [claim('missed_call_from_mom', 'ignored', 'episodic', source='explicit_user', quality=1),
             claim('call_action_mom', 'decline', 'behavioural', source='user_action', quality=0.9)],
            context={'relationship': 'mom', 'counterpart': 'Mom'}, start=D,
        ), 'mom-fight')
        block = build_memory_block(s, 'u', ['general'], ['general'], owner=True)
        mom = next(r for r in block['relationship_levels'] if r['relationship'] == 'mom')
        assert mom['level'] == 'L1' and mom['effective_level'] == 'L1'
        assert mom['anomaly'] is True and mom['long_term_memory_affected'] is False
        assert mom['relationship_memory_changed'] is False
        rec = next(r for r in block['memories'] if r['predicate'] == 'mom_priority')
        assert rec['tier'] == 'long_term' and rec['approval_status'] == 'approved'
        assert rec['relationship_level']['affection'] == 1.0
        assert rec['epistemic_status'] == 'active'
    finally:
        s.close()


def test_nonexplicit_negative_relationship_claim_stays_candidate_and_anomaly(tmp_path):
    s = Store(tmp_path / 'nonexplicit.sqlite')
    try:
        s.ingest(obs(
            'mom-seed',
            [claim('mom_priority', 'always_answer', 'relationship', source='explicit_user', quality=1)],
            context={'relationship': 'mom', 'counterpart': 'Mom'}, start=D - timedelta(days=4), activity='statement',
        ), 'mom-seed')
        # A perception-style single negative relationship-status assertion must not become active.
        s.ingest(obs(
            'mom-negative-sensor',
            [claim('relationship_status', 'no_longer_friend', 'relationship', source='sensor_context', quality=0.8)],
            context={'relationship': 'mom', 'counterpart': 'Mom'}, start=D, activity='statement',
        ), 'mom-negative-sensor')
        beliefs = s.scoped('beliefs', 'u', ['general'], ['general'])
        stable = next(b for b in beliefs if b['predicate'] == 'mom_priority')
        assert stable['epistemic_status'] == 'active' and stable['approval_status'] == 'approved'
        negative = [b for b in beliefs if b['predicate'] == 'relationship_status']
        assert negative and all(b['epistemic_status'] != 'active' and b['approval_status'] == 'pending' for b in negative)
        block = build_memory_block(s, 'u', ['general'], ['general'], owner=True)
        mom = next(r for r in block['relationship_levels'] if r['relationship'] == 'mom')
        assert mom['level'] == 'L1' and mom['effective_level'] == 'L1'
        assert mom['anomaly'] is True and mom['relationship_memory_changed'] is False
        assert mom['long_term_memory_affected'] is False
        assert stable['id'] in [r['id'] for r in block['memories'] if r['epistemic_status'] == 'active']
    finally:
        s.close()


def test_memory_block_projection_is_read_only_and_does_not_mutate_database(tmp_path):
    from prism_memory.eval.personas4 import seed_personas4

    s = Store(tmp_path / 'readonly.sqlite')
    try:
        data = json.loads((__import__('pathlib').Path(__file__).resolve().parents[1] / 'data' / 'personas_4_rich.json').read_text(encoding='utf-8'))
        seed_personas4(s, data)

        def dump():
            tables = ('events', 'episodes', 'evidence', 'beliefs', 'policies', 'approvals', 'questions', 'audit', 'search')
            return {t: [tuple(row) for row in s.db.execute('SELECT * FROM ' + t + ' ORDER BY rowid')] for t in tables}

        before = dump()
        block = build_memory_block(s, 'aarav', ['general'], ['general'], owner=True)
        assert block['summary']['total_memories'] > 0
        assert block['relationship_levels']
        _ = render_memory_block_html(block)
        # Also build as a reader and with an as_of replay.
        build_memory_block(s, 'aarav', ['general'], ['general'], owner=False)
        build_memory_block(s, 'aarav', ['general'], ['general'], owner=True, as_of=D)
        assert dump() == before
    finally:
        s.close()


def test_l3_unknown_and_l4_spam_handling(tmp_path):
    s = Store(tmp_path / 'l34.sqlite')
    try:
        s.ingest(obs(
            'unknown-1',
            [claim('call_action_unknown', 'reply_now', 'behavioural', source='user_action', quality=0.8)],
            context={'relationship': 'unknown', 'counterpart': 'Unknown number'}, start=D,
        ), 'unknown-1')
        s.ingest(obs(
            'spam-1',
            [claim('call_action_spam', 'reply_now', 'behavioural', source='user_action', quality=0.8)],
            context={'relationship': 'spam', 'counterpart': 'Promo caller'}, start=D + timedelta(days=1),
        ), 'spam-1')
        block = build_memory_block(s, 'u', ['general'], ['general'], owner=True)
        rels = {r['relationship']: r for r in block['relationship_levels']}
        unknown = rels['unknown']
        assert unknown['level'] == 'L3' and unknown['long_term_protected'] is False
        assert unknown['anomaly'] is False
        assert 'promote_only_by_explicit_user' in unknown['long_term_memory_policy']
        spam = rels['spam']
        assert spam['level'] == 'L4' and spam['affection'] < 0 and spam['trust'] == 'untrusted'
        assert spam['long_term_protected'] is False
        assert 'never_store_as_relationship' in spam['long_term_memory_policy']
        assert 'auto_decline' in spam['handling']
        rec = next(r for r in block['memories'] if r['predicate'] == 'call_action_spam')
        assert rec['relationship_level']['level'] == 'L4'
        assert rec['long_term_protected'] is False
    finally:
        s.close()


def test_memory_block_api_roles_scopes_and_as_of(tmp_path, monkeypatch):
    tokens = {
        'owner': {'user_id': 'u', 'role': 'owner', 'scopes': ['general', 'private'], 'sensitivities': ['general', 'private', 'sensitive']},
        'reader': {'user_id': 'u', 'role': 'reader', 'scopes': ['general'], 'sensitivities': ['general']},
        'other': {'user_id': 'u2', 'role': 'reader', 'scopes': ['general'], 'sensitivities': ['general']},
        'sensor': {'user_id': 'u', 'role': 'perception', 'scopes': ['general'], 'sensitivities': ['general']},
    }
    monkeypatch.setenv('PRISM_CLIENT_TOKENS', json.dumps(tokens))
    s = Store(tmp_path / 'api.sqlite')
    try:
        # Public explicit preference (approved + active), plus a single unapproved user-action candidate.
        s.ingest(obs('pub', [claim('drink', 'tea', 'preference', source='explicit_user', quality=1)], start=D), 'pub')
        s.ingest(obs('cand', [claim('secret_candidate', 'x', 'behavioural', source='user_action', quality=0.8)], start=D), 'cand')
        # Private scope explicit statement.
        priv = obs('priv', [claim('private_note', 'hidden', 'semantic', source='explicit_user', quality=1)], start=D)
        priv.consent_scope = 'private'
        priv.sensitivity = 'private'
        s.ingest(priv, 'priv')
        with TestClient(create_app(s)) as c:
            h = lambda tok: {'Authorization': 'Bearer ' + tok}
            owner = c.get('/v1/memory-block', headers=h('owner'))
            assert owner.status_code == 200, owner.text
            data = owner.json()
            assert data['authorization'] == 'not_determined_by_memory'
            assert data['store_persisted'] is False and data['view'] == 'read_only_projection'
            preds = {r['predicate'] for r in data['memories']}
            assert {'drink', 'secret_candidate', 'private_note'} <= preds
            assert any(r['memory_id'] == 'policy:' for r in data['rules']) is False
            pref = next(r for r in data['memories'] if r['predicate'] == 'drink')
            for key in ('memory_id', 'record_type', 'summary', 'tier', 'age_seconds', 'evidence_count',
                        'supporting_count', 'contradicting_count', 'source_class', 'detectors',
                        'relationship', 'relationship_level', 'anomaly', 'authorization'):
                assert key in pref
            assert pref['authorization'] == 'not_determined_by_memory'

            reader = c.get('/v1/memory-block', headers=h('reader'))
            assert reader.status_code == 200, reader.text
            rdata = reader.json()
            assert rdata['user_id'] == 'u' and rdata['authorization'] == 'not_determined_by_memory'
            assert {r['predicate'] for r in rdata['memories']} == {'drink'}
            assert 'private_note' not in reader.text and 'secret_candidate' not in reader.text
            assert all(r['approval_status'] == 'approved' and r['epistemic_status'] == 'active'
                       for r in rdata['memories'])

            # Reading another user's block is forbidden; an own-user reader sees only their own (empty) block.
            assert c.get('/v1/memory-block', params={'user_id': 'u'}, headers=h('other')).status_code == 403
            other_own = c.get('/v1/memory-block', headers=h('other'))
            assert other_own.status_code == 200 and other_own.json()['user_id'] == 'u2'
            assert other_own.json()['memories'] == [] and 'drink' not in other_own.text
            assert c.get('/v1/memory-block', headers=h('sensor')).status_code == 403
            assert c.get('/v1/memory-block', headers=h('bad')).status_code == 401
            naive = c.get('/v1/memory-block', params={'as_of': '2026-12-10T09:00:00'}, headers=h('owner'))
            assert naive.status_code == 422
            hist = c.get('/v1/memory-block', params={'as_of': '2026-12-10T11:00:00Z'}, headers=h('owner'))
            assert hist.status_code == 200 and hist.json()['as_of'] == '2026-12-10T11:00:00+00:00'
    finally:
        s.close()
