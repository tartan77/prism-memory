"""AMI 2018 replay: no future labels, and the evaluation runs end to end on a tiny fixture."""
import random
import zipfile

from prism_memory.ingest.ami2018_adapter import (
    _BETA_VARIANTS, evaluate_ami2018, label_available_at, replay, replay_simple,
)


def _rows(n=300, seed=1):
    rng, t, rows = random.Random(seed), 1_526_000_000, []
    for i in range(n):
        t += rng.choice([1, 20, 90, 600, 40_000])
        delay = rng.choice([5, 60, 119, 500, 4000])
        rows.append(dict(user_id='ami-u1', row_id=i, priority=0, package='com.whatsapp', category='messaging',
                         time_posted=t, time_removed=t + delay, delay_s=delay, attended_quickly=int(delay <= 120),
                         ringer_mode='normal', idle=0, interactive=rng.randint(0, 1), screen_state=1, flags=0))
    return rows


def test_predictions_ignore_labels_not_yet_known():
    rows = _rows()
    for cut in (40, 150, 260):
        now = rows[cut]['time_posted']
        # Flip every outcome that could not have been observed by `now`.
        changed = [dict(r) for r in rows]
        for r in changed:
            if label_available_at(r) >= now:
                r['attended_quickly'] ^= 1
                r['time_removed'] = r['time_posted'] + (5 if r['attended_quickly'] else 500)
        for cfg in _BETA_VARIANTS.values():
            assert replay(rows, cfg, 14.0)[:cut + 1] == replay(changed, cfg, 14.0)[:cut + 1]
        a, b = replay_simple(rows), replay_simple(changed)
        assert a[0][:cut + 1] == b[0][:cut + 1] and a[1][:cut + 1] == b[1][:cut + 1]


def test_evaluation_runs_on_fixture(tmp_path):
    lines = [f"('1', {r['row_id']}, 0, 0, 'com.whatsapp', {r['time_posted']}, {r['time_removed']}, "
             f"1, 0, 1, 0, '0', 0, 2, 0, {r['interactive']}, 2, 1, 17)," for r in _rows()]
    archive = tmp_path / 'fixture.zip'
    with zipfile.ZipFile(archive, 'w') as zf:
        zf.writestr('elton_notifications.sql', '\n'.join(lines))
    _, res = evaluate_ami2018(archive, out_path=tmp_path / 'out.json')
    assert res['total_test_events'] == 90
    assert len(res['ablation_steps']) == len(_BETA_VARIANTS) - 1
    assert set(_BETA_VARIANTS) < set(res['systems'])
    # The headline comparator must be the best non-PRISM row, including ablation steps.
    others = {k: v['top1_accuracy'] for k, v in res['systems'].items() if k != 'prism_episode_beta'}
    assert res['best_comparator_vs_prism']['best_comparator'] == max(others, key=others.get)
