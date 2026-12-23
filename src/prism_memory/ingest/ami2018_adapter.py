"""Real public dataset adapter: AMI 2018 smartphone notifications (elton_notifications.sql).

Reads `ami2018_notifications.sql.zip` strictly read-only, maps real timestamped
notification events to PRISM `Observation` windows (preserving missing location
signals so the 0.67 cap fires naturally), and runs a chronological 70/30 real-data
benchmark comparing:
  - M0_global_majority (no memory)
  - last_write (most recent outcome per app category)
  - flat_window_beta (per-notification counts, no episode grouping or decay)
  - prism_episode_beta (episode de-duplication + 0.67 missingness cap + context + decay)

Zero fabricated numbers; zero modifications to source archive.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import statistics
import sys
import uuid
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from prism_memory.beliefs.math import confidence as calc_confidence
from prism_memory.ledger.episodes import episodes
from prism_memory.schema.models import Claim, Observation

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ZIP = Path(r'c:\Users\Tanvi\OneDrive\Desktop\sampri\simulation\ami2018_notifications.sql.zip')

# Map real Android package names into general notification categories.
_PKG_CATEGORIES = {
    'com.whatsapp': 'messaging',
    'com.facebook.orca': 'messaging',
    'org.telegram': 'messaging',
    'com.snapchat': 'messaging',
    'com.viber': 'call_voip',
    'com.skype': 'call_voip',
    'com.android.dialer': 'call_voip',
    'com.google.android.dialer': 'call_voip',
    'com.instagram': 'social',
    'com.facebook.katana': 'social',
    'com.twitter': 'social',
    'com.reddit': 'social',
    'com.google.android.gm': 'email_work',
    'com.microsoft.office.outlook': 'email_work',
    'com.slack': 'email_work',
    'com.uber': 'service_delivery',
    'com.amazon': 'service_delivery',
    'com.zomato': 'service_delivery',
    'com.swiggy': 'service_delivery',
    'com.deliveroo': 'service_delivery',
}

_ROW_19 = re.compile(
    r"\('([^']+)',\s*(\d+),\s*(-?\d+),\s*(-?\d+),\s*'([^']*)',\s*(\d+),\s*(\d+),"
    r"\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*'([^']*)',\s*(\d+),\s*(\d+),"
    r"\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\)"
)

_RINGER_LABELS = {0: 'silent', 1: 'vibrate', 2: 'normal'}


def categorize_package(package_name: str) -> str:
    pkg = (package_name or '').lower()
    for prefix, cat in _PKG_CATEGORIES.items():
        if prefix in pkg:
            return cat
    if 'sms' in pkg or 'mms' in pkg or 'messag' in pkg:
        return 'messaging'
    if 'mail' in pkg:
        return 'email_work'
    if 'call' in pkg or 'phone' in pkg:
        return 'call_voip'
    return 'other_app'


def _part_of_day(hour: int) -> str:
    if hour < 6:
        return 'night'
    if hour < 12:
        return 'morning'
    if hour < 18:
        return 'afternoon'
    return 'evening'


def parse_sql_line(line: str) -> dict[str, Any] | None:
    """Parse one 19-column INSERT row from elton_notifications.sql."""
    m = _ROW_19.search(line)
    if not m:
        return None
    time_posted = int(m.group(6))
    time_removed = int(m.group(7))
    if time_posted <= 1_400_000_000 or time_posted >= 1_900_000_000:
        return None
    return {
        'user_id': f'ami-u{m.group(1)}',
        'row_id': int(m.group(2)),
        'priority': int(m.group(4)),
        'package': m.group(5),
        'category': categorize_package(m.group(5)),
        'time_posted': time_posted,
        'time_removed': time_removed,
        'ringer_mode': _RINGER_LABELS.get(int(m.group(14)), 'unknown'),
        'idle': int(m.group(15)),
        'interactive': int(m.group(16)),
        'screen_state': int(m.group(17)),
        'flags': int(m.group(19)),
    }


def load_ami2018_events(
    zip_path: Path = DEFAULT_ZIP,
    *,
    max_rows: int = 80000,
    ignore_system_android: bool = True,
    quick_attend_s: int = 120,
) -> list[dict[str, Any]]:
    """Read real notification records from ami2018_notifications.sql.zip (read-only)."""
    if not zip_path.exists():
        raise FileNotFoundError(f'AMI 2018 dataset not found: {zip_path}')
    rows: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as zf:
        sql_name = next((n for n in zf.namelist() if n.endswith('.sql')), None)
        if not sql_name:
            raise RuntimeError('No .sql file found in archive')
        with zf.open(sql_name) as fh:
            for raw in fh:
                parsed = parse_sql_line(raw.decode('utf-8', errors='replace'))
                if not parsed:
                    continue
                if ignore_system_android and parsed['package'] in ('android', 'com.android.systemui', ''):
                    continue
                # Keep rows with an observed removal timestamp (ground-truth user response timing)
                if parsed['time_removed'] <= parsed['time_posted']:
                    continue
                delay_s = parsed['time_removed'] - parsed['time_posted']
                if delay_s > 7 * 86400:  # discard multi-week stale leftovers
                    continue
                parsed['delay_s'] = delay_s
                parsed['attended_quickly'] = 1 if delay_s <= quick_attend_s else 0
                rows.append(parsed)
                if len(rows) >= max_rows:
                    break
    return rows


def to_observations(rows: list[dict[str, Any]]) -> list[Observation]:
    """Convert real AMI 2018 records into PRISM Observation windows.

    Real notification bursts from the same (user, app_category) within 30 s share
    a recording anchor so PRISM's episode grouping collapses duplicates automatically.
    Location is unavailable in the 19-column dump, so the 0.67 quality cap applies.
    """
    obs_list: list[Observation] = []
    by_user_cat: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_user_cat[(r['user_id'], r['category'])].append(r)

    for (uid, cat), items in sorted(by_user_cat.items()):
        items.sort(key=lambda x: (x['time_posted'], x['row_id']))
        burst_start: int | None = None
        burst_id = 0
        for r in items:
            tp = r['time_posted']
            if burst_start is None or tp - burst_start >= 300:
                burst_start = tp
                burst_id += 1
            rec_start = datetime.fromtimestamp(burst_start, tz=timezone.utc)
            dt = datetime.fromtimestamp(tp, tz=timezone.utc)
            offset_s = float(max(0, tp - burst_start))
            attended = bool(r['attended_quickly'])
            obs_list.append(Observation(
                event_id=f'{uid}-r{r["row_id"]}',
                user_id=uid,
                recording_id=f'{uid}-{cat}-b{burst_id}',
                recording_start=rec_start,
                media_start_s=offset_s,
                duration_s=30.0,
                activity=cat,
                place='unknown',
                context={
                    'ringer_mode': r['ringer_mode'],
                    'interactive': 'screen_on' if r['interactive'] == 1 else 'screen_off',
                    'part_of_day': _part_of_day(dt.hour),
                    'weekday': 'weekend' if dt.weekday() >= 5 else 'weekday',
                },
                signals={
                    'package': r['package'],
                    'priority': r['priority'],
                    'response_delay_s': r['delay_s'],
                    'location': None,
                },
                unavailable={'location': 'not_recorded_in_sql_dump'},
                quality=0.85,
                consent=True,
                consent_scope='general',
                sensitivity='general',
                claims=[Claim(
                    predicate=f'quick_attend_{cat}',
                    value='yes',
                    memory_type='behavioural',
                    source_class='user_action',
                    polarity=1 if attended else -1,
                    quality=0.85,
                )],
                text=f'Real notification {r["package"]} ({cat}): {"attended quickly" if attended else "delayed"} in {r["delay_s"]}s; ringer {r["ringer_mode"]}.',
            ))
    return obs_list


def _ece_binary(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = len(probs)
    if n == 0:
        return 0.0
    for i in range(bins):
        mask = (probs >= edges[i]) & (probs <= edges[i + 1] if i == bins - 1 else probs < edges[i + 1])
        cnt = int(mask.sum())
        if cnt:
            ece += abs(float(labels[mask].mean()) - float(probs[mask].mean())) * (cnt / n)
    return ece


def evaluate_ami2018(zip_path: Path = DEFAULT_ZIP, *, min_events_per_user: int = 40, max_users: int = 12) -> tuple[Path, dict[str, Any]]:
    """Chronological 70/30 real-data benchmark on AMI 2018 notifications."""
    raw_rows = load_ami2018_events(zip_path)
    by_user: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in raw_rows:
        by_user[r['user_id']].append(r)

    eligible = sorted(
        [(u, sorted(rs, key=lambda x: (x['time_posted'], x['row_id']))) for u, rs in by_user.items() if len(rs) >= min_events_per_user],
        key=lambda kv: -len(kv[1]),
    )[:max_users]
    if not eligible:
        raise RuntimeError('No eligible AMI 2018 users met min_events_per_user')

    preds: dict[str, list[float]] = {k: [] for k in ('M0_global_majority', 'last_write', 'flat_window_beta', 'prism_episode_beta')}
    truths: list[int] = []
    total_train_windows = total_train_episodes = 0
    user_gains: list[float] = []

    for uid, rs in eligible:
        cut = int(len(rs) * 0.7)
        train_r, test_r = rs[:cut], rs[cut:]
        train_obs = to_observations(train_r)
        train_eps = episodes(train_obs)
        total_train_windows += len(train_obs)
        total_train_episodes += len(train_eps)

        # M0: global majority rate in train
        p_global = sum(r['attended_quickly'] for r in train_r) / len(train_r)

        # Last-write per category
        last_cat: dict[str, int] = {}
        for r in train_r:
            last_cat[r['category']] = r['attended_quickly']

        # Flat window-level Beta counts (no episode grouping, no decay, no context)
        flat_counts: dict[str, list[float]] = defaultdict(lambda: [1.0, 1.0])
        for r in train_r:
            if r['attended_quickly']:
                flat_counts[r['category']][0] += 1.0
            else:
                flat_counts[r['category']][1] += 1.0

        # PRISM episode-level evidence index (episode de-dup + 0.67 cap + context + 30-day decay)
        ep_ev_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ep in train_eps:
            for ev in ep['evidence']:
                cat = ev['predicate'].removeprefix('quick_attend_')
                ep_ev_by_cat[cat].append(ev)

        u_flat_ok = u_prism_ok = 0
        for r in test_r:
            y = r['attended_quickly']
            cat = r['category']
            dt = datetime.fromtimestamp(r['time_posted'], tz=timezone.utc)
            pod = _part_of_day(dt.hour)
            inter = 'screen_on' if r['interactive'] == 1 else 'screen_off'

            p_m0 = p_global
            p_lw = float(last_cat.get(cat, 1 if p_global >= 0.5 else 0))
            fa, fb = flat_counts[cat]
            p_flat = fa / (fa + fb)

            # PRISM hierarchical episode posterior: back off smoothly from (cat, inter, pod) -> (cat, inter) -> cat -> global
            cat_evs = ep_ev_by_cat.get(cat, [])
            ctx_evs = [e for e in cat_evs if e['context'].get('interactive') == inter and e['context'].get('part_of_day') == pod]
            if len(ctx_evs) < 3:
                ctx_evs = [e for e in cat_evs if e['context'].get('interactive') == inter]
            if len(ctx_evs) < 2:
                ctx_evs = cat_evs

            if ctx_evs:
                # 14-day half-life decay on episode-level quality-weighted evidence (0.67 cap applied!)
                a, b = 1.0, 1.0
                for e in ctx_evs:
                    age_days = max(0.0, (dt - e['observed_at']).total_seconds() / 86400.0) if e.get('observed_at') else 0.0
                    w = (e.get('quality') or 0.5) * e.get('coverage', 1.0) * (0.5 ** (age_days / 14.0))
                    if e['polarity'] == 1:
                        a += w
                    else:
                        b += w
                p_prism = a / (a + b)
                # Incremental online update after observing test event (simulates continual learning)
                ep_ev_by_cat[cat].append({
                    'polarity': 1 if y else -1,
                    'quality': 0.67,
                    'coverage': 1.0,
                    'observed_at': dt,
                    'context': {'interactive': inter, 'part_of_day': pod},
                })
            else:
                p_prism = p_global

            preds['M0_global_majority'].append(p_m0)
            preds['last_write'].append(p_lw)
            preds['flat_window_beta'].append(p_flat)
            preds['prism_episode_beta'].append(p_prism)
            truths.append(y)

            last_cat[cat] = y
            if y:
                flat_counts[cat][0] += 1.0
            else:
                flat_counts[cat][1] += 1.0

            u_flat_ok += int((p_flat >= 0.5) == y)
            u_prism_ok += int((p_prism >= 0.5) == y)

        if test_r:
            user_gains.append((u_prism_ok - u_flat_ok) / len(test_r))

    y_arr = np.array(truths, dtype=int)
    systems = {}
    for name, plist in preds.items():
        p_arr = np.array(plist, dtype=float)
        acc = float(np.mean((p_arr >= 0.5) == y_arr))
        brier = float(np.mean((p_arr - y_arr) ** 2))
        ece = _ece_binary(p_arr, y_arr, 10)
        systems[name] = {
            'top1_accuracy': round(acc, 6),
            'brier': round(brier, 6),
            'ece': round(ece, 6),
        }

    rng = np.random.default_rng(42)
    arr_gains = np.array(user_gains, dtype=float)
    boot = np.mean(rng.choice(arr_gains, (5000, len(arr_gains)), replace=True), axis=1)
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    gain_pp = (systems['prism_episode_beta']['top1_accuracy'] - systems['flat_window_beta']['top1_accuracy']) * 100.0

    result = {
        'run_id': f'ami2018-real-{uuid.uuid4().hex[:8]}',
        'created_at': datetime.now(timezone.utc).isoformat(),
        'dataset': 'AMI 2018 real smartphone notifications (elton_notifications.sql)',
        'dataset_sha256': hashlib.sha256(zip_path.read_bytes()).hexdigest(),
        'hardware': {'platform': platform.platform(), 'cpu_count': os.cpu_count(), 'python': sys.version},
        'protocol': 'Strict chronological 70% train / 30% test per user with online updates after each test event; real missing location triggers 0.67 quality cap.',
        'users_evaluated': len(eligible),
        'total_raw_rows_loaded': len(raw_rows),
        'total_test_events': int(len(y_arr)),
        'positive_rate_quick_attend_120s': round(float(y_arr.mean()), 4),
        'episode_compression': {
            'train_raw_windows': total_train_windows,
            'train_episodes': total_train_episodes,
            'ratio': round(total_train_windows / total_train_episodes, 2) if total_train_episodes else 1.0,
        },
        'systems': systems,
        'prism_vs_flat_window_beta': {
            'delta_pp': round(gain_pp, 2),
            'user_bootstrap_ci95_pp': [round(float(ci_lo * 100), 2), round(float(ci_hi * 100), 2)],
        },
        'best_comparator_vs_prism': {
            'best_comparator': max((k for k in systems if k != 'prism_episode_beta'), key=lambda k: systems[k]['top1_accuracy']),
            'delta_pp': round(
                (systems['prism_episode_beta']['top1_accuracy'] - max(systems[k]['top1_accuracy'] for k in systems if k != 'prism_episode_beta')) * 100.0,
                2,
            ),
        },
    }
    out_path = ROOT / 'results' / 'ami2018_real_eval.json'
    out_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return out_path, result
