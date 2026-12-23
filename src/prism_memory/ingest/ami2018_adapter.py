"""Real public dataset adapter: AMI 2018 smartphone notifications (elton_notifications.sql).

Reads `ami2018_notifications.sql.zip` strictly read-only, maps real timestamped
notification events to PRISM `Observation` windows (preserving missing location
signals so the 0.67 cap fires naturally), and runs a chronological 50/20/30
(warm-up / half-life selection / test) real-data benchmark comparing:
  - M0_global_majority (no memory)
  - last_write (most recent outcome per app category)
  - flat_window_beta (per-notification counts, no context, decay or grouping)
  - an ablation ladder adding time of day, screen state, decay, quality cap and
    episode grouping (= prism_episode_beta), one at a time

Zero fabricated numbers; zero modifications to source archive.
"""
from __future__ import annotations

import hashlib
import heapq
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
DEFAULT_ZIP = Path(os.environ.get('AMI2018_ZIP') or ROOT / 'data' / 'external' / 'ami2018_notifications.sql.zip')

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


QUICK_S = 120
HALF_LIVES = (7.0, 14.0, 30.0, 60.0, None)

# Ablation ladder: each step adds exactly one thing to the step before it.
_BETA_VARIANTS = {
    'flat_window_beta': {},
    'plus_time_of_day': {'pod': True},
    'plus_screen_state': {'pod': True, 'screen': True},
    'plus_decay': {'pod': True, 'screen': True, 'decay': True},
    'plus_quality_cap': {'pod': True, 'screen': True, 'decay': True, 'cap': True},
    'prism_episode_beta': {'pod': True, 'screen': True, 'decay': True, 'cap': True, 'group': True},
}


def label_available_at(row: dict[str, Any]) -> int:
    """When the outcome is first known: at removal if quick, else once 120 s have passed."""
    return row['time_removed'] if row['attended_quickly'] else row['time_posted'] + QUICK_S


class _Counts:
    """Decayed Beta counts per context key, supporting replacement of an episode's evidence."""

    def __init__(self, half_life_days: float | None, t0: int):
        self.hl, self.t0 = half_life_days, t0
        self.sums: dict[tuple, list[float]] = defaultdict(lambda: [0.0, 0.0, 0])
        self.items: dict[Any, tuple] = {}

    def _scale(self, t: int) -> float:
        return 2.0 ** ((t - self.t0) / 86400.0 / self.hl) if self.hl else 1.0

    def put(self, item: Any, keys: list[tuple], positive: bool, weight: float, t: int) -> None:
        self.drop(item)
        side, scaled = (0 if positive else 1), weight * self._scale(t)
        for k in keys:
            self.sums[k][side] += scaled
            self.sums[k][2] += 1
        self.items[item] = (keys, side, scaled)

    def drop(self, item: Any) -> None:
        if item not in self.items:
            return
        keys, side, scaled = self.items.pop(item)
        for k in keys:
            self.sums[k][side] -= scaled
            self.sums[k][2] -= 1

    def predict(self, levels: list[tuple], t: int) -> float:
        """levels: (key, minimum evidence count), most specific first."""
        for key, need in levels:
            if key in self.sums and self.sums[key][2] >= need:
                break
        a, b, _ = self.sums.get(key, (0.0, 0.0, 0))
        s = self._scale(t)
        return (1.0 + a / s) / (2.0 + (a + b) / s)


def _keys(cat: str, pod: str | None, screen: str | None, cfg: dict) -> list[tuple]:
    levels = []
    screen = screen if cfg.get('screen') else None
    pod = pod if cfg.get('pod') else None
    if screen and pod:
        levels.append(((cat, screen, pod), 3))
    if screen:
        levels.append(((cat, screen), 2))
    elif pod:
        levels.append(((cat, None, pod), 3))
    levels.append(((cat,), 0))
    return levels


def replay(rows: list[dict[str, Any]], cfg: dict, half_life: float | None = None) -> list[float]:
    """Predict every row in posting order, learning only from labels already known by then."""
    obs = {o.event_id: o for o in to_observations(rows)}
    counts = _Counts(half_life, rows[0]['time_posted'])
    bursts: dict[str, list] = defaultdict(list)
    pending: list[tuple[int, int, int]] = []
    preds = []
    for i, r in enumerate(rows):
        now = r['time_posted']
        while pending and pending[0][0] < now:
            _, _, j = heapq.heappop(pending)
            done = rows[j]
            o = obs[f"{done['user_id']}-r{done['row_id']}"]
            cat = done['category']
            if cfg.get('group'):
                # Same grouping code as the ledger, run on the labels known so far.
                bursts[o.recording_id].append(o)
                ev = [e for ep in episodes(bursts[o.recording_id]) for e in ep['evidence']]
                if not ev:  # outcomes conflict inside one episode: no evidence
                    counts.drop(o.recording_id)
                    continue
                e = ev[0]
                keys = _keys(cat, e['context'].get('part_of_day'), e['context'].get('interactive'), cfg)
                counts.put(o.recording_id, [k for k, _ in keys], e['polarity'] == 1,
                           e['quality'] * e['coverage'], int(e['observed_at'].timestamp()))
            else:
                keys = _keys(cat, o.context['part_of_day'], o.context['interactive'], cfg)
                counts.put(j, [k for k, _ in keys], bool(done['attended_quickly']),
                           0.67 if cfg.get('cap') else 1.0, done['time_posted'])
        o = obs[f"{r['user_id']}-r{r['row_id']}"]
        preds.append(counts.predict(_keys(r['category'], o.context['part_of_day'], o.context['interactive'], cfg), now))
        heapq.heappush(pending, (label_available_at(r), r['row_id'], i))
    return preds


def replay_simple(rows: list[dict[str, Any]]) -> tuple[list[float], list[float]]:
    """Global-rate and last-write baselines under the same delayed labels."""
    pending: list[tuple[int, int, int]] = []
    seen = pos = 0
    last: dict[str, int] = {}
    m0, lw = [], []
    for i, r in enumerate(rows):
        while pending and pending[0][0] < r['time_posted']:
            done = rows[heapq.heappop(pending)[2]]
            seen += 1
            pos += done['attended_quickly']
            last[done['category']] = done['attended_quickly']
        p = (pos + 1) / (seen + 2)
        m0.append(p)
        lw.append(float(last.get(r['category'], p >= 0.5)))
        heapq.heappush(pending, (label_available_at(r), r['row_id'], i))
    return m0, lw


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


def evaluate_ami2018(zip_path: Path = DEFAULT_ZIP, *, min_events_per_user: int = 40, max_users: int = 12,
                     out_path: Path | None = None) -> tuple[Path, dict[str, Any]]:
    """Chronological real-data benchmark on AMI 2018 notifications.

    Per user: first 50% warm-up, next 20% picks the decay half-life, last 30% is the test.
    """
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
    splits = [(int(len(rs) * 0.5), int(len(rs) * 0.7)) for _, rs in eligible]

    preds: dict[str, list[np.ndarray]] = {}
    truths = [np.array([r['attended_quickly'] for r in rs[cut:]]) for (_, rs), (_, cut) in zip(eligible, splits)]
    chosen: dict[str, float | None] = {}
    simple = [replay_simple(rs) for _, rs in eligible]
    preds['M0_global_majority'] = [np.array(m[cut:]) for (m, _), (_, cut) in zip(simple, splits)]
    preds['last_write'] = [np.array(l[cut:]) for (_, l), (_, cut) in zip(simple, splits)]
    for name, cfg in _BETA_VARIANTS.items():
        grid = HALF_LIVES if cfg.get('decay') else (None,)
        runs = {hl: [replay(rs, cfg, hl) for _, rs in eligible] for hl in grid}

        def val_brier(hl):
            err = [(p - r['attended_quickly']) ** 2
                   for run, (_, rs), (a, b) in zip(runs[hl], eligible, splits)
                   for p, r in zip(run[a:b], rs[a:b])]
            return float(np.mean(err))

        best = min(grid, key=val_brier)
        if cfg.get('decay'):
            chosen[name] = best
        preds[name] = [np.array(run[cut:]) for run, (_, cut) in zip(runs[best], splits)]

    y_arr = np.concatenate(truths)
    systems = {}
    for name, per_user in preds.items():
        p_arr = np.concatenate(per_user)
        systems[name] = {
            'top1_accuracy': round(float(np.mean((p_arr >= 0.5) == y_arr)), 6),
            'brier': round(float(np.mean((p_arr - y_arr) ** 2)), 6),
            'ece': round(_ece_binary(p_arr, y_arr, 10), 6),
        }

    sizes = np.array([len(t) for t in truths])
    idx = np.random.default_rng(42).integers(0, len(eligible), (5000, len(eligible)))

    def compare(a: str, b: str) -> dict[str, Any]:
        """Accuracy of a minus b, with a bootstrap over users."""
        diff = np.array([np.sum((pa >= 0.5) == t) - np.sum((pb >= 0.5) == t)
                         for pa, pb, t in zip(preds[a], preds[b], truths)])
        lo, hi = np.percentile(diff[idx].sum(1) / sizes[idx].sum(1), [2.5, 97.5])
        return {'delta_pp': round(float(100 * diff.sum() / sizes.sum()), 2),
                'user_bootstrap_ci95_pp': [round(float(100 * lo), 2), round(float(100 * hi), 2)]}

    ladder = list(_BETA_VARIANTS)
    # The strongest non-PRISM system is whichever row is highest, including the
    # ablation steps that are PRISM without one component.
    best_other = max((k for k in systems if k != 'prism_episode_beta'), key=lambda k: systems[k]['top1_accuracy'])
    train_rows = [rs[:cut] for (_, rs), (_, cut) in zip(eligible, splits)]
    windows = sum(len(r) for r in train_rows)
    n_eps = sum(len(episodes(to_observations(r))) for r in train_rows)

    result = {
        'run_id': f'ami2018-real-{uuid.uuid4().hex[:8]}',
        'created_at': datetime.now(timezone.utc).isoformat(),
        'dataset': 'AMI 2018 real smartphone notifications (elton_notifications.sql)',
        'dataset_sha256': hashlib.sha256(zip_path.read_bytes()).hexdigest(),
        'hardware': {'platform': platform.platform(), 'cpu_count': os.cpu_count(), 'python': sys.version},
        'protocol': ('Per user, posting order: 50% warm-up, 20% half-life selection, 30% test. All systems learn online '
                     'and only from labels known before the predicted notification was posted. Offline replay of the '
                     'adapter predictor using the ledger episode grouping; not the belief engine.'),
        'users_evaluated': len(eligible),
        'total_raw_rows_loaded': len(raw_rows),
        'total_test_events': int(len(y_arr)),
        'positive_rate_quick_attend_120s': round(float(y_arr.mean()), 4),
        'episode_compression': {'train_raw_windows': windows, 'train_episodes': n_eps,
                                'ratio': round(windows / n_eps, 2) if n_eps else 1.0},
        'half_life_days': chosen,
        'systems': systems,
        'ablation_steps': {f'{b} vs {a}': compare(b, a) for a, b in zip(ladder, ladder[1:])},
        'prism_vs_flat_window_beta': compare('prism_episode_beta', 'flat_window_beta'),
        'prism_vs_last_write': compare('prism_episode_beta', 'last_write'),
        'best_comparator_vs_prism': {'best_comparator': best_other,
                                     **compare('prism_episode_beta', best_other)},
    }
    out_path = out_path or ROOT / 'results' / 'ami2018_real_eval.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return out_path, result
