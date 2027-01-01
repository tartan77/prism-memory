"""`prism w2 ...`"""
from __future__ import annotations
import csv
import json
import time
from pathlib import Path
import typer
import typer.core



class _Group(typer.core.TyperGroup):
    """Expected refusals (no consent, bad file, unknown id) print one line instead of a traceback."""

    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except (PermissionError, ValueError, KeyError, FileNotFoundError) as e:
            typer.echo(f"Refused: {e.args[0] if isinstance(e, KeyError) else e}", err=True)
            raise typer.Exit(1) from None


w2 = typer.Typer(no_args_is_help=True, cls=_Group)
ROOT = Path(__file__).resolve().parents[3]
DB = typer.Option(Path("runtime/prism.sqlite"), help="Database file")


def _engine(db):
    from prism_memory.storage.store import Store
    from .llm import LocalModel
    from .persona_store import PersonaStore
    from .pipeline import Worklet2
    if str(db) != ":memory:":
        Path(db).parent.mkdir(parents=True, exist_ok=True)
    return Worklet2(PersonaStore(Store(db)), LocalModel.from_env())


def _now():
    return int(time.time() * 1000)


def _show(x):
    typer.echo(json.dumps(x, indent=2, ensure_ascii=False))


@w2.command()
def demo():
    """Run the mentor's scenarios on a synthetic user and print the outcome of each."""
    from .demo import PRESETS, Demo
    d = Demo(_engine(":memory:"), "demo-persona")
    for p in PRESETS:
        r = d.ring(**{k: v for k, v in p.items() if k not in ("id", "title")})
        b = r["decision_brief"]
        typer.echo(f"\n{p['title']}\n  read as      {b['perception_feeds']['caller']}; user {b['perception_feeds']['user_state']}; urgency {b['perception_feeds']['criticality']}")
        acts = r["prediction"]["user_actions"]
        typer.echo("  likely       " + (", ".join(f"{a['action']} {a['p']:.0%}" for a in acts[:3]) or "abstained: " + r["prediction"]["abstention_reason"]))
        typer.echo(f"  suggest      {r['claim']['advisory']['suggested_action'] or 'nothing (ask the user)'}")
        draft = next((o["draft"] for o in b["options"] if o["draft"]), None)
        typer.echo(f"  draft        {draft or 'none'}")


@w2.command()
def consent(subject: str, auto_learn: bool = typer.Option(False, help="Learn from observed outcomes without asking each time"), db: Path = DB):
    """Record the user's consent and create their memory."""
    from .personas import SCOPES
    _show({"consent_ref": _engine(db).store.create_subject(subject, now_ms=_now(), scopes=SCOPES, auto_learn=auto_learn)})


@w2.command("import-calls")
def import_calls(subject: str, file: Path, db: Path = DB):
    """Import an exported Android call log (.xml or .csv)."""
    from .call_log import import_calls as run, read
    _show(run(_engine(db).store, subject, read(file), _now()))


@w2.command()
def sample(subject: str, out: Path = Path("handoff.json"), caller: str = "c_papa", relationship: str = "family",
           doing: str = typer.Option("meeting", help="free, busy, meeting, driving or sleeping"), attempts: int = 1):
    """Write a valid v1.4.0 handoff for a call happening now, to try `run` with."""
    from .scenarios import ACTIVITIES, handoff
    if doing not in ACTIVITIES:
        raise typer.BadParameter("free, busy, meeting, driving or sleeping")
    doc = handoff(subject, _now(), contact=caller, engagement=doing, hint=(relationship, "user_declared"), repeat=attempts, repeat_window_s=50 * (attempts - 1))
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    typer.echo(f"{out} (event {doc['trigger_event']['event_id']})")


@w2.command()
def run(subject: str, file: Path, full: bool = typer.Option(False, help="Print every document, not just the claim"), db: Path = DB):
    """Process one Worklet 1 handoff file (v1.4.0 or v1.1.0)."""
    result = _engine(db).process(json.loads(file.read_text(encoding="utf-8")), subject)
    _show(result if full or not result["decision"] else {**result, "decision": {k: result["decision"][k] for k in ("claim", "decision_brief")}})


@w2.command()
def action(subject: str, event_id: str, did: str, db: Path = DB):
    """Tell memory what the user actually did for an event."""
    _show(_engine(db).record_action(subject, event_id, did, _now()))


@w2.command()
def export(subject: str, db: Path = DB):
    """Print the whole persona memory as one schema-valid document."""
    _show(_engine(db).store.export(subject))


@w2.command()
def forget(subject: str, contact: str, db: Path = DB,
           also: list[str] = typer.Option([], help="Another id or name used for the same person, e.g. contact:a. Repeatable"),
           include_mentions: bool = typer.Option(False, help="Also erase text and rules that only mention the name")):
    """Erase one person everywhere: call memory and the evidence ledger."""
    _show(_engine(db).erase_contact(subject, contact, _now(), also, include_mentions))


@w2.command()
def appraisals(subject: str, limit: int = 20, db: Path = DB):
    """List readings of past events that nobody has judged yet."""
    from .training import unreviewed
    _show(unreviewed(_engine(db).store, subject, limit))


@w2.command("review-appraisal")
def review_appraisal(subject: str, event_id: str, approve: bool = typer.Option(..., "--approve/--reject"),
                     edit: Path = typer.Option(None, help='JSON with corrections, e.g. {"meaning_for_user": "He is driving.", "urgency": "low"}'),
                     reviewer: str = typer.Option("user", help="Who judged it, if not the user"), db: Path = DB):
    """Judge one reading, so that it may be used as a training target."""
    from .training import review_appraisal as go
    _show(go(_engine(db).store, subject, event_id, approve, _now(), reviewer=reviewer, edits=json.loads(edit.read_text(encoding="utf-8")) if edit else None))


def _write_training(doc, out, jsonl):
    from .training import chat, summary
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    result = {"file": str(out)} | summary(doc)
    if jsonl:
        rows, skipped = chat(doc)
        files = {}
        for split, lines in rows.items():
            path = out.with_name(f"{out.stem}.{split}.jsonl")
            path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
            files[path.name] = len(lines)
        result["chat_files"] = files | ({"skipped": skipped} if skipped else {})
    return result


@w2.command("export-training")
def export_training(subjects: list[str], out: Path = Path("runtime/training/reviewed.json"), jsonl: bool = typer.Option(False, help="Also write chat files for fine-tuning tools"), db: Path = DB):
    """Write reviewed events as a training dataset (v1.2.0). Needs active consent for training."""
    from .training import export_real
    doc, left_out = export_real(_engine(db).store, subjects, _now())
    _show(_write_training(doc, out, jsonl) | {"left_out": left_out})


@w2.command("make-training")
def make_training(users: int = 40, events: int = 12, seed: int = 1, out: Path = Path("runtime/training/synthetic.json"), jsonl: bool = typer.Option(False, help="Also write chat files for fine-tuning tools")):
    """Write a training dataset from made-up users. The targets come from the rules, not from people."""
    from .training import export_synthetic
    doc, dropped = export_synthetic(users, events, seed, _now())
    _show(_write_training(doc, out, jsonl) | {"look_alikes_dropped": dropped})


@w2.command("check-training")
def check_training(file: Path):
    """Check a training dataset: schema, one person per split, nothing from after the event, consent, look-alikes."""
    from .training import check_dataset, summary
    _show({"valid": True} | summary(check_dataset(json.loads(file.read_text(encoding="utf-8")))))


@w2.command()
def train():
    """Retrain the shipped models on synthetic users."""
    from .evaluate import train_models
    _show(train_models())


@w2.command()
def evaluate(split: str = "test"):
    """Compare predictors on synthetic users: dev, dev_shifted, test or test_shifted."""
    from .evaluate import SIZES, run as go
    if split not in SIZES or split == "train":
        raise typer.BadParameter("dev, dev_shifted, test or test_shifted")
    path = ROOT / "results" / "worklet2" / f"{split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    r = go(split, path)
    for name, s in r["systems"].items():
        typer.echo(f"{name:42s} top-1 {s['top1']:.1%}  Brier {s['brier']:.3f}  ECE {s['ece']:.3f}")
    typer.echo(str(path))


@w2.command("label-sheet")
def label_sheet(out: Path = ROOT / "data" / "worklet2" / "counterfactuals_to_label.csv"):
    """Write 40 scenarios for people to label blind (what should happen?), as the challenge asks."""
    from .counterfactuals import write_sheet
    typer.echo(f"{write_sheet(out)} scenarios written to {out}")


@w2.command("score-labels")
def score_labels(file: Path):
    """Compare the filled-in sheet with what the system suggests and predicts."""
    from .counterfactuals import score
    with file.open(encoding="utf-8-sig", newline="") as f:
        _show(score(list(csv.DictReader(f))))
