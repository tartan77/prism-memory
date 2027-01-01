from __future__ import annotations
import json,os,sys,sqlite3,platform,subprocess,shutil,importlib.metadata as metadata
from pathlib import Path
from datetime import datetime,timezone
import typer
app=typer.Typer(no_args_is_help=True)
ROOT=Path(__file__).resolve().parents[2]
@app.command()
def doctor():
    from prism_memory.llm.client import Client
    d={'python':sys.version,'platform':platform.platform(),'sqlite':sqlite3.sqlite_version,'disk_free':shutil.disk_usage(ROOT).free,'cpu_count':os.cpu_count(),'packages':{}}
    try:
        db=sqlite3.connect(':memory:');db.execute('CREATE VIRTUAL TABLE f USING fts5(t)');d['fts5']=True;db.close()
    except sqlite3.Error:d['fts5']=False
    for p in ['fastapi','pydantic','protobuf','langgraph','qdrant-client','sentence-transformers','streamlit','hypothesis','torch']:
        try:d['packages'][p]=metadata.version(p)
        except metadata.PackageNotFoundError:d['packages'][p]=None
    try:
        import torch;d['gpu']=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'
    except ImportError:d['gpu']='unknown'
    try:d['ram_bytes']=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')
    except (AttributeError,ValueError):d['ram_bytes']='not detected'
    try:d['llm_json']=Client().chat([{'role':'user','content':'Return JSON {"ok":true}'}]);d['llm']='reachable'
    except Exception as e:d['llm']='WARNING: '+str(e)
    typer.echo(json.dumps(d,indent=2));return
@app.command()
def serve(port:int=8000,db:Path=Path('runtime/prism.sqlite')):
    import uvicorn
    from prism_memory.api.app import create_app
    os.environ['PRISM_DB']=str(db)
    if not os.environ.get('PRISM_CLIENT_TOKENS'):typer.echo('WARNING: set PRISM_CLIENT_TOKENS to authenticate; no default production tokens')
    uvicorn.run(create_app(),host='127.0.0.1',port=port,workers=1)
@app.command()
def demo(check:bool=typer.Option(False,'--check'),port:int=8000):
    import uvicorn
    from prism_memory.demo import replay,demo_tokens
    from prism_memory.storage.store import Store
    from prism_memory.api.app import create_app
    token,reader=demo_tokens();store=Store(':memory:');api=create_app(store);story=replay(store,api,token)
    if check:typer.echo(json.dumps(story,indent=2));store.close();return
    # Fresh ephemeral demo store; never modifies the production database.
    api.state.demo_story=story
    from prism_memory.worklet2.demo import load_demo
    load_demo(api,'demo-persona')
    typer.echo(f'Demo replay passed ({len(story)} stages). Dashboard: http://127.0.0.1:{port}/demo\nWorklet 2 call demo: http://127.0.0.1:{port}/worklet2\nOwner token (local demo only): {token}\nReader token: {reader}')
    uvicorn.run(api,host='127.0.0.1',port=port,workers=1)
@app.command('learning-demo')
def learning_demo_cmd(port:int=8000,db:Path|None=typer.Option(None,'--db')):
    """Start the local persistent-learning demo UI (synthetic data only)."""
    import uvicorn
    from prism_memory.demo import demo_tokens
    from prism_memory.storage.store import Store
    from prism_memory.api.app import create_app
    token,reader=demo_tokens()
    if db is not None:db.parent.mkdir(parents=True,exist_ok=True)
    store=Store(str(db) if db is not None else ':memory:')
    api=create_app(store);api.state.learning_demo=True
    typer.echo(f'Learning demo: http://127.0.0.1:{port}/learning-demo\nOwner token (local demo only): {token}\nReader token: {reader}\nSynthetic data only. Memory informs; it never authorizes.')
    uvicorn.run(api,host='127.0.0.1',port=port,workers=1)
@app.command()
def seed(db:Path=Path('runtime/prism.sqlite')):
    from prism_memory.storage.store import Store
    from prism_memory.schema.models import Observation
    db.parent.mkdir(parents=True,exist_ok=True);s=Store(db);data=json.loads((ROOT/'data/dev.json').read_text(encoding='utf-8'))
    for p in data['personas']:s.batch([Observation.model_validate(e) for e in p['events']])
    s.close();typer.echo('Seeded synthetic development personas only')
@app.command('seed-personas')
def seed_personas(db:Path=Path('runtime/prism.sqlite')):
    from prism_memory.storage.store import Store
    from prism_memory.eval.personas4 import write_personas4,seed_personas4
    path=write_personas4(ROOT)
    data=json.loads(path.read_text(encoding='utf-8'))
    db.parent.mkdir(parents=True,exist_ok=True);s=Store(db)
    summary=seed_personas4(s,data);s.close()
    typer.echo(json.dumps({'dataset':str(path),'db':str(db),'personas':summary},indent=2))
@app.command('bench-real')
def bench_real():
    from prism_memory.ingest.ami2018_adapter import evaluate_ami2018
    from prism_memory.eval.personas4 import write_personas4,evaluate_personas4
    from prism_memory.eval.report import generate
    p_path=write_personas4(ROOT);p_data=json.loads(p_path.read_text(encoding='utf-8'))
    p4_out,p4_res=evaluate_personas4(p_data)
    ami_out,ami_res=evaluate_ami2018()
    rep=generate()
    typer.echo(json.dumps({'ami2018':str(ami_out),'ami2018_systems':ami_res['systems'],'personas4':str(p4_out),'personas4_systems':p4_res['systems'],'report':str(rep)},indent=2))
@app.command('export-sft')
def export_sft_cmd(events_per_persona:int=160):
    from prism_memory.eval.finetune_export import export_sft
    typer.echo(json.dumps(export_sft(events_per_persona=events_per_persona),indent=2))
@app.command('eval-persona-actions')
def eval_persona_actions_cmd(model:str|None=typer.Option(None,'--model'),deterministic:bool=typer.Option(False,'--deterministic'),
                             strategy:str=typer.Option('agent','--strategy'),limit:int|None=typer.Option(None,'--limit'),out:Path|None=typer.Option(None,'--out'),
                             checkpoint:Path|None=typer.Option(None,'--checkpoint'),
                             max_new_rows:int|None=typer.Option(None,'--max-new-rows')):
    """Held-out 4-persona action-prediction eval (no reply drafting)."""
    from prism_memory.eval.persona_action_eval import evaluate_persona_actions
    from prism_memory.llm.client import Client
    client=None
    if model and not deterministic:
        old=os.environ.get('LLM_MODEL');os.environ['LLM_MODEL']=model
        try:client=Client()
        finally:
            if old is None:os.environ.pop('LLM_MODEL',None)
            else:os.environ['LLM_MODEL']=old
    res=evaluate_persona_actions(client,max_interactions_per_persona=limit,strategy=strategy,out_path=out,write=True,
                                 checkpoint_path=checkpoint,max_new_rows=max_new_rows)
    typer.echo(json.dumps({k:v for k,v in res.items() if k!='rows'},indent=2))
@app.command()
def reindex(db:Path=Path('runtime/prism.sqlite')):
    from prism_memory.storage.store import Store
    s=Store(db)
    with s.lock,s.db:
        for u in list(s.db.execute('SELECT DISTINCT user_id FROM events')):s.rebuild(u[0])
    s.close();typer.echo('SQLite projection and FTS rebuilt; Qdrant not available in offline build')
@app.command('make-dataset')
def make_dataset():
    from prism_memory.eval.dataset import write
    typer.echo(json.dumps(write(),indent=2))
@app.command()
def bench(tier:str='offline',split:str='test',limit:int|None=typer.Option(None,'--limit')):
    from prism_memory.eval.runner import run
    if split not in ('dev','test'):raise typer.BadParameter('dev or test')
    try:
        p,o=run(split,tier,limit=limit);typer.echo(str(p).encode('ascii','backslashreplace').decode('ascii'));typer.echo(json.dumps(o['comparison'],indent=2))
    except Exception as e:typer.echo(f'NOT RUN: {e}',err=True);raise typer.Exit(2)
@app.command('public-bench')
def public_bench_cmd(benchmarks:str=typer.Option('longmemeval,locomo','--benchmarks'),
                     limit_samples:int=typer.Option(1,'--limit-samples'),
                     questions: int=typer.Option(1,'--questions'),
                     systems:str=typer.Option('bm25,prism_retrieval,mem0,amem','--systems'),
                     model:str|None=typer.Option(None,'--model'),
                     judge:bool=typer.Option(False,'--judge'),
                     out:Path|None=typer.Option(None,'--out')):
    """Reduced unofficial public conversational-memory benchmark (LongMemEval/LoCoMo)."""
    from prism_memory.eval.public_bench import run_public_bench
    from prism_memory.llm.client import Client
    bench=tuple(x.strip() for x in benchmarks.split(',') if x.strip())
    sys_list=tuple(x.strip() for x in systems.split(',') if x.strip())
    client=None
    if model:
        old=os.environ.get('LLM_MODEL');os.environ['LLM_MODEL']=model
        try:client=Client()
        finally:
            if old is None:os.environ.pop('LLM_MODEL',None)
            else:os.environ['LLM_MODEL']=old
    res=run_public_bench(benchmarks=bench,limit_samples=limit_samples,questions_per_sample=questions,systems=sys_list,client=client,use_llm_judge=judge,out_path=out)
    typer.echo(json.dumps({k:v for k,v in res.items() if k!='rows'},indent=2)[:20000])

@app.command('bench-matched-baselines')
def bench_matched_baselines(split:str='dev',personas:int=typer.Option(1,'--personas'),limit:int=typer.Option(5,'--limit'),
                            systems:str=typer.Option('bm25,prism,mem0,amem','--systems'),
                            model:str|None=typer.Option(None,'--model'),
                            no_dense:bool=typer.Option(False,'--no-dense'),
                            out:Path|None=typer.Option(None,'--out')):
    """Reduced matched-protocol PRISM vs Mem0/A-MEM test-set comparison."""
    from prism_memory.eval.matched_baselines import run_matched_bench
    from prism_memory.llm.client import Client
    if split not in ('dev','test'):raise typer.BadParameter('dev or test')
    sys_list=tuple(x.strip() for x in systems.split(',') if x.strip())
    client=None
    if model:
        old=os.environ.get('LLM_MODEL');os.environ['LLM_MODEL']=model
        try:client=Client()
        finally:
            if old is None:os.environ.pop('LLM_MODEL',None)
            else:os.environ['LLM_MODEL']=old
    res=run_matched_bench(split=split,personas=personas,limit=limit,systems=sys_list,client=client,use_dense=not no_dense,out_path=out)
    typer.echo(json.dumps({k:v for k,v in res.items() if k!='rows'},indent=2)[:20000])

@app.command('bench-extended')
def bench_extended(split:str='test',skip_10k:bool=typer.Option(False,'--skip-10k')):
    from prism_memory.eval.advanced import run_extended
    if split not in ('dev','test'):raise typer.BadParameter('dev or test')
    p,o=run_extended(split,include_10k_latency=not skip_10k)
    typer.echo(str(p))
    typer.echo(json.dumps({
        'reference_validity':o['reference_validity'],
        'feedback_gain':o['feedback_gain'],
        'latency_10k':o['latency_10k'],
        'hidden_truth_dynamics_accuracy':o['hidden_truth_dynamics']['overall_accuracy'],
    },indent=2))
@app.command()
def report():
    from prism_memory.eval.report import generate
    typer.echo(str(generate()).encode('ascii','backslashreplace').decode('ascii'))
@app.command('memory-view')
def memory_view(db:Path=Path('runtime/prism.sqlite'),user:str|None=None,out:Path=Path('runtime/memory_view.html'),
                open_browser:bool=typer.Option(False,'--open')):
    """Write a read-only HTML memory block view with tiers, evidence counts, relationship levels and anomaly flags."""
    from prism_memory.storage.store import Store
    from prism_memory.memory_block import build_memory_block,render_memory_block_html
    if not db.exists():raise typer.BadParameter(f'database not found: {db}')
    s=Store(db)
    try:
        with s.lock:
            users=[user] if user else [r[0] for r in s.db.execute('SELECT DISTINCT user_id FROM events ORDER BY user_id')]
        if not users:raise typer.BadParameter('no users with events in database')
        blocks=[build_memory_block(s,u,['general','private','sensitive'],['general','private','sensitive'],owner=True) for u in users]
    finally:s.close()
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(render_memory_block_html(blocks,title='PRISM memory block'),encoding='utf-8')
    typer.echo(str(out))
    if open_browser:
        import webbrowser;webbrowser.open(out.resolve().as_uri())
@app.command('sync-status')
def sync_status(queue:Path=Path('runtime/offline_queue.sqlite')):
    """Show durable offline queue counts and unresolved sync conflicts."""
    if not queue.exists():raise typer.BadParameter(f'queue not found: {queue}')
    from prism_memory.sync.queue import OfflineQueue
    q=OfflineQueue(queue)
    try:data={'queue':str(queue),'counts':q.counts(),'conflicts':q.conflicts()}
    finally:q.close()
    typer.echo(json.dumps(data,indent=2,ensure_ascii=False))
@app.command('capture-ui')
def capture_ui_cmd(queue:Path=Path('runtime/offline_queue.sqlite'),host:str='127.0.0.1',port:int=8765):
    """Serve the installable local offline-capture PWA (stdlib only)."""
    from prism_memory.sync.capture_ui import run_capture_ui
    run_capture_ui(str(queue),host=host,port=port)
@app.command('sync-push')
def sync_push(queue:Path=Path('runtime/offline_queue.sqlite'),server:str=typer.Option('http://127.0.0.1:8000','--server'),
              token:str|None=typer.Option(None,'--token'),device_id:str=typer.Option('offline-device','--device-id'),
              limit:int=typer.Option(50,'--limit'),max_batches:int=typer.Option(100,'--max-batches')):
    """Push pending offline events to POST /v1/sync/batch in chronological batches."""
    if not queue.exists():raise typer.BadParameter(f'queue not found: {queue}')
    token=token or os.getenv('PRISM_SYNC_TOKEN')
    if not token:raise typer.BadParameter('Provide --token or set PRISM_SYNC_TOKEN')
    from prism_memory.sync.client import SyncClient,SyncPushError
    from prism_memory.sync.queue import OfflineQueue
    q=OfflineQueue(queue)
    try:res=SyncClient(q,server,token,device_id=device_id).push_all(limit=limit,max_batches=max_batches)
    except SyncPushError as exc:
        typer.echo(str(exc),err=True);raise typer.Exit(2)
    finally:q.close()
    typer.echo(json.dumps(res,indent=2,ensure_ascii=False))
@app.command()
def test():
    raise typer.Exit(subprocess.call([sys.executable,'-m','pytest','-q',str(ROOT/'tests')],cwd=ROOT))
from prism_memory.worklet2.cli import w2
app.add_typer(w2,name='w2',help='Worklet 2: handoff to claim, learning, call-log import, evaluation')
if __name__=='__main__':app()
