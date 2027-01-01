from __future__ import annotations
from fastapi import FastAPI,Request,Header,HTTPException,Depends
from fastapi.responses import JSONResponse,HTMLResponse
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from prism_memory.ledger.episodes import canonical,digest
from contextlib import asynccontextmanager
from datetime import datetime,timezone
from uuid import uuid4
from pathlib import Path
import os,json,re,sqlite3
from prism_memory.storage.store import Store,encode
from prism_memory.schema.models import Observation,Message,Query,Feedback,Approval,Policy,Claim
from prism_memory.policy.access import authenticate
from prism_memory.sync.protocol import SyncBatch,parse_aware,source_event_id,validate_payload
from prism_memory.agent.write import write_handoff
from prism_memory.retrieval.search import retrieve
from prism_memory.pipeline import ClaimRequest,run_claim_pipeline
from prism_memory.llm.client import Client,RealLLMUnavailable
from google.protobuf.struct_pb2 import Struct
from google.protobuf import descriptor_pb2,descriptor_pool,message_factory,json_format

class BoundedRequestBody:
    """Bound request buffering before JSON/protobuf decoding, even without Content-Length."""
    def __init__(self,app,max_bytes=131072):
        self.app=app;self.max_bytes=max_bytes
    async def __call__(self,scope,receive,send):
        if scope['type']!='http' or scope['method'] not in ('POST','PUT','PATCH','DELETE'):
            return await self.app(scope,receive,send)
        chunks=[];size=0
        while True:
            message=await receive()
            if message['type']=='http.disconnect':return
            if message['type']!='http.request':continue
            body=message.get('body',b'');size+=len(body)
            if size>self.max_bytes:
                return await JSONResponse(status_code=413,content={'detail':'Request exceeds 128 KiB'})(scope,receive,send)
            chunks.append(body)
            if not message.get('more_body',False):break
        data=b''.join(chunks);delivered=False
        async def replay_receive():
            nonlocal delivered
            if not delivered:
                delivered=True
                return {'type':'http.request','body':data,'more_body':False}
            return await receive()
        await self.app(scope,replay_receive,send)

def validation_details(error):
    # Avoid echoing raw inputs (including NaN, private text and credentials).
    return [{'field':'.'.join(map(str,x.get('loc',()))),'message':str(x.get('msg','Invalid value'))[:300]}
            for x in error.errors()[:30]]

def parse_proto(data):
    # Construct the provisional message from the same descriptor as contracts/*.proto.
    p=descriptor_pb2.FileDescriptorProto(name='prism_worklet2_provisional.proto',package='prism.worklet2.provisional.v0',syntax='proto3',dependency=['google/protobuf/struct.proto']);m=p.message_type.add(name='ProvisionalHandoff');m.field.add(name='observation',number=1,label=1,type=11,type_name='.google.protobuf.Struct');pool=descriptor_pool.DescriptorPool();pool.AddSerializedFile(Struct.DESCRIPTOR.file.serialized_pb);pool.Add(p);cls=message_factory.GetMessageClass(pool.FindMessageTypeByName('prism.worklet2.provisional.v0.ProvisionalHandoff'));obj=cls.FromString(data);return json_format.MessageToDict(obj.observation)

def create_app(store=None):
    if store is None:
        path=Path(os.getenv('PRISM_DB','runtime/prism.sqlite'));path.parent.mkdir(parents=True,exist_ok=True);store=Store(path)
    app=FastAPI(title='PRISM Memory',version='1.0.0');app.state.store=store;app.state.requests=0
    @app.middleware('http')
    async def correlation(request,call_next):
        correlation_id=request.headers.get('X-Correlation-ID','')
        request.state.correlation=correlation_id if re.fullmatch(r'[A-Za-z0-9_.-]{1,128}',correlation_id) else str(uuid4())
        app.state.requests+=1;response=await call_next(request);response.headers['X-Correlation-ID']=request.state.correlation;return response
    @app.exception_handler(RequestValidationError)
    async def invalid_request(r,e):return JSONResponse(status_code=422,content={'detail':validation_details(e)})
    @app.exception_handler(ValidationError)
    async def invalid_model(r,e):return JSONResponse(status_code=422,content={'detail':validation_details(e)})
    @app.exception_handler(PermissionError)
    async def denied(r,e):return JSONResponse(status_code=403,content={'detail':str(e)})
    @app.exception_handler(ValueError)
    async def invalid(r,e):return JSONResponse(status_code=422,content={'detail':str(e)})
    def auth(authorization:str=Header(default='')):
        p=authenticate(authorization.removeprefix('Bearer ')) if authorization.startswith('Bearer ') else None
        if not p:raise HTTPException(401,'Invalid token')
        return p
    def read_role(p):
        if p.role not in ('owner','reader'):raise HTTPException(403,'Read role denied')
    def check(p,u,owner=False):
        if not p.can_user(u) or owner and not p.owner:raise HTTPException(403,'Access denied')
    def key(idempotency_key:str=Header(...,alias='Idempotency-Key')):
        if not idempotency_key.strip() or len(idempotency_key)>200:raise HTTPException(422,'Valid idempotency key required (1–200 characters)')
        return idempotency_key
    def find(p,id):
        read_role(p)
        b=store.lookup('beliefs',id,p.user_id,p.scopes,p.sensitivities)
        if not b or (not p.owner and (b['approval_status']!='approved' or b['epistemic_status']!='active')):raise HTTPException(404,'Memory not found')
        return b
    def apply_feedback(p,f,ingest_key,correlation):
        check(p,f.user_id,True)
        with store.lock:
            b=find(p,f.memory_id)
            if b['epistemic_status'] not in ('active','candidate','contested'):
                raise HTTPException(409,'This belief is no longer current.')
            if f.action=='reject':
                # Rejection is a review decision, not evidence for the opposite assertion.
                store.approve(p.user_id,b['id'],False)
                return {'ingested':False,'approved':False,'effect':'rejected_approval'}
            if b['context_scope']:
                raise HTTPException(409,'Conditional feedback needs context-aware correction. Use Approve or Reject approval for this specific memory.')
            if b['epistemic_status']=='contested':
                raise HTTPException(409,'Resolve contested evidence with a reviewed user statement.')
            if f.action=='confirm':
                polarity=b['asserted_polarity']
                # A negative user_correction is a retraction in the engine.
                # Confirming a negative assertion is an explicit negative statement.
                claims=[Claim(predicate=b['predicate'],value=b['value'],memory_type=b['memory_type'],
                        source_class='explicit_user' if polarity==-1 else 'user_correction',polarity=polarity,quality=1)]
            else:
                if b['asserted_polarity']!=1:
                    raise HTTPException(409,'Correct a negative assertion with an explicit reviewed statement.')
                if f.value is None or canonical(f.value)==canonical(b['value']):
                    raise HTTPException(422,'Provide a different corrected value.')
                claims=[Claim(predicate=b['predicate'],value=b['value'],memory_type=b['memory_type'],
                         source_class='user_correction',polarity=-1,quality=1),
                        Claim(predicate=b['predicate'],value=f.value,memory_type=b['memory_type'],
                         source_class='user_correction',polarity=1,quality=1)]
            o=Observation(event_id=f.event_id,user_id=f.user_id,recording_id=f.event_id,recording_start=f.occurred_at,
                          media_start_s=0,duration_s=30,claims=claims,channel='authenticated_user',quality=1,
                          consent=True,consent_scope=b['scope'],sensitivity=b['sensitivity'])
            return {'ingested':store.ingest(o,ingest_key,correlation),'effect':f.action}
    @app.get('/healthz')
    def health():
        try:
            with store.lock:
                store.db.execute('SELECT 1 FROM beliefs LIMIT 1').fetchone()
        except sqlite3.Error:
            return JSONResponse(status_code=503,content={'status':'unavailable'})
        result={'status':'ok','schema_version':'1.0','retrieval_backend':'lexical fallback','authorization':'not_determined_by_memory'}
        if getattr(app.state,'hosted_demo',False):result.update(mode='synthetic-demo',storage='ephemeral')
        return result
    @app.get('/v1/metrics')
    def metrics(p=Depends(auth)):return {'requests':app.state.requests,'retrieval_backend':'lexical fallback'}
    @app.post('/v1/ingest/handoff')
    async def handoff(request:Request,p=Depends(auth),k=Depends(key)):
        ct=request.headers.get('content-type','').split(';')[0]
        try: data=parse_proto(await request.body()) if ct=='application/x-protobuf' else await request.json()
        except Exception as e:raise HTTPException(422,'Malformed handoff') from e
        # CPU-bound projection and SQLite writes must not block the ASGI event loop.
        ingested=await run_in_threadpool(write_handoff,store,data,p,k,request.state.correlation)
        return {'ingested':ingested,'schema_version':'1.0'}
    @app.post('/v1/ingest/message')
    def message(m:Message,request:Request,p=Depends(auth),k=Depends(key)):
        check(p,m.user_id,True)
        if not m.consent or not p.can_write(m.consent_scope,m.sensitivity):raise PermissionError('consent or scope denied')
        claims=m.claims
        if not claims:
            if getattr(app.state,'hosted_demo',False):
                raise HTTPException(422,'Review and supply structured claims before saving; use the opt-in draft extraction tool.')
            try:claims=Client().extract(m.text)
            except RealLLMUnavailable as e:
                with store.lock,store.db:store.db.execute('INSERT OR REPLACE INTO quarantine VALUES(?,?,?,?)',(m.event_id,m.user_id,m.consent_scope,str(e)[:500]))
                raise HTTPException(503,'Real LLM unavailable; extraction quarantined')
        for c in claims:
            if c.memory_type=='policy':raise PermissionError('use authenticated policy endpoint')
            if not c.quote or c.quote not in m.text:raise HTTPException(422,'Claim must quote source verbatim')
            c.source_class='explicit_user';c.quality=1
        obs=Observation(event_id=m.event_id,user_id=m.user_id,recording_id=m.event_id,media_start_s=0,duration_s=30,recording_start=m.occurred_at,claims=claims,quality=1,text=m.text,channel='authenticated_user',consent=m.consent,consent_scope=m.consent_scope,sensitivity=m.sensitivity)
        return {'ingested':store.ingest(obs,k,request.state.correlation)}
    @app.post('/v1/context/query')
    def context(q:Query,request:Request,p=Depends(auth)):
        read_role(p);check(p,q.user_id)
        with store.lock:result=retrieve(store,p,q)
        result.update(request_id=str(uuid4()),correlation_id=request.state.correlation);return result
    @app.post('/v1/claim')
    def claim(body:ClaimRequest,request:Request,p=Depends(auth)):
        # Worklet 3 consumes claims only; it must not read raw beliefs or memory blocks.
        if p.role not in ('owner','reader','worklet3'):raise HTTPException(403,'Claim read role denied')
        check(p,body.user_id)
        return run_claim_pipeline(store,body.user_id,p.scopes,p.sensitivities,body.snapshot.model_dump(),
                                  event=body.event,user_state=body.user_state,
                                  device_capabilities=body.device_capabilities,data_origin=body.data_origin,
                                  action_horizon_ms=body.action_horizon_ms,handoff_id=body.handoff_id,
                                  correlation_id=request.state.correlation)
    @app.get('/v1/beliefs')
    def beliefs(user_id:str|None=None,as_of:datetime|None=None,p=Depends(auth)):
        read_role(p);check(p,user_id or p.user_id)
        if as_of is not None and as_of.tzinfo is None:raise HTTPException(422,'as_of must include a timezone')
        with store.lock:
            if as_of:
                from prism_memory.ledger.episodes import episodes
                from prism_memory.beliefs.engine import project
                bs=project(episodes(store.get_events(p.user_id,p.scopes,p.sensitivities)),as_of)[0]
                bs=[b for b in bs if (live:=store.lookup('beliefs',b['id'],p.user_id,p.scopes,p.sensitivities)) and live['approval_status']!='rejected' and (p.owner or live['approval_status']=='approved')]
            else:bs=store.scoped('beliefs',p.user_id,p.scopes,p.sensitivities)
            return {'memories':[b for b in bs if p.owner or b['approval_status']=='approved' and b['epistemic_status']=='active']}
    @app.get('/v1/memory-block')
    def memory_block(user_id:str|None=None,as_of:datetime|None=None,p=Depends(auth)):
        from prism_memory.memory_block import build_memory_block
        read_role(p);target=user_id or p.user_id;check(p,target)
        if as_of is not None and as_of.tzinfo is None:raise HTTPException(422,'as_of must include a timezone')
        return build_memory_block(store,target,p.scopes,p.sensitivities,as_of=as_of,owner=p.owner)
    @app.get('/v1/memories/{id}')
    def memory(id:str,p=Depends(auth)):return find(p,id)
    @app.get('/v1/memories/{id}/why')
    def why(id:str,p=Depends(auth)):
        with store.lock:
            b=find(p,id)
            return {'memory':b,'evidence':[store.lookup('evidence',eid,p.user_id,p.scopes,p.sensitivities) for eid in b['evidence_ids']]}
    @app.post('/v1/feedback')
    def feedback(f:Feedback,request:Request,p=Depends(auth),k=Depends(key)):
        return apply_feedback(p,f,k,request.state.correlation)
    @app.post('/v1/memories/{id}/approval')
    def approve(id:str,a:Approval,p=Depends(auth),k=Depends(key)):
        check(p,a.user_id,True)
        with store.lock:
            b=find(p,id)
            if b['epistemic_status'] not in ('active','candidate','contested') or (a.approve and b['epistemic_status']=='contested'):
                raise HTTPException(409,'Resolve or replace the belief before approval.')
            store.approve(p.user_id,id,a.approve);return {'approved':a.approve}
    @app.delete('/v1/memories/{id}')
    def erase(id:str,p=Depends(auth),k=Depends(key)):
        check(p,p.user_id,True)
        with store.lock:store.erase(p.user_id,find(p,id))
        return {'erased':True}
    @app.post('/v1/sync/batch')
    def sync_batch(body:SyncBatch,request:Request,p=Depends(auth),k=Depends(key)):
        # Owner-only, idempotent, chronological replay of offline-captured events.
        if not p.owner:
            raise HTTPException(403,'Owner role required for sync')
        correlation=request.state.correlation
        with store.lock:
            prepared=[]
            for event in body.events:
                model=validate_payload(event.kind,event.payload)
                check(p,model.user_id,True)
                event_time=parse_aware(event.occurred_at)
                if event.kind=='message':
                    if parse_aware(model.occurred_at)!=event_time:
                        raise HTTPException(422,'event occurred_at must match message occurred_at')
                    if not model.consent or not p.can_write(model.consent_scope,model.sensitivity):
                        raise PermissionError('consent or scope denied')
                    for c in model.claims:
                        if c.memory_type=='policy':raise PermissionError('use authenticated policy endpoint')
                        if not c.quote or c.quote not in model.text:raise HTTPException(422,'Claim must quote source verbatim')
                elif event.kind=='observation':
                    if model.recording_start is not None and parse_aware(model.recording_start)!=event_time:
                        raise HTTPException(422,'event occurred_at must match observation recording_start')
                    if not model.consent or not p.can_write(model.consent_scope,model.sensitivity):
                        raise PermissionError('consent or scope denied')
                    for c in model.claims:
                        if c.memory_type=='policy':raise PermissionError('use authenticated policy endpoint')
                        if c.quote is not None and c.quote not in model.text:
                            raise HTTPException(422,'Claim must quote source verbatim')
                        if model.channel=='authenticated_user' and c.source_class in ('explicit_user','user_correction') and (not c.quote or c.quote not in model.text):
                            raise HTTPException(422,'Claim must quote source verbatim')
                elif event.kind=='feedback':
                    if parse_aware(model.occurred_at)!=event_time:
                        raise HTTPException(422,'event occurred_at must match feedback occurred_at')
                elif event.kind=='policy':
                    if model.scope not in p.scopes:raise PermissionError('scope denied')
                source_id=source_event_id(event.kind,model)
                if source_id and store.event_erased(model.user_id,source_id):
                    raise PermissionError('erased event cannot be replayed')
                prepared.append((event,model))
            batch_hash=digest(encode(body.model_dump(mode='json')))
            cached=store.db.execute(
                'SELECT payload_hash,response FROM sync_batches WHERE user_id=? AND idempotency_key=?',
                (p.user_id,k)).fetchone()
            if cached:
                if cached['payload_hash']!=batch_hash:
                    raise HTTPException(409,'Idempotency key reused with different payload')
                response=json.loads(cached['response']);response['replayed']=True;return response

            ordered=sorted(enumerate(prepared),key=lambda item:(parse_aware(item[1][0].occurred_at),item[1][0].client_seq,item[0]))
            results=[]
            for _, (event,model) in ordered:
                event_hash=digest(encode(event.model_dump(mode='json')))
                prior=store.db.execute(
                    'SELECT payload_hash,result FROM sync_events WHERE user_id=? AND client_event_id=?',
                    (p.user_id,event.client_event_id)).fetchone()
                if prior:
                    if prior['payload_hash']!=event_hash:
                        outcome={'status':'conflict','detail':'client_event_id reused with different payload'}
                    else:
                        prior_result=json.loads(prior['result'])
                        if prior_result.get('status') in ('applied','duplicate'):
                            outcome={**prior_result,'status':'duplicate','original_status':prior_result.get('status')}
                        else:
                            outcome=prior_result
                        outcome['replayed']=True
                    outcome.update(client_event_id=event.client_event_id,kind=event.kind)
                    results.append(outcome);continue
                try:
                    if event.kind=='message':
                        claims=model.claims
                        if not claims:
                            if getattr(app.state,'hosted_demo',False):
                                raise HTTPException(422,'Review and supply structured claims before saving; use the opt-in draft extraction tool.')
                            try:claims=Client().extract(model.text)
                            except RealLLMUnavailable as exc:
                                with store.lock,store.db:store.db.execute('INSERT OR REPLACE INTO quarantine VALUES(?,?,?,?)',(model.event_id,model.user_id,model.consent_scope,str(exc)[:500]))
                                raise HTTPException(503,'Real LLM unavailable; extraction quarantined') from None
                        for c in claims:
                            c.source_class='explicit_user';c.quality=1
                        obs=Observation(event_id=model.event_id,user_id=model.user_id,recording_id=model.event_id,media_start_s=0,duration_s=30,recording_start=model.occurred_at,claims=claims,quality=1,text=model.text,channel='authenticated_user',consent=model.consent,consent_scope=model.consent_scope,sensitivity=model.sensitivity)
                        changed=store.ingest(obs,'sync:'+event.client_event_id,correlation)
                        outcome={'status':'applied' if changed else 'duplicate','event_id':model.event_id}
                    elif event.kind=='observation':
                        changed=store.ingest(model,'sync:'+event.client_event_id,correlation)
                        outcome={'status':'applied' if changed else 'duplicate','event_id':model.event_id}
                    elif event.kind=='approval':
                        b=store.lookup('beliefs',model.memory_id,p.user_id,p.scopes,p.sensitivities)
                        if not b:
                            raise HTTPException(404,'Memory not found')
                        if b['epistemic_status'] not in ('active','candidate','contested') or (model.approve and b['epistemic_status']=='contested'):
                            raise HTTPException(409,'Resolve or replace the belief before approval.')
                        store.approve(p.user_id,model.memory_id,model.approve)
                        outcome={'status':'applied','memory_id':model.memory_id,'approved':model.approve}
                    elif event.kind=='erase':
                        b=store.lookup('beliefs',model.memory_id,p.user_id,p.scopes,p.sensitivities)
                        if b:
                            store.erase(p.user_id,b)
                            outcome={'status':'applied','memory_id':model.memory_id,'erased':True}
                        elif store.tombstoned(p.user_id,model.memory_id):
                            outcome={'status':'duplicate','memory_id':model.memory_id,'erased':True,'already_erased':True}
                        else:
                            raise HTTPException(404,'Memory not found')
                    elif event.kind=='feedback':
                        out=apply_feedback(p,model,'sync:'+event.client_event_id,correlation)
                        status='duplicate' if out.get('ingested') is False and out.get('effect')!='rejected_approval' else 'applied'
                        outcome={'status':status,'event_id':model.event_id}|{key:value for key,value in out.items() if key!='ingested'}
                    elif event.kind=='policy':
                        store.policy_put(model)
                        outcome={'status':'applied','policy_id':model.policy_id}
                    else:
                        raise ValueError('unsupported sync event kind')
                except HTTPException as exc:
                    if exc.status_code not in (404,409,422,503):raise
                    outcome={'status':'conflict','detail':str(exc.detail)[:300]}
                except (ValueError,PermissionError) as exc:
                    outcome={'status':'conflict','detail':str(exc)[:300]}
                outcome.update(client_event_id=event.client_event_id,kind=event.kind)
                if outcome.get('status')!='conflict':
                    with store.db:
                        store.db.execute('INSERT OR REPLACE INTO sync_events VALUES(?,?,?,?)',
                                         (p.user_id,event.client_event_id,event_hash,encode(outcome)))
                results.append(outcome)
            applied=sum(1 for r in results if r.get('status')=='applied')
            duplicates=sum(1 for r in results if r.get('status')=='duplicate')
            conflicts=sum(1 for r in results if r.get('status')=='conflict')
            status='ok' if conflicts==0 else ('conflict' if applied+duplicates==0 else 'partial')
            response={
                'schema_version':'1.0','device_id':body.device_id,'status':status,
                'processed':len(results),'applied':applied,'duplicates':duplicates,'conflicts':conflicts,
                'events':results,'replayed':False,'authorization':'not_determined_by_memory',
                'server_time':datetime.now(timezone.utc).isoformat(),
            }
            if conflicts==0:
                with store.db:
                    store.db.execute('INSERT OR REPLACE INTO sync_batches VALUES(?,?,?,?,?)',
                                     (p.user_id,k,batch_hash,encode(response),datetime.now(timezone.utc).isoformat()))
            return response
    @app.get('/v1/policies')
    def policies(p=Depends(auth)):
        read_role(p);return {'policies':store.policies(p.user_id,p.scopes)}
    @app.put('/v1/policies')
    def policy_put(policy:Policy,p=Depends(auth),k=Depends(key)):
        check(p,policy.user_id,True)
        if policy.scope not in p.scopes:raise PermissionError('scope denied')
        store.policy_put(policy);return {'stored':True,'authorization':'not_determined_by_memory'}
    @app.get('/v1/questions')
    def questions(p=Depends(auth)):
        check(p,p.user_id,True);return {'questions':store.scoped('questions',p.user_id,p.scopes,p.sensitivities)}
    @app.get('/v1/personas')
    def list_personas(p=Depends(auth)):
        read_role(p)
        with store.lock:
            bs=store.scoped('beliefs',p.user_id,p.scopes,p.sensitivities)
            eps=store.scoped('episodes',p.user_id,p.scopes,p.sensitivities)
            pols=store.policies(p.user_id,p.scopes)
        rels=sorted({ev.get('context',{}).get('relationship') for ep in eps for ev in ep.get('evidence',[]) if ev.get('context',{}).get('relationship')})
        return {'personas':[{'user_id':p.user_id,'episode_count':len(eps),'belief_count':len(bs),'policy_count':len(pols),'relationships':rels,'memory_types':sorted({b['memory_type'] for b in bs})}],'authorization':'not_determined_by_memory'}
    def _predict_action(body,p):
        from prism_memory.agentic.persona_agent import run_persona_agent
        read_role(p)
        uid=str(body.get('user_id') or p.user_id)
        check(p,uid)
        client=Client() if os.getenv('LLM_MODEL') else None
        situation={k:body.get(k) for k in ('relationship','activity','place','part_of_day','busy_state','message','context') if body.get(k) is not None}
        strategy=str(body.get('strategy') or 'agent')
        if strategy=='direct':
            from prism_memory.eval.persona_action_eval import run_direct_action
            return run_direct_action(client,store,p,uid,situation)
        if strategy!='agent':raise HTTPException(422,'strategy must be agent or direct')
        return run_persona_agent(client,store,p,uid,situation)
    @app.post('/v1/agent/predict-action')
    def predict_action(body:dict,p=Depends(auth)):
        return _predict_action(body,p)
    @app.post('/v1/agent/persona-respond',include_in_schema=False)
    def persona_respond_compat(body:dict,p=Depends(auth)):
        return _predict_action(body,p)
    @app.get('/v1/persona/brief')
    def persona_brief(user_id:str|None=None,tier:str|None=None,p=Depends(auth)):
        from prism_memory.inference.engine import infer
        from prism_memory.inference.persona import build_persona_brief
        read_role(p);check(p,user_id or p.user_id)
        with store.lock:
            bs=store.scoped('beliefs',p.user_id,p.scopes,p.sensitivities)
            vis=[b for b in bs if b['epistemic_status']=='active' and b['approval_status']=='approved' or (p.owner and b['epistemic_status']=='superseded' and b['approval_status']=='approved')]
            pols=store.policies(p.user_id,p.scopes)
        return build_persona_brief(vis,pols,infer(vis),tier_filter=tier)
    @app.get('/v1/persona/graph')
    def persona_graph(user_id:str|None=None,node:str|None=None,relation:str|None=None,p=Depends(auth)):
        from prism_memory.inference.persona import build_entity_graph,query_neighbors
        read_role(p);check(p,user_id or p.user_id)
        with store.lock:
            bs=[b for b in store.scoped('beliefs',p.user_id,p.scopes,p.sensitivities) if b['approval_status']=='approved' and b['epistemic_status']=='active']
            eps=store.scoped('episodes',p.user_id,p.scopes,p.sensitivities)
        g=build_entity_graph(bs,eps)
        if node:
            return {'node':node,'neighbors':query_neighbors(g,node,relation),'authorization':g['authorization']}
        return g
    @app.get('/v1/persona/rollups')
    def persona_rollups(user_id:str|None=None,granularity:str='daily',p=Depends(auth)):
        from prism_memory.inference.persona import multiscale_rollups
        read_role(p);check(p,user_id or p.user_id)
        with store.lock:
            eps=store.scoped('episodes',p.user_id,p.scopes,p.sensitivities)
        return {'granularity':granularity,'rollups':multiscale_rollups(eps,granularity),'authorization':'not_determined_by_memory'}
    @app.get('/v1/persona/surprises')
    def persona_surprises(user_id:str|None=None,threshold:float=0.65,p=Depends(auth)):
        from prism_memory.inference.persona import detect_surprises
        read_role(p);check(p,user_id or p.user_id,True)
        if not 0.0<=threshold<=1.0:raise HTTPException(422,'threshold must be between 0 and 1')
        with store.lock:
            bs=[b for b in store.scoped('beliefs',p.user_id,p.scopes,p.sensitivities) if b['approval_status']=='approved' and b['epistemic_status']=='active']
            eps=store.scoped('episodes',p.user_id,p.scopes,p.sensitivities)
        return detect_surprises(bs,eps,threshold=threshold)
    @app.get('/demo',response_class=HTMLResponse,include_in_schema=False)
    def dashboard():
        return (Path(__file__).resolve().parents[3]/'dashboard/index.html').read_text(encoding='utf-8')
    @app.get('/v1/demo/story')
    def story(p=Depends(auth)):
        check(p,p.user_id,True)
        if p.user_id!='demo-persona' or not hasattr(app.state,'demo_story'):raise HTTPException(404,'Demo replay not available')
        return {'story':app.state.demo_story}
    @app.get('/v1/demo/benchmarks')
    def benchmarks(p=Depends(auth)):
        read_role(p)
        root=Path(__file__).resolve().parents[3]/'results';runs=[]
        for path in sorted(root.glob('*-offline-*.json')):
            data=json.loads(path.read_text(encoding='utf-8'));runs.append({k:data.get(k) for k in ('run_id','created_at','git_commit','dataset_hash','config_hash','tier','split','models','scope','metrics','comparison','not_run')})
        return {'runs':runs,'release_commit':os.getenv('RENDER_GIT_COMMIT'),'provenance_notice':'Archived measured runs, not automatic current-release certification.'}
    from prism_memory.workbench import install_workbench
    from prism_memory.learning_demo import install_learning_demo
    install_workbench(app, store, auth)
    from prism_memory.worklet2.routes import install_worklet2
    install_worklet2(app, store, auth)
    install_learning_demo(app, store, auth)
    app.add_middleware(BoundedRequestBody)
    return app
