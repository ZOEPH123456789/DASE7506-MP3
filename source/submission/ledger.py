"""History-derived candidate state. No scoring references, model, or DB access."""
import copy,hashlib,json
from cpu_controller import key

def identity(sql):
    canonical=key(sql)
    value=canonical if canonical is not None else 'unparsed:'+str(sql)
    return hashlib.sha256(value.encode('utf-8')).hexdigest(),canonical

def build_ledger(observation,proposals=()):
    rows={};history=observation['history'];schema=None
    def add(sql,source,index=None):
        cid,canonical=identity(sql)
        row=rows.setdefault(cid,dict(id=cid,sql=sql,canonical_sql=canonical,parsed=canonical is not None,
            sources=[],source_mentions={},checks=[],execution_history=[],selected=False))
        if source not in row['sources']:row['sources'].append(source)
        row['source_mentions'][source]=row['source_mentions'].get(source,0)+1
        return row
    add(observation['issue_sql'],'original')
    for index,event in enumerate(history):
        tool=event['tool']
        if tool=='schema':schema=copy.deepcopy(event['observation'])
        elif tool=='repair_hint':
            for sql in event['observation']:add(sql,'fixed_hint',index)
        elif tool in ('check','execute'):
            row=add(event['sql'],'observed',index)
            record=dict(history_index=index,tool=tool,feedback=copy.deepcopy(event['observation']))
            row['execution_history'].append(record)
            if tool=='check':row['checks'].append(record)
        elif tool=='submit':add(event['sql'],'submitted',index)['selected']=True
    for proposal in proposals:
        text=proposal['text'].split('</think>')[-1].strip()
        # Extraction belongs to the existing agent, not to the ledger.
        sql=proposal.get('sql',text)
        add(sql,'model_proposal')
    for row in rows.values():
        latest=row['execution_history'][-1] if row['execution_history'] else None
        row['checked']=bool(row['checks']);row['executed']=bool(latest)
        row['execution_ok']=latest['feedback'].get('ok') if latest else None
        row['public_match']=latest['feedback'].get('matches_example') if latest and latest['tool']=='check' else None
        row['state']=('unparsed' if not row['parsed'] else 'unchecked' if not latest else
            'execution_error' if row['execution_ok'] is False else
            'public_match' if row['public_match'] is True else
            'public_mismatch' if row['public_match'] is False else 'executed_without_public_check')
        row['duplicate_source_mentions']=sum(max(0,v-1) for k,v in row['source_mentions'].items() if k!='observed')
    charged=sum(e['tool']!='submit' for e in history)
    return dict(task_id=observation['task']['id'],schema=schema,candidates=list(rows.values()),
        pending_ids=[r['id'] for r in rows.values() if r['state']=='unchecked'],
        public_matching_ids=[r['id'] for r in rows.values() if r['state']=='public_match'],
        remaining=observation['remaining'],charged_calls=charged,initial_budget=charged+observation['remaining'])

def validate_action(ledger,action,history):
    """Audit protocol invariants without changing the baseline's decision."""
    problems=[];tool=action['tool']
    if tool!='submit' and ledger['remaining']<=0:problems.append('tool_budget_exhausted')
    if tool!='submit' and any({k:v for k,v in e.items() if k!='observation'}==action for e in history):problems.append('identical_tool_call')
    if tool=='check':
        cid,_=identity(action['sql'])
        if any(r['id']==cid and r['checked'] for r in ledger['candidates']):problems.append('normalized_sql_already_checked')
    return problems
