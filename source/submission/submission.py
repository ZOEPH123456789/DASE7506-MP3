"""Budgeted candidate controller with frozen model and two CPU rankers."""
import json
from pathlib import Path
from cpu_controller import key
from legacy_agent import LiveAgent,extract_sql
from local_model import generate,append_log
from ranking import Ranker,pool_from_history,fixed_priority
from ledger import build_ledger,validate_action
from semantics import PairSelector,semantic_score,evidence,conflicts
from input_views import independent_messages
HERE=Path(__file__).resolve().parent

class SearchAgent:
 def __init__(self,config):
  self.config=config;self.raw=[];self.proposed=[];self.seed_checked=False;self.review_conflicts=None;self.pair=PairSelector(HERE/'pair_selector.json')
  self.prompt_agent=LiveAgent(dict(semantic_review=True,max_completions=2,max_new_tokens=384))
  self.pre=Ranker(HERE/'check_ranker.json' if config['check_ranker'] else None)
  self.post=Ranker(HERE/'select_ranker.json' if config['select_ranker'] else None)
 def call_model(self,o,pool,feedback):
  matching=[c for c in pool if feedback.get(key(c['sql']),{}).get('matches_example')]
  executable=[c for c in pool if feedback.get(key(c['sql']),{}).get('ok')]
  hints=[c for c in pool if 'fixed_hint' in c['sources']]
  fallback=max(matching or executable or hints or pool,key=fixed_priority)['sql'] if pool else o['issue_sql']
  purpose='semantic_review' if matching else 'repair_failure';self.prompt_agent.proposals=self.raw
  messages=self.prompt_agent.messages(o,fallback,purpose)
  if not self.raw and self.config['independent_first']:messages=independent_messages(o,pool_schema(o))
  if self.review_conflicts is not None:
   payload=json.loads(messages[-1]['content']);payload['selection_conflicts']=self.review_conflicts;payload['conflict_instruction']='Public matching has weak distinguishing evidence. Compare the question, entity filters, quantifiers and counting relations of these checked candidates; return exactly one SQL.';messages[-1]['content']=json.dumps(payload,ensure_ascii=False)
  if self.raw and self.config['compact_feedback']:
   from input_views import compact_messages
   messages=compact_messages(messages,o,pool_schema(o))
  attempt=len(self.raw)+1
  text=generate(messages,o['task']['id'],purpose,attempt,384);sql=extract_sql(text)
  self.raw.append(dict(text=text,parsed=sql is not None))
  if sql:self.proposed.append(sql)
  append_log(dict(event='proposal',task_id=o['task']['id'],attempt=attempt,purpose=purpose,parsed=sql is not None,duplicate=bool(sql and key(sql) in feedback),candidate=sql))
  return sql
 def choose(self,o,pool,schema,feedback):
  if not pool:return o['issue_sql']
  matching=[c for c in pool if feedback.get(key(c['sql']),{}).get('matches_example')]
  if matching and self.config['final_semantics']:
   def score(c):
    f=feedback[key(c['sql'])];ev=evidence(f);weak=self.config['weak_evidence'] and (ev['empty'] or ev['null'])
    return self.pair.score(o['task']['question'],o['issue_sql'],c,schema,f,weak) if self.config['pair_selector'] else semantic_score(o['task']['question'],o['issue_sql'],c,schema,f,weak)
   return max(matching,key=lambda c:(score(c),-len(c['sql']),key(c['sql'])))['sql']
  if matching:
   if not self.config['select_ranker'] or not self.post.data.get('enabled'):
    return max(matching,key=fixed_priority)['sql']
   return max(matching,key=lambda c:self.post.score(o['task']['question'],o['issue_sql'],c,schema,feedback[key(c['sql'])],True))['sql']
  executable=[c for c in pool if feedback.get(key(c['sql']),{}).get('ok')]
  return max(executable or pool,key=lambda c:self.pre.score(o['task']['question'],o['issue_sql'],c,schema or []))['sql']
 def act(self,o):
  action=self._act(o);ledger=build_ledger(o,[dict(p,sql=extract_sql(p['text']) or p['text']) for p in self.raw]);problems=validate_action(ledger,action,o['history'])
  if problems:raise RuntimeError(str(problems))
  if action['tool']=='submit':
   pool,schema,feedback=pool_from_history(o,self.proposed,self.config['rules'],self.config['semantic_rules']);checked=[]
   for event in o['history']:
    if event['tool']=='check':checked.append(dict(sql=event['sql'],sources=next((c['sources'] for c in pool if key(c['sql'])==key(event['sql'])),[]),ok=event['observation'].get('ok'),public_match=event['observation'].get('matches_example'),selected=key(event['sql'])==key(action['sql'])))
   append_log(dict(event='decision',task_id=o['task']['id'],reason='system_search',generations=len(self.raw),remaining_tools=o['remaining'],candidates=checked,submitted=action['sql'],pool_size=len(pool),pool=pool))
  return action
 def _act(self,o):
  history=o['history']
  if not history:return dict(tool='check',sql=o['issue_sql'])
  pool,schema,feedback=pool_from_history(o,self.proposed,self.config['rules'],self.config['semantic_rules'])
  if not o['remaining']:return dict(tool='submit',sql=self.choose(o,pool,schema,feedback))
  tools={e['tool'] for e in history}
  if 'repair_hint' not in tools:return dict(tool='repair_hint')
  if schema is None:return dict(tool='schema')
  checked={key(e['sql']) for e in history if e['tool']=='check'}
  if not self.seed_checked:
   self.seed_checked=True
   hint=next((c for c in pool if 'fixed_hint' in c['sources'] and key(c['sql']) not in checked),None)
   if hint:return dict(tool='check',sql=hint['sql'])
  if not self.raw:
   sql=self.call_model(o,pool,feedback)
   if sql and key(sql) not in checked:return dict(tool='check',sql=sql)
   pool,schema,feedback=pool_from_history(o,self.proposed,self.config['rules'],self.config['semantic_rules'])
  matched=[i for i,e in enumerate(history) if e['tool']=='check' and e['observation'].get('matches_example')]
  pending=[c for c in pool if key(c['sql']) not in checked]
  if matched:
   weak=any((evidence(e['observation'])['empty'] or evidence(e['observation'])['null']) for e in history if e['tool']=='check' and e['observation'].get('matches_example'))
   if self.config['adaptive_second'] and weak and len(self.raw)<2 and o['remaining']>=1:
    self.review_conflicts=conflicts(o['task']['question'],o['issue_sql'],pool,schema,feedback);sql=self.call_model(o,pool,feedback)
    if sql and key(sql) not in checked:return dict(tool='check',sql=sql)
    pool,schema,feedback=pool_from_history(o,self.proposed,self.config['rules'],self.config['semantic_rules']);pending=[c for c in pool if key(c['sql']) not in checked]
   later_checks=sum(e['tool']=='check' for e in history[matched[0]+1:])
   weak_extra=self.config['weak_evidence'] and weak and later_checks==0 and bool(pending)
   if (not weak_extra) and (self.config['first_match'] or later_checks>=self.config['extra_checks_after_match'] or not pending):return dict(tool='submit',sql=self.choose(o,pool,schema,feedback))
  failed_checks=sum(e['tool']=='check' and not e['observation'].get('matches_example') for e in history)
  if not matched and len(self.raw)<2 and (not pending or o['remaining']<=2 or failed_checks>=4):
   sql=self.call_model(o,pool,feedback)
   if sql and key(sql) not in checked:return dict(tool='check',sql=sql)
   pool,schema,feedback=pool_from_history(o,self.proposed,self.config['rules'],self.config['semantic_rules']);pending=[c for c in pool if key(c['sql']) not in checked]
  if pending:
   candidate=max(pending,key=lambda c:(self.pre.score(o['task']['question'],o['issue_sql'],c,schema),key(c['sql'])))
   return dict(tool='check',sql=candidate['sql'])
  return dict(tool='submit',sql=self.choose(o,pool,schema,feedback))

def pool_schema(o):return next((e['observation'] for e in o['history'] if e['tool']=='schema'),[])

def create_agent(checkpoint=None):
 if checkpoint is None:checkpoint=HERE/'selected_simple.json'
 config=dict(rules=True,check_ranker=True,select_ranker=True,first_match=False,extra_checks_after_match=1,final_semantics=True,weak_evidence=True,pair_selector=True,semantic_rules=True,adaptive_second=True,independent_first=False,compact_feedback=False)
 if checkpoint:
  supplied=json.loads(Path(checkpoint).read_text(encoding='utf-8'));assert set(supplied)<=set(config);config.update(supplied)
 assert all(type(config[k]) is bool for k in ('rules','check_ranker','select_ranker','first_match','final_semantics','weak_evidence','pair_selector','semantic_rules','adaptive_second','independent_first','compact_feedback'))
 assert type(config['extra_checks_after_match']) is int and 0<=config['extra_checks_after_match']<=2
 return SearchAgent(config)
