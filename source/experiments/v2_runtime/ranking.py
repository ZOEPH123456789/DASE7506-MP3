"""CPU-only candidate features and optional linear ranking; no answer access."""
import hashlib,json,math,re
from difflib import SequenceMatcher
from pathlib import Path
from sqlglot import exp
from cpu_controller import parse
from schema_checks import analyze_sql

RULES=['original','fixed_hint','model_proposal','column_owner','output_or_ambiguous_owner','identifier_spelling','missing_fk_join','deduplicate_output','exists_semijoin']
NAMES=['bias','edit_similarity','length','joins','conditions','groups','orders','limit','distinct','exists','not','count','avg','sum','min','max','union','output_columns','identifier_issues','analysis_uncertain','output_question_overlap','table_question_overlap','removed_conditions','added_joins','depth']+['source_'+r for r in RULES]
FLAGS=['count','avg','sum','min','max','negative','unique','each','top']
NAMES += [f'question_{q}_sql_{s}' for q in FLAGS for s in ('count','avg','sum','min','max','distinct','exists','groups','limit')]
POST_NAMES=NAMES+['public_match','execution_ok','row_count','truncated','empty_result','public_columns_overlap']
def tokens(text):
 text=re.sub(r'([a-z])([A-Z])',r'\1 \2',text)
 return set(re.findall(r'[a-z]+',text.casefold()))
def features(question,original,candidate,schema,feedback=None,post=False):
 sql=candidate['sql'];tree=parse(sql);base=parse(original);q=tokens(question);sources=set(candidate.get('sources',[]))|{candidate.get('rule','')}
 if tree is None:return [0.0]*len(POST_NAMES if post else NAMES)
 count=lambda cls:len(list(tree.find_all(cls)))
 agg={k:bool(count(cls)) for k,cls in [('count',exp.Count),('avg',exp.Avg),('sum',exp.Sum),('min',exp.Min),('max',exp.Max)]}
 groups=bool(tree.args.get('group'));distinct=bool(tree.args.get('distinct'));exists=bool(count(exp.Exists));limit=bool(tree.args.get('limit'))
 cols=[c.name for p in tree.expressions for c in p.find_all(exp.Column)];tables=[t.name for t in tree.find_all(exp.Table)]
 issues=analyze_sql(sql,schema);number_issues=sum(len(s['issues']) for s in issues.get('scopes',[]))
 nconditions=count(exp.Predicate);before_conditions=len(list(base.find_all(exp.Predicate))) if base else 0
 joins=count(exp.Join);before_joins=len(list(base.find_all(exp.Join))) if base else 0
 values=[1.0,SequenceMatcher(None,original,sql).ratio(),min(len(sql)/1000,4),min(joins/5,2),min(nconditions/8,2),float(groups),float(bool(tree.args.get('order'))),float(limit),float(distinct),float(exists),float(bool(count(exp.Not))),*[float(agg[k]) for k in ('count','avg','sum','min','max')],float(bool(count(exp.Union))),min(len(tree.expressions)/5,2),min(number_issues/4,2),float(issues.get('analysis_status')=='parse_or_scope_unresolved'),len(q&tokens(' '.join(cols)))/max(1,len(tokens(' '.join(cols)))),len(q&tokens(' '.join(tables)))/max(1,len(tokens(' '.join(tables)))),min(max(0,before_conditions-nconditions)/4,2),min(max(0,joins-before_joins)/3,2),candidate.get('depth',0)/2]
 values += [float(r in sources) for r in RULES]
 flags=dict(count=bool(q&{'many','number','count'}),avg=bool(q&{'average','mean'}),sum=bool(q&{'total','sum'}),min=bool(q&{'least','lowest','minimum','fewest','smallest'}),max=bool(q&{'most','highest','maximum','largest','greatest'}),negative=bool(q&{'not','never','without','no'}),unique=bool(q&{'distinct','different','unique'}),each=bool(q&{'each','every'}),top=bool(q&{'top','first'}))
 structures=dict(agg,distinct=distinct,exists=exists,groups=groups,limit=limit)
 values += [float(flags[k] and structures[s]) for k in FLAGS for s in ('count','avg','sum','min','max','distinct','exists','groups','limit')]
 assert len(values)==len(NAMES)
 if post:
  f=feedback or {};values += [float(f.get('matches_example') is True),float(f.get('ok') is True),min(f.get('row_count',0)/20,3),float(bool(f.get('truncated'))),float(f.get('row_count')==0),len(q&tokens(' '.join(f.get('columns',[]))))/max(1,len(tokens(' '.join(f.get('columns',[])))))]
 return values

def fixed_priority(candidate):
 sources=set(candidate.get('sources',[]))|{candidate.get('rule','')}
 order=['column_owner','model_proposal','fixed_hint','missing_fk_join','identifier_spelling','deduplicate_output','exists_semijoin','output_or_ambiguous_owner','original']
 return max((len(order)-i for i,k in enumerate(order) if k in sources),default=0)-candidate.get('depth',0)*.1

class Ranker:
 def __init__(self,path):self.data=json.loads(Path(path).read_text(encoding='utf-8')) if path else None
 def score(self,question,original,candidate,schema,feedback=None,post=False):
  if not self.data or not self.data.get('enabled'):return fixed_priority(candidate)
  names=POST_NAMES if post else NAMES;assert self.data['feature_names']==names
  values=features(question,original,candidate,schema,feedback,post)
  return sum(w*x for w,x in zip(self.data['weights'],values))

def pool_from_history(observation,proposals=(),use_rules=True,semantic_rules=False):
 from cpu_controller import key
 from repairs import expand
 rows={};schema=next((e['observation'] for e in observation['history'] if e['tool']=='schema'),None);feedback={}
 def add(sql,source,extra=None):
  canonical=key(sql)
  if canonical is None:return
  c=rows.setdefault(canonical,dict(sql=sql,sources=[],depth=0))
  if source not in c['sources']:c['sources'].append(source)
  if extra:
   for k,v in extra.items():
    if k!='sql':c[k]=v
 add(observation['issue_sql'],'original')
 for e in observation['history']:
  if e['tool']=='repair_hint':
   for sql in e['observation']:add(sql,'fixed_hint')
  if e['tool'] in ('check','execute'):add(e['sql'],'observed');feedback[key(e['sql'])]=e['observation']
 for sql in proposals:add(sql,'model_proposal')
 if use_rules and schema:
  seeds=[c['sql'] for c in list(rows.values()) if set(c['sources'])&{'original','fixed_hint','model_proposal'}]
  for c in expand(seeds,schema,feedback,limit=32,max_depth=2):add(c['sql'],c['rule'],c)
 if semantic_rules and schema:
  from semantic_repairs import expand_semantic
  seeds=[c['sql'] for c in list(rows.values()) if set(c['sources'])&{'original','fixed_hint','model_proposal'}]
  for c in expand_semantic(seeds,observation.get('task',{}).get('question',''),schema,limit=20):add(c['sql'],c['rule'],c)
 return list(rows.values()),schema,feedback
