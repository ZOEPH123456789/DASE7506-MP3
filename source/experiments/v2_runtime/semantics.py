"""Question/SQL risk cues, public evidence strength, and CPU pair comparison."""
import json,re
from pathlib import Path
from sqlglot import exp
from cpu_controller import parse,key
from ranking import tokens
NAMES=['identifier_error','lost_question_literal','at_most_wrong_direction','at_least_wrong_direction','any_after_max','all_after_min','row_negation_for_entity_absence','count_without_requested_relation','multiword_name_in_one_part','name_parts_reversed','scalar_subquery_for_plural','missing_average_comparison','output_table_overlap','extra_unasked_number','single_table_count_grouped_by_key','change_size','weak_empty','weak_null']
def evidence(feedback):
 f=feedback or {};rows=f.get('rows',[])
 return dict(empty=f.get('row_count')==0,null=bool(rows) and all(v is None for row in rows for v in row),matched=f.get('matches_example') is True)
def values(question,original,sql,schema,feedback=None):
 tree=parse(sql);base=parse(original);q=question.casefold();words=tokens(question)
 if tree is None:return [1.0]+[0.0]*(len(NAMES)-1)
 from schema_checks import analyze_sql
 issues=analyze_sql(sql,schema);ident=sum(len(s['issues']) for s in issues.get('scopes',[]))
 def lits(t):return [x.this.casefold().strip('%_') for x in t.find_all(exp.Literal) if x.is_string and x.this.strip('%_')] if t else []
 new_literals=lits(tree);new_words=set(re.findall(r'[a-z0-9]+',' '.join(new_literals)))
 lost=sum(v in q and v not in new_literals and not set(re.findall(r'[a-z0-9]+',v))<=new_words for v in lits(base))
 comparators=list(tree.find_all(exp.GTE))+list(tree.find_all(exp.GT))+list(tree.find_all(exp.LTE))+list(tree.find_all(exp.LT))
 atmost=bool(re.search(r'\bat most\b|\bno more than\b',q));atleast=bool(re.search(r'\bat least\b|\bno fewer than\b',q))
 wrongmost=atmost and any(isinstance(c,(exp.GTE,exp.GT)) and c.find_ancestor(exp.Having) for c in comparators)
 wrongleast=atleast and any(isinstance(c,(exp.LTE,exp.LT)) and c.find_ancestor(exp.Having) for c in comparators)
 aftermax=bool('after' in words and 'any' in words and any(isinstance(c.expression,exp.Subquery) and c.expression.find(exp.Max) for c in comparators if isinstance(c,(exp.GT,exp.GTE))))
 aftermin=bool('after' in words and 'all' in words and any(isinstance(c.expression,exp.Subquery) and c.expression.find(exp.Min) for c in comparators if isinstance(c,(exp.GT,exp.GTE))))
 absence=bool(re.search(r'\bnever\b|\bwithout\b|\bdo not have\b|\bhave not\b',q));rowneg=absence and bool(tree.find(exp.NEQ)) and not bool(tree.find(exp.Not) or tree.find(exp.Except))
 requested=bool(words&{'enrollment','enrolment','enrolled','frequency','frequently','purchased','bought','transactions'})
 query_tables=[t.name.casefold() for t in tree.find_all(exp.Table)];relation_terms={'enroll','enrol','transaction','order','purchase','sale'}
 missing_relation=requested and bool(tree.find(exp.Count)) and not any(any(w in t for w in relation_terms) for t in query_tables)
 name_fields_first={'fname','firstname','first_name'};name_fields_last={'lname','lastname','last_name','surname'};names=[];multipart=False
 for c in tree.find_all(exp.EQ):
  if isinstance(c.this,exp.Column) and isinstance(c.expression,exp.Literal) and c.expression.is_string:
   col=c.this.name.casefold();v=c.expression.this.casefold();
   if col in name_fields_first|name_fields_last:
    multipart |= len(v.split())>1;names.append((col,v))
 reversed_names=any(first in q and last in q and q.find(first)>q.find(last) for cf,first in names if cf in name_fields_first for cl,last in names if cl in name_fields_last)
 scalar_plural=bool(words&{'all','every','each'}) and any(isinstance(c.expression,exp.Subquery) and not any(c.expression.find(k) for k in (exp.AggFunc,exp.Limit)) for c in tree.find_all(exp.EQ))
 missing_avg=bool(words&{'older','younger','above','below'}) and ('average' in words or 'mean' in words) and not bool(tree.find(exp.Avg))
 aliases={t.alias_or_name.casefold():t.name for t in tree.find_all(exp.Table)};out_tables=[aliases.get(c.table.casefold(),'') for p in tree.expressions for c in p.find_all(exp.Column)];overlap=len(words&tokens(' '.join(out_tables)))/max(1,len(tokens(' '.join(out_tables))))
 numbers=set(re.findall(r'\b\d+(?:\.\d+)?\b',q));extra=sum(not x.is_string and str(x.this) not in numbers and str(x.this) not in ('0','1') for x in tree.find_all(exp.Literal))
 grouped_key=False
 if len(query_tables)==1 and tree.find(exp.Count) and tree.args.get('group'):
  primary={c['name'].casefold() for t in schema if t['name'].casefold()==query_tables[0] for c in t['columns'] if c.get('pk')}
  grouped_key=bool(primary&{c.name.casefold() for c in tree.args['group'].find_all(exp.Column)})
 from difflib import SequenceMatcher
 ev=evidence(feedback);v=[min(ident,3),min(lost,3),float(bool(wrongmost)),float(bool(wrongleast)),float(aftermax),float(aftermin),float(rowneg),float(missing_relation),float(multipart),float(reversed_names),float(scalar_plural),float(missing_avg),overlap,min(extra,3),float(grouped_key),1-SequenceMatcher(None,original,sql).ratio(),float(ev['empty']),float(ev['null'])];assert len(v)==len(NAMES);return v

def semantic_score(question,original,candidate,schema,feedback=None,weak=True):
 v=values(question,original,candidate['sql'],schema,feedback);weights=[-6,-5,-6,-6,-4,-4,-4,-4,-2,-3,-2,-4,2,-.3,-2,-.1,0,0]
 if not weak:weights=[-6,-2,-3,-3,-2,-2,-2,-2,-1,-1,-1,-2,2,-.3,-1,-.1,0,0]
 return sum(a*b for a,b in zip(v,weights))

class PairSelector:
 def __init__(self,path):self.data=json.loads(Path(path).read_text(encoding='utf-8')) if path and Path(path).exists() else None
 def score(self,question,original,candidate,schema,feedback,weak=True):
  if not self.data or not self.data.get('enabled'):return semantic_score(question,original,candidate,schema,feedback,weak)
  v=values(question,original,candidate['sql'],schema,feedback)
  return sum(w*x for w,x in zip(self.data['weights'],v))

def conflicts(question,original,pool,schema,feedback):
 matched=[c for c in pool if feedback.get(key(c['sql']),{}).get('matches_example')]
 return [dict(sql=c['sql'],evidence=evidence(feedback[key(c['sql'])]),risk_cues={name:value for name,value in zip(NAMES,values(question,original,c['sql'],schema,feedback[key(c['sql'])])) if value and name not in ('change_size','output_table_overlap')}) for c in matched[:3]]
