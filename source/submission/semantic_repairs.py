"""Small syntax-tree semantic hypotheses, never task-ID/answer rules."""
import re
from sqlglot import exp
from cpu_controller import parse,key

def expand_semantic(seeds,question,schema,limit=20):
 q=question.casefold();out=[];seen={key(s) for s in seeds}
 def emit(tree,rule,parent):
  sql=tree.sql(dialect='sqlite');k=key(sql)
  if k and k not in seen and len(out)<limit:seen.add(k);out.append(dict(sql=sql,rule=rule,parent_sql=parent,depth=1,reason='Question-supported semantic hypothesis; unverified.'))
 for sql in seeds:
  t=parse(sql)
  if t is None:continue
  for cls in (exp.GTE,exp.GT,exp.LTE,exp.LT):
   for i,c in enumerate(t.find_all(cls)):
    target=None
    if c.find_ancestor(exp.Having) and re.search(r'at most|no more than',q) and cls in (exp.GTE,exp.GT):target=exp.LTE
    if c.find_ancestor(exp.Having) and re.search(r'at least|no fewer than',q) and cls in (exp.LTE,exp.LT):target=exp.GTE
    if target:
     e=t.copy();node=list(e.find_all(cls))[i];node.replace(target(this=node.this.copy(),expression=node.expression.copy()));emit(e,'question_comparison',sql)
  if 'after' in q and ('any' in q or 'all' in q):
   source=exp.Max if 'any' in q else exp.Min;target=exp.Min if 'any' in q else exp.Max
   for i,c in enumerate(t.find_all(source)):
    if c.find_ancestor(exp.Subquery):
     e=t.copy();node=list(e.find_all(source))[i];node.replace(target(this=node.this.copy()));emit(e,'quantified_extremum',sql)
  # A scalar subquery may discard multiple matching records. IN is only a
  # candidate, never asserted equivalent for every question.
  if re.search(r'\ball\b|\bevery\b|\beach\b',q):
   for i,c in enumerate(t.find_all(exp.EQ)):
    if isinstance(c.expression,exp.Subquery) and not c.expression.find(exp.AggFunc) and not c.expression.find(exp.Limit):
     e=t.copy();node=list(e.find_all(exp.EQ))[i];node.replace(exp.In(this=node.this.copy(),query=node.expression.copy()));emit(e,'plural_subquery',sql)
  # Entity-level absence: propose NOT IN in addition to row-wise !=, but
  # protect against NULL foreign keys explicitly.
  if isinstance(t,exp.Select) and re.search(r'\bnever\b|\bwithout\b|\bdo not have\b',q) and not t.args.get('joins'):
   for c in t.find_all(exp.NEQ):
    if not isinstance(c.this,exp.Column) or not isinstance(c.expression,exp.Literal):continue
    base=t.args.get('from');
    if not base or not isinstance(base.this,exp.Table):continue
    source=base.this.name.casefold()
    if all(isinstance(p,exp.Column) for p in t.expressions) and not t.args.get('group'):
     left=t.copy();right=t.copy();left.set('where',None);right.set('where',exp.Where(this=exp.EQ(this=c.this.copy(),expression=c.expression.copy())))
     emit(exp.Except(this=left,expression=right,distinct=True),'entity_absence_set_difference',sql)
    for owner in schema:
     for fk in owner.get('foreign_keys',[]):
      if fk['table'].casefold()!=source:continue
      if not any(x['name'].casefold()==c.this.name.casefold() for x in owner['columns']):continue
      inner=exp.select(exp.column(fk['from'])).from_(owner['name']).where(exp.and_(exp.EQ(this=exp.column(c.this.name),expression=c.expression.copy()),exp.Not(this=exp.Is(this=exp.column(fk['from']),expression=exp.Null()))))
      e=t.copy();e.set('where',exp.Where(this=exp.Not(this=exp.In(this=exp.column(fk['to'],table=base.this.alias_or_name),query=inner))));emit(e,'entity_absence',sql)
  if len(out)>=limit:break
  if isinstance(t,exp.Select):
   if re.search(r'\beach\b|\bevery\b|\bper\b',q) and t.find(exp.AggFunc) and len(list(t.find_all(exp.Select)))==1:
    plain=[p for p in t.expressions if isinstance(p,exp.Column)]
    if plain:
     grouped=list(t.args['group'].expressions) if t.args.get('group') else []
     additions=[p.copy() for p in plain if not any(p==g for g in grouped)]
     if additions:
      e=t.copy();e.set('group',exp.Group(expressions=[g.copy() for g in grouped]+additions));emit(e,'requested_group_granularity',sql)
   base=t.args.get('from');tables={x['name'].casefold():x for x in schema}
   if base and isinstance(base.this,exp.Table) and not t.args.get('joins'):
    root=base.this.name.casefold();alias=base.this.alias_or_name;meta=tables.get(root)
    if meta and t.find(exp.Count) and re.search(r'enrol|enroll|frequen|occurs|occur|purchased|bought',q):
     for child in schema:
      for fk in child.get('foreign_keys',[]):
       if fk['table'].casefold()!=root:continue
       e=t.copy();e=e.join(exp.to_table(child['name']).as_('records'),on=exp.EQ(this=exp.column(fk['to'],table=alias),expression=exp.column(fk['from'],table='records')),join_type='INNER');emit(e,'count_relation',sql)
       if re.search(r'\bstudent',q):
        student=next((c['name'] for c in child['columns'] if re.search(r'student.*id|stu_?id',c['name'],re.I)),None)
        if student:
         unique=e.copy()
         for c in list(unique.find_all(exp.Count)):c.set('this',exp.Distinct(expressions=[exp.column(student,table='records')]))
         emit(unique,'count_related_entities',sql)
    if meta and re.search(r'older|younger',q) and re.search(r'average|mean',q) and re.search(r'gender|sex',q):
     age=next((c['name'] for c in meta['columns'] if c['name'].casefold()=='age'),None);gender=next((c['name'] for c in meta['columns'] if c['name'].casefold() in ('gender','sex')),None)
     if age and gender:
      e=t.copy()
      for c in e.find_all(exp.Column):
       if not c.table:c.set('table',exp.to_identifier(alias))
      avg=exp.select(exp.Avg(this=exp.column(age,table='average_group'))).from_(exp.to_table(meta['name']).as_('average_group')).where(exp.EQ(this=exp.column(gender,table='average_group'),expression=exp.column(gender,table=alias)))
      comparison=(exp.GT if 'older' in q else exp.LT)(this=exp.column(age,table=alias),expression=exp.Subquery(this=avg));old=e.args.get('where');e.set('where',exp.Where(this=exp.and_(old.this.copy(),comparison) if old else comparison));emit(e,'within_group_average',sql)
   # Ambiguous personal-name decomposition remains a hypothesis; it is not
   # asserted correct for compound surnames or every language's name order.
   if base and isinstance(base.this,exp.Table) and len(list(t.find_all(exp.Select)))==1:
    meta=tables.get(base.this.name.casefold());first=next((c['name'] for c in (meta or {}).get('columns',[]) if c['name'].casefold() in ('fname','firstname','first_name')),None);last=next((c['name'] for c in (meta or {}).get('columns',[]) if c['name'].casefold() in ('lname','lastname','last_name','surname')),None)
    if first and last:
     for i,c in enumerate(t.find_all(exp.EQ)):
      if isinstance(c.this,exp.Column) and isinstance(c.expression,exp.Literal) and c.expression.is_string and c.this.name.casefold()==last.casefold():
       words=c.expression.this.split()
       if len(words)==2 and c.expression.this.casefold() in q:
        e=t.copy();node=list(e.find_all(exp.EQ))[i];qual=node.this.table;node.replace(exp.and_(exp.EQ(this=exp.column(last,table=qual or None),expression=exp.Literal.string(words[-1])),exp.EQ(this=exp.column(first,table=qual or None),expression=exp.Literal.string(words[0]))));emit(e,'name_components',sql)
     eqs=list(t.find_all(exp.EQ))
     for i,a in enumerate(eqs):
      for j,b in enumerate(eqs):
       if i>=j or not all(isinstance(x.this,exp.Column) and isinstance(x.expression,exp.Literal) and x.expression.is_string for x in (a,b)):continue
       names={a.this.name.casefold():a.expression.this,b.this.name.casefold():b.expression.this}
       if first.casefold() in names and last.casefold() in names and names[last.casefold()].casefold()+' '+names[first.casefold()].casefold() in q:
        e=t.copy();copies=list(e.find_all(exp.EQ));copies[i].set('expression',b.expression.copy());copies[j].set('expression',a.expression.copy());emit(e,'name_component_order',sql)
 return out
