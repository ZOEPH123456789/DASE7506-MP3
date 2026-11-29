"""Bounded structural hypotheses. No answers, file/DB access, or model calls."""
from collections import deque
from difflib import get_close_matches
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope
from cpu_controller import parse,key

def one_step(sql,schema,feedback=None):
    tree=parse(sql)
    if tree is None:return []
    metadata={t['name'].casefold():{c['name'].casefold():c['name'] for c in t['columns']} for t in schema}
    result=[]
    def emit(edited,rule,reason):
        text=edited.sql(dialect='sqlite');canonical=key(text)
        if canonical and canonical!=key(sql):result.append(dict(sql=text,rule=rule,reason=reason))
    columns=list(tree.find_all(exp.Column))
    try:scopes=traverse_scope(tree)
    except (sqlglot.errors.OptimizeError,ValueError):return []
    for scope in scopes:
        try:scope_columns=list(scope.columns)
        except (sqlglot.errors.OptimizeError,ValueError):continue
        aliases={alias:source.name.casefold() for alias,source in scope.sources.items() if isinstance(source,exp.Table) and source.name.casefold() in metadata}
        aliases_ci={a.casefold():a for a in aliases}
        for col in scope_columns:
            if col.is_star or col.find_ancestor(exp.Select,exp.SetOperation) is not scope.expression:continue
            # Unknown/derived sources stay uncertain; don't guess their columns.
            name=col.name.casefold();qualifier=aliases_ci.get(col.table.casefold()) if col.table else None
            if col.table and qualifier is None:continue
            owners=[a for a,t in aliases.items() if name in metadata[t]]
            index=next((i for i,c in enumerate(columns) if c is col),None)
            if index is None:continue
            qualified_missing=qualifier is not None and name not in metadata[aliases[qualifier]]
            projected=any(col is p or col in list(p.walk()) for p in scope.expression.expressions) if isinstance(scope.expression,exp.Select) else False
            if qualified_missing or (not col.table and len(owners)>1) or (projected and len(owners)>1):
                for owner in owners[:3]:
                    if owner==qualifier:continue
                    edited=tree.copy();target=list(edited.find_all(exp.Column))[index];target.set('table',exp.to_identifier(owner))
                    emit(edited,'column_owner' if qualified_missing else 'output_or_ambiguous_owner','Same-named column on another visible physical table; semantic correctness unverified.')
            if qualified_missing and not owners:
                options=get_close_matches(name,sorted(metadata[aliases[qualifier]]),n=2,cutoff=.8)
                for option in options:
                    edited=tree.copy();list(edited.find_all(exp.Column))[index].set('this',exp.to_identifier(metadata[aliases[qualifier]][option]));emit(edited,'identifier_spelling','Similar schema column within the referenced table, not a verified synonym.')
    # Relationship edits deliberately limited to simple one-inner-join queries.
    if isinstance(tree,exp.Select) and len(tree.args.get('joins') or [])==1 and not any(tree.args.get(k) for k in ('group','having','limit','distinct')) and not any(tree.find_all(exp.AggFunc)):
        join=tree.args['joins'][0];left=tree.args.get('from');right=join.this
        if left and isinstance(left.this,exp.Table) and isinstance(right,exp.Table) and not join.args.get('side') and join.args.get('on') is not None:
            # DISTINCT is evidence-gated, not a universal response to mismatch.
            rows=(feedback or {}).get('rows',[])
            duplicated=len({repr(r) for r in rows})<len(rows)
            if duplicated and (feedback or {}).get('matches_example') is False:
                edited=tree.copy();edited.set('distinct',exp.Distinct());emit(edited,'deduplicate_output','Observed repeated output rows; DISTINCT merges equal output values.')
                alias=left.this.alias_or_name.casefold();projection_columns=[c for p in tree.expressions for c in p.find_all(exp.Column)]
                if projection_columns and all(c.table.casefold()==alias and not c.is_star for c in projection_columns) and all(isinstance(p,exp.Column) for p in tree.expressions) and not tree.args.get('order'):
                    condition=join.args['on'].copy()
                    if tree.args.get('where'):condition=exp.and_(condition,tree.args['where'].this.copy())
                    sub=exp.select('1').from_(right.copy()).where(condition)
                    edited=tree.copy();edited.set('joins',[]);edited.set('where',exp.Where(this=exp.Exists(this=sub)));emit(edited,'exists_semijoin','Preserve left-table row identity rather than deduplicating displayed names.')
    # Missing joins require an actual declared foreign-key edge, never just a
    # coincidentally shared column name. Nested scopes are left untouched here.
    if isinstance(tree,exp.Select) and not tree.args.get('with') and len(list(tree.find_all(exp.Select)))==1 and not any(tree.find_all(exp.Subquery)):
        tables={t['name'].casefold():t for t in schema}
        used={t.name.casefold():t.alias_or_name for t in tree.find_all(exp.Table) if t.name.casefold() in tables}
        for index,col in enumerate(columns):
            if col.table or col.is_star:continue
            name=col.name.casefold()
            if any(name in metadata[t] for t in used):continue
            owners=[t for t in metadata if name in metadata[t] and t not in used]
            if len(owners)!=1:continue
            owner=owners[0];edges=[]
            for existing,alias in used.items():
                for fk in tables[owner].get('foreign_keys',[]):
                    if fk['table'].casefold()==existing:edges.append((alias,fk['to'],fk['from']))
                for fk in tables[existing].get('foreign_keys',[]):
                    if fk['table'].casefold()==owner:edges.append((alias,fk['from'],fk['to']))
            for alias,left_col,right_col in dict.fromkeys(edges):
                edited=tree.copy()
                for c in edited.find_all(exp.Column):
                    if c.table:continue
                    if c.name.casefold()==name:c.set('table',exp.to_identifier(owner))
                    else:
                        owners_before=[t for t in used if c.name.casefold() in metadata[t]]
                        if len(owners_before)==1:c.set('table',exp.to_identifier(used[owners_before[0]]))
                edited=edited.join(exp.to_table(tables[owner]['name']).as_(owner),on=exp.EQ(this=exp.column(left_col,table=alias),expression=exp.column(right_col,table=owner)),join_type='INNER')
                emit(edited,'missing_fk_join','Missing column has one external owner with a declared FK; row multiplicity still needs checking.')
    return result

def expand(seeds,schema,feedback_by_key=None,limit=32,max_depth=2):
    feedback_by_key=feedback_by_key or {};seen={key(s) for s in seeds};queue=deque((s,0) for s in seeds if key(s));result=[]
    while queue and len(result)<limit:
        parent,depth=queue.popleft()
        if depth>=max_depth:continue
        for candidate in one_step(parent,schema,feedback_by_key.get(key(parent))):
            canonical=key(candidate['sql'])
            if canonical in seen:continue
            seen.add(canonical);candidate.update(parent_sql=parent,depth=depth+1);result.append(candidate);queue.append((candidate['sql'],depth+1))
            if len(result)>=limit:break
    return result
