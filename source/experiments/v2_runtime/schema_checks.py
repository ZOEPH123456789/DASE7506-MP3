"""Conservative identifier guidance from visible schema/SQL/SQLite error only.

No DB calls, answer access, SQL rewriting, or automatic semantic decisions.
Qualified references are checked in their lexical scopes. Derived outputs are
left unresolved rather than guessed. Unqualified names use actual tool errors.
"""
import copy
import json
import re
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope

def _index(schema):
    return {t['name'].casefold():dict(name=t['name'],columns={c['name'].casefold():c['name'] for c in t['columns']}) for t in schema}

def _sources(scope):
    return {a.casefold():(a,source) for a,(_,source) in scope.selected_sources.items()}

def _lookup(scope,qualifier):
    current=scope
    while current is not None:
        sources=_sources(current)
        if qualifier.casefold() in sources:return sources[qualifier.casefold()]
        current=current.parent
    return None

def _owners(index,name):
    return [dict(table=t['name'],column=t['columns'][name.casefold()]) for t in index.values() if name.casefold() in t['columns']]

def analyze_sql(sql,schema,tool_error=None):
    index=_index(schema);result=dict(scopes=[])
    try:
        tree=sqlglot.parse_one(sql,read='sqlite')
        scopes=list(traverse_scope(tree) or [])
        if not scopes:result['analysis_status']='unsupported_statement'
        for number,scope in enumerate(scopes[:8]):
            aliases=[]
            for alias,source in _sources(scope).values():
                if isinstance(source,exp.Table):
                    table=index.get(source.name.casefold())
                    aliases.append(dict(alias=alias,table=table['name'] if table else source.name))
                else:aliases.append(dict(alias=alias,table='derived_query_not_checked'))
            issues=[];seen=set()
            for c in scope.columns:
                # SQLGlot may propagate inner columns into an outer scope when
                # aliases differ in case. Validate once in the lexical SELECT;
                # correlated references still resolve through _lookup(parent).
                lexical=c.parent
                while lexical is not None and not isinstance(lexical,(exp.Select,exp.SetOperation)):
                    lexical=lexical.parent
                if lexical is not scope.expression:continue
                if not c.table or c.name=='*' or len(c.parts)>2:continue
                identity=(c.table.casefold(),c.name.casefold())
                if identity in seen:continue
                seen.add(identity);resolved=_lookup(scope,c.table)
                if resolved is None:
                    issues.append(dict(kind='unknown_qualifier',reference=c.sql(dialect='sqlite'),visible_aliases=[a['alias'] for a in aliases]));continue
                alias,source=resolved
                if not isinstance(source,exp.Table):continue
                table=index.get(source.name.casefold())
                if table is None:
                    issues.append(dict(kind='table_not_in_schema',alias=alias,table=source.name));continue
                if c.name.casefold() in table['columns']:continue
                owners=_owners(index,c.name);visible=[];current=scope
                while current is not None:
                    for other_alias,other_source in _sources(current).values():
                        if isinstance(other_source,exp.Table) and other_source.name.casefold() in index:
                            t=index[other_source.name.casefold()]
                            if c.name.casefold() in t['columns']:visible.append(dict(alias=other_alias,table=t['name'],column=t['columns'][c.name.casefold()]))
                    current=current.parent
                issues.append(dict(kind='column_not_in_referenced_table',reference=c.sql(dialect='sqlite'),referenced_table=table['name'],schema_column_owners=owners,visible_owner_aliases=visible))
            if aliases or issues:result['scopes'].append(dict(scope=number,aliases=aliases,issues=issues))
        if len(scopes)>8:result['analysis_partial']=True
    except Exception as e:
        result['analysis_status']='parse_or_scope_unresolved';result['parser_error_type']=type(e).__name__
    # SQLite's observed error is authoritative for unqualified/ambiguous names.
    message=(tool_error or {}).get('message','')
    match=re.search(r'(no such column|ambiguous column name):\s*(.+)$',message,re.I)
    if match:
        raw=match.group(2).strip();name=raw.rsplit('.',1)[-1].strip('"`[]')
        result['observed_column_error']=dict(message=message,column_name=name,schema_column_owners=_owners(index,name))
    return result

def augment_messages(messages,schema):
    messages=copy.deepcopy(messages);payload=json.loads(messages[-1]['content'])
    queries=[('current_sql',payload['current_sql'],None)]
    latest=payload.get('latest_tool_feedback')
    if latest:
        error=latest.get('observation',{}).get('error')
        if latest['sql']==payload['current_sql']:queries[0]=('current_sql',payload['current_sql'],error)
        else:queries.append(('latest_checked_sql',latest['sql'],error))
    payload['schema_guidance']=dict(
        instruction='Use these schema-derived alias and column checks. Owners are possibilities, not an answer. Preserve the question conditions. Derived or unresolved references are not declared invalid.',
        queries=[dict(role=role,**analyze_sql(sql,schema,error)) for role,sql,error in queries],
        semantic_correctness_not_verified=True)
    messages[-1]['content']=json.dumps(payload,ensure_ascii=False)
    return messages
