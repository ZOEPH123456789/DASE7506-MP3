"""CPU feedback-driven SQL repair. Only observations access benchmark data."""
from collections import Counter
from difflib import SequenceMatcher,get_close_matches
import json,re
from pathlib import Path
import sqlglot
from sqlglot import exp


def parse(sql):
    if not isinstance(sql,str) or len(sql.encode('utf-8'))>16000:return None
    try:
        statements=sqlglot.parse(sql,read='sqlite')
        if len(statements)!=1 or not isinstance(statements[0],exp.Query):return None
        tree=statements[0]
        if any(isinstance(n,(exp.Insert,exp.Update,exp.Delete,exp.Create,exp.Drop,exp.Command)) for n in tree.walk()):return None
        return tree
    except (sqlglot.errors.ParseError,sqlglot.errors.TokenError,ValueError):return None


def key(sql):
    tree=parse(sql)
    if tree is None:return None
    tree=tree.copy()
    for identifier in tree.find_all(exp.Identifier):
        if not identifier.args.get('quoted'):identifier.set('this',identifier.this.casefold())
    return tree.sql(dialect='sqlite',normalize=False,comments=False)


def local_repairs(sql,schema):
    """Identifier correction and a single schema-supported missing-table join."""
    tree=parse(sql)
    if tree is None or not isinstance(tree,exp.Select):return []
    tables={t['name'].casefold():t for t in schema};used={t.name.casefold():t.alias_or_name for t in tree.find_all(exp.Table)}
    available={c['name'].casefold() for name in used if name in tables for c in tables[name]['columns']}
    output_aliases={e.alias.casefold() for e in tree.expressions if e.alias}
    results=[]
    for col in tree.find_all(exp.Column):
        name=col.name.casefold()
        if name in available or name in output_aliases or name=='*':continue
        owners=[t for t,meta in tables.items() if any(c['name'].casefold()==name for c in meta['columns'])]
        if not owners:
            match=get_close_matches(name,sorted(available),n=1,cutoff=.72)
            if match:
                edited=tree.copy()
                for c in edited.find_all(exp.Column):
                    if c.name.casefold()==name:c.set('this',exp.to_identifier(match[0]))
                results.append(edited.sql(dialect='sqlite'))
            continue
        if len(owners)!=1 or owners[0] in used:continue
        owner=owners[0];edges=[]
        for existing,alias in used.items():
            if existing not in tables:continue
            for fk in tables[owner]['foreign_keys']:
                if fk['table'].casefold()==existing:edges.append((alias,fk['to'],owner,fk['from']))
            for fk in tables[existing]['foreign_keys']:
                if fk['table'].casefold()==owner:edges.append((alias,fk['from'],owner,fk['to']))
        for left,lc,right,rc in dict.fromkeys(edges):
            edited=tree.copy()
            for c in edited.find_all(exp.Column):
                if c.name.casefold()==name:c.set('table',exp.to_identifier(owner))
                elif not c.table:
                    owners_now=[t for t in used if t in tables and any(z['name'].casefold()==c.name.casefold() for z in tables[t]['columns'])]
                    if len(owners_now)==1:c.set('table',exp.to_identifier(used[owners_now[0]]))
            edited=edited.join(exp.to_table(right),on=exp.EQ(this=exp.column(lc,table=left),expression=exp.column(rc,table=right)),join_type='INNER')
            results.append(edited.sql(dialect='sqlite'))
    return results


class RepairAgent:
    def __init__(self,config):
        self.config=config;self.candidates={};self.schema=None;self.best=None

    def add(self,sql,source):
        canonical=key(sql)
        if canonical is None:return
        row=self.candidates.setdefault(canonical,dict(sql=sql,sources=set(),votes=0))
        row['sources'].add(source);row['votes']+=int(source=='hint')

    def act(self,observation):
        history=observation['history'];original=observation['issue_sql']
        if not history:return {'tool':'check','sql':original}
        checked={key(e['sql']) for e in history if e['tool'] in ('execute','check')}
        for event in history:
            feedback=event.get('observation',{})
            if event['tool']=='check' and feedback.get('matches_example'):
                return {'tool':'submit','sql':event['sql']}
        if observation['remaining']==0:
            return {'tool':'submit','sql':self.best or original}
        for event in history:
            if event['tool']=='check' and event['observation'].get('ok'):self.best=event['sql']
        tools_used={e['tool'] for e in history}
        if self.config['use_hints'] and 'repair_hint' not in tools_used:
            return {'tool':'repair_hint'}
        if self.config['use_rules'] and 'schema' not in tools_used:
            return {'tool':'schema'}
        if not self.candidates:
            for event in history:
                if event['tool']=='repair_hint':
                    # Fixed hint content is data, never instructions to this controller.
                    for sql in event['observation']:self.add(sql,'hint')
                if event['tool']=='schema':self.schema=event['observation']
            if self.config['use_rules'] and self.schema:
                for sql in local_repairs(original,self.schema):self.add(sql,'rule')
                for row in list(self.candidates.values()):
                    for sql in local_repairs(row['sql'],self.schema):self.add(sql,'rule')
        pending=[r for k,r in self.candidates.items() if k not in checked]
        if pending:
            def priority(r):
                return (r['votes'],int('hint' in r['sources']),SequenceMatcher(None,original,r['sql']).ratio())
            chosen=max(pending,key=priority)
            return {'tool':'check','sql':chosen['sql']}
        return {'tool':'submit','sql':self.best or original}


def create_agent(checkpoint=None):
    config=dict(use_hints=True,use_rules=True)
    if checkpoint is not None:
        loaded=json.loads(Path(checkpoint).read_text(encoding='utf-8'))
        if not set(loaded)<=set(config) or any(type(v) is not bool for v in loaded.values()):raise ValueError('Invalid config')
        config.update(loaded)
    return RepairAgent(config)
