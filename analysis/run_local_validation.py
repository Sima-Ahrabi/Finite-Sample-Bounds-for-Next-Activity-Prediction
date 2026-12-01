"""Restartable, UNREGISTERED local execution of the frozen Stage D v5 design.
No external service, no fabricated deposit. See LOCAL_PROTOCOL.md.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import platform
import sqlite3
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import run_stageD_v5 as d
from local_evidence import write_evidence

ROOT = Path(__file__).resolve().parent
SCREEN_COLS = ['log','step','n_devfit','n_devval','acc_prefix_majority','acc_vlmc',
               'acc_set_cur_len','acc_length_only','oracle_seq','oracle_set']
CONF_COLS = ['log','family','step','seq_learner','set_learner','n_devval','order','alpha_per_bound','n','decision']
SUMMARY_COLS = ['log','step','family','confirmed_decision','adds_value_new_cases','adds_value_fixed_cohort']


def now():
    return datetime.now(timezone.utc).isoformat()


def normalize(x):
    if isinstance(x, dict): return {str(k): normalize(v) for k,v in x.items()}
    if isinstance(x, (list, tuple)): return [normalize(v) for v in x]
    if isinstance(x, np.generic): return normalize(x.item())
    if isinstance(x, float) and not math.isfinite(x): return None
    return x


def encode(x):
    return json.dumps(normalize(x), ensure_ascii=False, sort_keys=True, allow_nan=False, default=str)


def digest(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def atomic_text(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def csv_out(path, df):
    atomic_text(path, df.to_csv(index=False, lineterminator='\n'))


class Store:
    """SQLite transactions are the source of truth; CSVs are replaceable exports."""
    def __init__(self, out, fingerprint):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.lock = sqlite3.connect(self.out / 'run_lock.sqlite', timeout=0)
        self.db = None
        try:
            self.lock.execute('BEGIN IMMEDIATE')  # released automatically if the process dies
        except sqlite3.OperationalError as e:
            self.lock.close()
            raise RuntimeError('Another analysis may be running. Do not start a second copy.') from e
        try:
            self.db = sqlite3.connect(self.out / 'checkpoints.sqlite')
            self.db.execute('PRAGMA journal_mode=DELETE')
            self.db.execute('PRAGMA synchronous=FULL')
            self.db.execute('CREATE TABLE IF NOT EXISTS checkpoints (key TEXT PRIMARY KEY, payload TEXT NOT NULL, sha TEXT NOT NULL, saved_utc TEXT NOT NULL)')
            self.db.commit()
            if self.db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                raise RuntimeError('Checkpoint database failed integrity check; preserve it and investigate.')
            old = self.get('identity')
            if old is None:
                self.put('identity', fingerprint)
                self.put('started', {'utc': now(), 'registered': False})
            elif old != fingerprint:
                raise RuntimeError('Frozen inputs/code/environment changed since first run. Restore the original environment; do not delete the checkpoint database.')
        except BaseException:
            self.close(); raise
    def close(self):
        if self.db is not None: self.db.close()
        self.lock.close()
    def __enter__(self): return self
    def __exit__(self, *exc): self.close()
    def get(self, key):
        row = self.db.execute('SELECT payload,sha FROM checkpoints WHERE key=?', (key,)).fetchone()
        if row is None: return None
        if digest(row[0]) != row[1]: raise RuntimeError(f'Checkpoint checksum failed: {key}')
        return json.loads(row[0])
    def put(self, key, value):
        payload = encode(value)
        old = self.get(key)
        if old is not None:
            if encode(old) != payload: raise RuntimeError(f'Refusing to overwrite checkpoint {key}')
            return
        with self.db:
            self.db.execute('INSERT INTO checkpoints VALUES (?,?,?,?)', (key,payload,digest(payload),now()))
    def keys(self, prefix):
        return [r[0] for r in self.db.execute('SELECT key FROM checkpoints ORDER BY rowid') if r[0].startswith(prefix)]
    def status(self, phase, **extra):
        atomic_text(self.out / 'RUN_STATUS.json', json.dumps({'phase':phase,'updated_utc':now(), 'registered':False,
            'saved_screening_logs':len(self.keys('screen/')), 'saved_confirmation_rows':len(self.keys('test/')), **extra}, indent=2)+'\n')


def screen_one(log, events, files, assignment):
    t0 = time.time()
    roles = d.load_roles(assignment, log)
    m = d.assigned_test_units(roles)
    if m < d.MIN_TEST:
        return {'rows': [], 'info': {'log':log,'units_assigned_to_testing':m,'max_days':None,
                'infeasible':f'fewer than {d.MIN_TEST} units assigned to testing','seconds':0.0}, 'duration_csv':None}
    unit_of = d.unit_map(log, events)
    df, info, tab = d.load(log, events, files, unit_of, roles, development_only=True)
    info['units_assigned_to_testing'] = m
    rows = []
    if info['infeasible'] is None:
        rows, split = d.screen_log(log, df, unit_of)
        info.update(split)
    info['seconds'] = round(time.time()-t0,1)
    return {'rows':rows, 'info':info,'duration_csv':tab.to_csv(index=False,lineterminator='\n')}


def screen_all(store, events, files, assignment, plan_hash):
    rows, infos = [], []
    for log in files:
        key = 'screen/'+log
        result = store.get(key)
        if result is None:
            store.status('screening', active_log=log)
            print(f'[SCREEN] {log}', flush=True)
            result = screen_one(log,events,files,assignment)
            store.put(key,result)
        else: print(f'[RESUME] screening {log} already saved', flush=True)
        rows.extend(result['rows']); infos.append(result['info'])
        if result['duration_csv'] is not None:
            atomic_text(store.out / f'duration_rule_{log}.csv',result['duration_csv'])
        csv_out(store.out/'screening_partial.csv',pd.DataFrame(rows,columns=SCREEN_COLS))
        atomic_text(store.out/'screening_info.json',json.dumps(infos,indent=2,ensure_ascii=False)+'\n')
    s = d.select_steps(pd.DataFrame(rows,columns=SCREEN_COLS))
    csv_out(store.out/'screening.csv', s)
    sel = s[s.selected != '']
    text = d.write_plan_b(sel,infos,plan_hash).replace('written by `run_stageD_v5.py screen`','written by the local runner')
    text += '\nLocal unregistered execution; see LOCAL_PROTOCOL.md.\n'
    store.put('selection', {'text':text, 'k':len(sel)})
    path = store.out/'FROZEN_SELECTION.md'
    atomic_text(path,text)
    atomic_text(str(path)+'.sha256',f'{d.sha(path)}  {path.name}\n')
    steps = d.read_plan_b(str(path))
    if len(steps) != len(sel) or any(x['log'] not in files for x in steps):
        raise RuntimeError('Invalid frozen selection')
    print(f'[FROZEN] {len(steps)} selected steps; per-bound alpha={d.per_bound_level(len(steps)):.8g}',flush=True)
    return steps


def row_key(s,order):
    return 'test/'+encode([s['log'],s['step'],str(order)])


def partial(store):
    rows = [store.get(key) for key in store.keys('test/')]
    csv_out(store.out/'confirmation_partial.csv',pd.DataFrame(rows) if rows else pd.DataFrame(columns=CONF_COLS))


def confirm_all(store, events, files, assignment, steps):
    """Same operations and stopping rules as d.confirm; one transaction per step/order."""
    a = d.per_bound_level(len(steps))
    for log in files:
        mine = [s for s in steps if s['log']==log]
        if not mine: continue
        if store.get('log_done/'+log) is not None:
            print(f'[RESUME] confirmation {log} already saved',flush=True); continue
        df = unit_of = None
        feasible = {}
        for order in d.ORDERS:
            done_key = 'order_done/'+log+'/'+str(order)
            prev = store.get(done_key)
            if prev is not None:
                feasible = prev['feasible']
                if prev['stop']: break
                continue
            store.status('confirmation', active_log=log, active_order=str(order), selected_steps=len(steps))
            print(f'[TEST] {log} order={order}',flush=True)
            if df is None:
                unit_of = d.unit_map(log,events)
                df, _, _ = d.load(log,events,files,unit_of,d.load_roles(assignment,log))
            sp = d.prepare(df,order,unit_of)
            if sp['infeasible']:
                for s in mine:
                    store.put(row_key(s,order),{**s,'order':str(order),'alpha_per_bound':a,'n':0,
                        'decision':f"not analysed ({sp['infeasible']})"})
                    partial(store)
                store.put(done_key,{'feasible':feasible,'stop':True}); break
            ex_tr,ex_te = d.all_point_examples(sp['train']),d.all_point_examples(sp['test'])
            if order=='file':
                for s in mine:
                    n=len(d.one_per_unit(ex_te.get(s['step'],[]),unit_of))
                    feasible[s['step']]=n>=d.MIN_TEST
                    if not feasible[s['step']]:
                        store.put(row_key(s,order),{**s,'order':'file','alpha_per_bound':a,'n':n,
                            'decision':f'not analysed (fewer than {d.MIN_TEST} test units)'})
                        partial(store)
            todo=[s for s in mine if feasible[s['step']]]
            if not todo:
                store.put(done_key,{'feasible':feasible,'stop':True}); break
            missing=[s for s in todo if store.get(row_key(s,order)) is None]
            vlmc=d.fit_vlmc(sp['train']) if any(s['seq_learner']=='vlmc' for s in missing) else None
            for s in missing:
                train_ex=d.strip(ex_tr.get(s['step'],[]))
                test_ex=d.one_per_unit(ex_te.get(s['step'],[]),unit_of)
                r=d.interval(train_ex,test_ex,d.seq_predictor(s['seq_learner'],train_ex,vlmc),d.set_predictor(s['set_learner'],train_ex),a)
                store.put(row_key(s,order),{**s,'order':str(order),'alpha_per_bound':a,**r})
                partial(store)
                print(f"[SAVED] {log} {s['step']} order={order} n={r['n']} L={100*r['lower_end']:.2f} U={100*r['upper_end']:.2f} -> {r['decision']}",flush=True)
            store.put(done_key,{'feasible':feasible,'stop':False})
            del sp,ex_tr,ex_te,vlmc
        store.put('log_done/'+log,True)
    # Use the original ordering even if tasks finished in several invocations.
    rows=[]
    for log in files:
        for order in d.ORDERS:
            # Original file-order feasibility failures are listed before evaluated steps.
            rr=[store.get(row_key(s,order)) for s in steps if s['log']==log]
            rr=[r for r in rr if r is not None]
            rows.extend(sorted(rr,key=lambda r: not r['decision'].startswith('not analysed')))
    out=pd.DataFrame(rows) if rows else pd.DataFrame(columns=CONF_COLS)
    if out.empty:
        out['confirmed_decision']=pd.Series(dtype=str)
        summary=pd.DataFrame(columns=SUMMARY_COLS)
    else:
        done=out[out.decision.isin(['ruled out','supported','inconclusive'])]
        final=done.groupby(['log','step'],sort=False)['decision'].apply(lambda x:d.confirmed(list(x))).rename('confirmed_decision').reset_index()
        out=out.merge(final,on=['log','step'],how='left')
        out['confirmed_decision']=out.confirmed_decision.fillna(out.decision)
        ss=[]
        for (log,step),g in out.groupby(['log','step'],sort=False):
            recs=g.to_dict('records')
            ss.append({'log':log,'step':step,'family':recs[0]['family'],'confirmed_decision':recs[0]['confirmed_decision'],
              'adds_value_new_cases':d.added_value(recs,'new_cases_simple_decision') if 'new_cases_simple_decision' in g else False,
              'adds_value_fixed_cohort':d.added_value(recs,'fixed_cohort_simple_decision') if 'fixed_cohort_simple_decision' in g else False})
        summary=pd.DataFrame(ss,columns=SUMMARY_COLS)
    if set(zip(summary.log,summary.step)) != {(s['log'],s['step']) for s in steps}:
        raise RuntimeError('Not all selected steps have a final status')
    csv_out(store.out/'confirmation.csv',out); csv_out(store.out/'confirmation_summary.csv',summary)
    partial(store)
    return out,summary


def fingerprint(events):
    plan_hash=d.check_plan(str(events),d.LOGS)
    local={}
    for line in (ROOT/'LOCAL_FILES.sha256').read_text(encoding='utf-8').splitlines():
        h,name=line.split('  ',1)
        if d.sha(ROOT/name)!=h: raise RuntimeError(f'Local file hash mismatch: {name}')
        local[name]=h
    return {'registered':False,'original_plan_sha256':plan_hash,'local_files_sha256':local,
      'environment':{'python':platform.python_version(),'implementation':platform.python_implementation(),
      'platform':platform.system(),'machine':platform.machine(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__}}


def make_review_zip(out):
    dest=out/'SEND_TO_REVIEW.zip'; tmp=out/'SEND_TO_REVIEW.zip.tmp'
    files=[p for p in sorted(out.iterdir()) if p.is_file() and p.suffix in ('.csv','.json','.md','.sha256') and '_partial' not in p.name and p.name!='RESULT_FILES.sha256']
    atomic_text(out/'RESULT_FILES.sha256',''.join(f'{d.sha(p)}  {p.name}\n' for p in files))
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[out/'RESULT_FILES.sha256']:
            z.write(p,p.name)
        for name in ('LOCAL_PROTOCOL.md','LOCAL_FILES.sha256','SUBMISSION_DECISION_RULE.md',d.PLAN,d.PLAN+'.sha256'):
            z.write(ROOT/name,'protocol/'+name)
    os.replace(tmp,dest)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true',help='check hashes only; no step-level outcomes')
    args=parser.parse_args()
    if os.name=='nt' and not sys.flags.utf8_mode:
        raise SystemExit('Use python -X utf8 run_local_validation.py on Windows.')
    os.chdir(ROOT)
    events=ROOT.parent/'stageD_events'
    identity=fingerprint(events)
    print('Frozen code, protocol, data and assignment verified.',flush=True)
    if args.verify_only: return
    out=ROOT/'results'/'local_validation'
    with Store(out,identity) as store:
        atomic_text(out/'RUN_METADATA.json',json.dumps({'identity':identity,'started':store.get('started'),
                  'interpretation':'unregistered held-out validation; not prospectively registered'},indent=2)+'\n')
        try:
            steps=screen_all(store,str(events),d.LOGS,d.ASSIGNMENT,identity['original_plan_sha256'])
            confirmation,summary=confirm_all(store,str(events),d.LOGS,d.ASSIGNMENT,steps)
            write_evidence(out,ROOT/'results',confirmation,summary)
            store.put('completed',{'utc':now()}) if store.get('completed') is None else None
            store.status('complete',selected_steps=len(steps), completed_utc=store.get('completed')['utc'])
            make_review_zip(out)
            print(f'COMPLETE. Review: {out / "REVIEW_SUMMARY.md"}\nSend: {out / "SEND_TO_REVIEW.zip"}',flush=True)
        except BaseException as e:
            store.status('interrupted_or_error',error=f'{type(e).__name__}: {e}')
            raise

if __name__=='__main__': main()
