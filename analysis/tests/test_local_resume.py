"""Synthetic interruption/parity tests; no new-log outcomes accessed."""
import pandas as pd
import pytest
import run_stageD_v5 as d
import run_local_validation as r
import local_evidence as e
import test_stageD_v5 as old


def test_store_durable_and_identity_and_lock(tmp_path):
    with r.Store(tmp_path,{'input':'a'}) as s:
        s.put('test/x',{'result':1})
        with pytest.raises(RuntimeError,match='Another analysis'):
            r.Store(tmp_path,{'input':'a'})
    with r.Store(tmp_path,{'input':'a'}) as s:
        assert s.get('test/x')=={'result':1}
        with pytest.raises(RuntimeError,match='overwrite'):
            s.put('test/x',{'result':2})
    with pytest.raises(RuntimeError,match='changed'):
        r.Store(tmp_path,{'input':'b'})


def test_screen_resume_matches_original(tmp_path,monkeypatch):
    old._synthetic_csv(tmp_path)
    assignment=old._syn_assignment(tmp_path,extra=[('SMALL','s0','test')])
    files={'SMALL':'absent','SYN':'syn'}
    monkeypatch.setattr(d,'UNIT_FILES',{'SYN':('syn_units.csv','applicant')})
    monkeypatch.setattr(d,'MIN_DEVFIT',20); monkeypatch.setattr(d,'MIN_DEVVAL',20); monkeypatch.setattr(d,'MIN_TEST',10)
    ref=tmp_path/'reference'; p=tmp_path/'B.md'
    d.screen(str(tmp_path),files,str(ref),str(p),'frozen',assignment)
    real=r.screen_one
    def interrupted(log,*args):
        if log=='SYN': raise KeyboardInterrupt()
        return real(log,*args)
    out=tmp_path/'resume'
    monkeypatch.setattr(r,'screen_one',interrupted)
    with r.Store(out,{'test':1}) as s:
        with pytest.raises(KeyboardInterrupt): r.screen_all(s,str(tmp_path),files,assignment,'frozen')
        assert s.get('screen/SMALL') is not None and s.get('screen/SYN') is None
    calls=[]
    def resumed(log,*args):
        calls.append(log); return real(log,*args)
    monkeypatch.setattr(r,'screen_one',resumed)
    with r.Store(out,{'test':1}) as s:
        steps=r.screen_all(s,str(tmp_path),files,assignment,'frozen')
        assert calls==['SYN'] and steps==d.read_plan_b(str(p))
        pd.testing.assert_frame_equal(pd.read_csv(ref/'screening.csv'),pd.read_csv(out/'screening.csv'))
    with r.Store(out,{'test':1}) as s:
        assert r.screen_all(s,str(tmp_path),files,assignment,'frozen')==steps
        assert calls==['SYN']


def test_confirmation_resume_matches_original(tmp_path,monkeypatch):
    old._synthetic_csv(tmp_path)
    assignment=old._syn_assignment(tmp_path)
    monkeypatch.setattr(d,'UNIT_FILES',{'SYN':('syn_units.csv','applicant')}); monkeypatch.setattr(d,'MIN_TEST',10)
    files={'SYN':'syn'}
    selected=pd.DataFrame([{'log':'SYN','selected':'G','step':'b_complete','seq_learner':'vlmc','set_learner':'set_cur_len','g_lower':.2,'g_upper':.3,'n_devval':250},
                           {'log':'SYN','selected':'R','step':'a_complete','seq_learner':'prefix_majority','set_learner':'length_only','g_lower':.01,'g_upper':.02,'n_devval':250}])
    p=tmp_path/'B.md'; p.write_text(d.write_plan_b(selected,[],'h'),encoding='utf-8'); (tmp_path/'B.md.sha256').write_text(d.sha(p)+'  B.md\n')
    steps=d.read_plan_b(str(p)); ref=tmp_path/'reference'
    d.confirm(str(tmp_path),files,str(ref),str(p),assignment)
    real=d.interval; calls=[]
    def interrupted(*args):
        calls.append(1)
        if len(calls)==2: raise KeyboardInterrupt()
        return real(*args)
    monkeypatch.setattr(d,'interval',interrupted)
    out=tmp_path/'resume'
    with r.Store(out,{'test':1}) as s:
        with pytest.raises(KeyboardInterrupt): r.confirm_all(s,str(tmp_path),files,assignment,steps)
        assert len(s.keys('test/'))==1
    calls2=[]
    def resumed(*args):
        calls2.append(1); return real(*args)
    monkeypatch.setattr(d,'interval',resumed)
    with r.Store(out,{'test':1}) as s:
        a,b=r.confirm_all(s,str(tmp_path),files,assignment,steps)
        assert len(calls2)==5 and len(s.keys('test/'))==6
    for name in ['confirmation.csv','confirmation_summary.csv']:
        x,y=pd.read_csv(ref/name),pd.read_csv(out/name)
        pd.testing.assert_frame_equal(x.sort_index(axis=1),y.sort_index(axis=1),check_dtype=False)
    with r.Store(out,{'test':1}) as s:
        r.confirm_all(s,str(tmp_path),files,assignment,steps)
        assert len(calls2)==5
    assert e.per_step(b,e.per_order(a)).all_three_evaluated.all()


def test_empty_and_infeasible_diagnostics(tmp_path,monkeypatch):
    with r.Store(tmp_path/'empty',{'test':1}) as s:
        conf,summary=r.confirm_all(s,str(tmp_path),{},'unused',[])
        assert e.per_step(summary,e.per_order(conf)).empty
    old._synthetic_csv(tmp_path)
    assignment=old._syn_assignment(tmp_path)
    monkeypatch.setattr(d,'UNIT_FILES',{'SYN':('syn_units.csv','applicant')}); monkeypatch.setattr(d,'MIN_TEST',10**6)
    step={'log':'SYN','family':'G','step':'b_complete','seq_learner':'vlmc','set_learner':'set_cur_len','n_devval':250}
    with r.Store(tmp_path/'infeasible',{'test':1}) as s:
        conf,summary=r.confirm_all(s,str(tmp_path),{'SYN':'syn'},assignment,[step])
        assert len(conf)==1 and conf.decision.iloc[0].startswith('not analysed')
        diag=e.per_step(summary,e.per_order(conf))
        assert not diag.all_three_evaluated.iloc[0] and pd.isna(diag.R_all_three.iloc[0])


def test_saved_simulation_evidence():
    sim,ab=e.simulation_evidence(r.ROOT/'results')
    total=sim[sim.group=='all'].set_index('method')
    assert total.loc['proposed','intervals']==1120
    assert total.loc['proposed','covers_optimal_gain']==1120
    assert total.loc['naive_paired_Wald','covers_optimal_gain']==667
    assert total.loc['naive_pooled_cross_fitted_Wald','covers_optimal_gain']==594
    assert ab.loc[ab.group=='all','intervals'].iloc[0]==1120


def test_reporting_empty_and_real_saved_dryrun(tmp_path):
    import json
    for name in ['empty','dry']:
        out=tmp_path/name; out.mkdir()
        (out/'screening_info.json').write_text(json.dumps([{'log':'BPI12dry','infeasible':None,'units_assigned_to_testing':1000}]))
        pd.DataFrame(columns=['log','selected','family_G','family_R']).to_csv(out/'screening.csv',index=False)
        if name=='empty':
            conf=pd.DataFrame(columns=r.CONF_COLS+['confirmed_decision'])
            summary=pd.DataFrame(columns=r.SUMMARY_COLS)
        else:
            # A constructed test row, not Stage D data.
            rows=[dict(log='BPI12dry',step='X',family='R',order=o,n=1000,decision='ruled out',confirmed_decision='ruled out (confirmed)',alpha_per_bound=.003,oracle_seq_correct=990,oracle_set_correct=980,seq_rule_correct=700,set_rule_correct=690,recon_errors=10,history_mismatches=5,lower_end=0,upper_end=.03,upper_end_interval_only=.34,recon_ub=.03,ceiling_only=.35,history_only=.005,fitted_gap=.01) for o in ['file','1','2']]
            conf=pd.DataFrame(rows)
            summary=pd.DataFrame([dict(log='BPI12dry',step='X',family='R',confirmed_decision='ruled out (confirmed)',adds_value_new_cases=False,adds_value_fixed_cohort=False)])
        e.write_evidence(out,r.ROOT/'results',conf,summary)
        assert (out/'REVIEW_SUMMARY.md').exists()
        assert len(pd.read_csv(out/'dataset_flow.csv'))==1
        if name=='dry': assert pd.read_csv(out/'defence_per_step.csv').R_adds_over_U0_all_orders.iloc[0]
