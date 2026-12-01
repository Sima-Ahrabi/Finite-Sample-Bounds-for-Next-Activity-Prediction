"""Descriptive diagnostics only. No new tests, selection, model fitting or data access."""
from pathlib import Path
import json
import os
import pandas as pd
import numpy as np

MARGIN=0.05


def write(path,text):
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def csv(path,frame):
    write(path,frame.to_csv(index=False,lineterminator='\n'))


def per_order(conf):
    cols=['log','step','family','order','n','decision','confirmed_decision','alpha_per_bound']
    out=conf.reindex(columns=cols).copy()
    n=pd.to_numeric(conf.get('n',pd.Series(index=conf.index,dtype=float)),errors='coerce').replace(0,np.nan)
    for key in ['oracle_seq_correct','oracle_set_correct','seq_rule_correct','set_rule_correct','recon_errors','history_mismatches']:
        v=conf.get(key,pd.Series(index=conf.index,dtype=float))
        out[key]=v
        out[key+'_pct']=100*v/n
    for key in ['lower_end','upper_end','upper_end_interval_only','ceiling_only','recon_ub','history_only','fitted_gap']:
        out[key+'_pp']=100*conf.get(key,pd.Series(index=conf.index,dtype=float))
    # This identity isolates the oracle's contribution relative to the ceiling.
    out['oracle_bound_headroom_pp']=out.ceiling_only_pp-out.upper_end_interval_only_pp
    out['interval_width_pp']=out.upper_end_pp-out.lower_end_pp
    out['raw_oracle_headroom_pp']=100-out.oracle_seq_correct_pct
    valid=out.decision.isin(['supported','ruled out','inconclusive'])
    for col,name in [('ceiling_only_pp','U0'),('recon_ub_pp','R'),('history_only_pp','H'),('upper_end_interval_only_pp','interval_only')]:
        out[name+'_rules_out']=pd.Series(pd.NA,index=out.index,dtype='boolean')
        out.loc[valid,name+'_rules_out']=out.loc[valid,col]<100*MARGIN
    out['population_upper_pp']=out.upper_end_pp
    out['fixed_cohort_upper_including_H_pp']=out[['upper_end_pp','history_only_pp']].min(axis=1,skipna=False)
    return out


def per_step(summary,orders):
    out=summary.copy()
    flags=['all_three_evaluated','U0_all_three','R_all_three','H_all_three','min_U0_R_all_three','min_U0_R_H_all_three',
           'R_adds_over_U0_all_orders','interval_adds_over_population_baselines','fixed_cohort_added_value']
    for f in flags: out[f]=pd.Series(pd.NA,index=out.index,dtype='boolean')
    for f in ['min_n','max_n','min_L_pp','max_U_pp','max_R_pp','max_U0_pp','max_H_pp','min_oracle_seq_pct','max_oracle_seq_pct','min_fitted_gap_pp','max_fitted_gap_pp']:
        out[f]=np.nan
    for i,r in out.iterrows():
        g=orders[(orders.log==r.log)&(orders.step==r.step)]
        g=g[g.decision.isin(['supported','ruled out','inconclusive'])]
        all3=len(g)==3 and set(g.order.astype(str))=={'file','1','2'}
        out.loc[i,'all_three_evaluated']=all3
        if len(g):
            for k,c,agg in [('min_n','n','min'),('max_n','n','max'),('min_L_pp','lower_end_pp','min'),('max_U_pp','upper_end_pp','max'),
                  ('max_R_pp','recon_ub_pp','max'),('max_U0_pp','ceiling_only_pp','max'),('max_H_pp','history_only_pp','max'),
                  ('min_oracle_seq_pct','oracle_seq_correct_pct','min'),('max_oracle_seq_pct','oracle_seq_correct_pct','max'),
                  ('min_fitted_gap_pp','fitted_gap_pp','min'),('max_fitted_gap_pp','fitted_gap_pp','max')]:
                out.loc[i,k]=getattr(g[c],agg)()
        if all3:
            u0,r0,h=g.U0_rules_out,g.R_rules_out,g.H_rules_out
            out.loc[i,'U0_all_three']=bool(u0.all())
            out.loc[i,'R_all_three']=bool(r0.all())
            out.loc[i,'H_all_three']=bool(h.all())
            out.loc[i,'min_U0_R_all_three']=bool((u0|r0).all())
            out.loc[i,'min_U0_R_H_all_three']=bool((u0|r0|h).all())
            out.loc[i,'R_adds_over_U0_all_orders']=bool(r0.all() and not u0.all())
            out.loc[i,'interval_adds_over_population_baselines']=bool(r.adds_value_new_cases)
            out.loc[i,'fixed_cohort_added_value']=bool(r.adds_value_fixed_cohort)
    return out


def simulation_evidence(results):
    s=pd.read_csv(results/'sim_final_runs.csv')
    w=pd.read_csv(results/'exploratory_naive_wald_comparison_runs.csv')
    keys=['process','n_cases','rep','t']
    m=s.merge(w,on=keys,validate='one_to_one',suffixes=('','_wald'))
    if len(m)!=len(s) or len(m)!=len(w) or not np.allclose(m.true_gain,m.true_gain_wald) or not np.allclose(m.lower_end,m.planned_lo) or not np.allclose(m.upper_end,m.planned_hi):
        raise RuntimeError('Archived simulation and Wald rows do not match')
    rows=[]
    groups=[('all',m),('zero_true_gain',m[m.true_gain==0]),('positive_true_gain',m[m.true_gain>0])]
    groups += [(f'{p}/t={t}/n={n}',g) for (p,t,n),g in m.groupby(['process','t','n_cases'])]
    for group,g in groups:
        for method,lo,hi in [('proposed','lower_end','upper_end'),('naive_paired_Wald','naive_wald_paired_lo','naive_wald_paired_hi'),('naive_pooled_cross_fitted_Wald','naive_wald_pooled_cf_lo','naive_wald_pooled_cf_hi')]:
            low,high,truth=g[lo],g[hi],g.true_gain
            rules=high<MARGIN; support=low>MARGIN
            rows.append({'group':group,'method':method,'intervals':len(g),'covers_optimal_gain':int(((low<=truth)&(truth<=high)).sum()),
                         'wrong_vs_optimal_gain':int(((rules&(truth>=MARGIN))|(support&(truth<=MARGIN))).sum()),
                         'rule_out':int(rules.sum()),'support':int(support.sum()),'inconclusive':int((~(rules|support)).sum()),
                         'mean_width_pp':100*(high-low).mean(),'median_width_pp':100*(high-low).median()})
    # Simple bound ablation; archived simulation only, not a new experiment.
    ab=[]
    for group,g in groups:
        u0=g.ceiling_only<MARGIN; r=g.recon_ub<MARGIN; u=g.upper_end<MARGIN
        ab.append({'group':group,'intervals':len(g),'U0_rule_out':int(u0.sum()),'R_rule_out':int(r.sum()),
            'min_U0_R_rule_out':int((u0|r).sum()),'proposed_rule_out':int(u.sum()),'extra_rule_out_over_U0_R':int((u&~(u0|r)).sum()),
            'R_rule_out_not_U0':int((r&~u0).sum()),'proposed_support':int((g.lower_end>MARGIN).sum())})
    return pd.DataFrame(rows),pd.DataFrame(ab)


def write_evidence(out,results,conf,summary):
    orders=per_order(conf); steps=per_step(summary,orders)
    csv(out/'defence_per_order.csv',orders); csv(out/'defence_per_step.csv',steps)
    sim,ab=simulation_evidence(results)
    csv(out/'archived_simulation_evidence.csv',sim); csv(out/'archived_simulation_ablation.csv',ab)
    primary=pd.read_csv(results/'primary_counts.csv')
    primary['oracle_sequence_accuracy_pct']=100*primary.oracle_sequence_correct/primary.n
    primary['oracle_set_accuracy_pct']=100*primary.oracle_set_correct/primary.n
    primary['sequence_accuracy_pct']=100*primary.sequence_rule_correct/primary.n
    primary['set_accuracy_pct']=100*primary.set_rule_correct/primary.n
    primary['reconstruction_error_pct']=100*primary.reconstruction_errors_frozen_map/primary.n
    csv(out/'archived_primary_diagnostics.csv',primary)
    infos=json.loads((out/'screening_info.json').read_text(encoding='utf-8'))
    screening=pd.read_csv(out/'screening.csv',keep_default_na=False)
    flow=[]
    for i in infos:
        log=i['log']; g=screening[screening.log==log]
        sel=g[g.selected!='']; done=steps[steps.log==log]
        flow.append({**i,'eligible_screening_candidates':len(g),'family_G_candidates':int((g.family_G==True).sum()),
                     'family_R_candidates':int((g.family_R==True).sum()),'selected_steps':len(sel),
                     'confirmed_decisions':int(done.confirmed_decision.isin(['supported (confirmed)','ruled out (confirmed)']).sum()),
                     'selection_status':('log infeasible' if i.get('infeasible') else 'selected' if len(sel) else 'no step selected')})
    csv(out/'dataset_flow.csv',pd.DataFrame(flow))
    added=int(steps.adds_value_new_cases.sum()); rec=int(steps.R_adds_over_U0_all_orders.fillna(False).sum())
    supported=int((steps.confirmed_decision=='supported (confirmed)').sum()); ruled=int((steps.confirmed_decision=='ruled out (confirmed)').sum())
    msg=['# Local held-out validation — review summary','',
         '**Unregistered analysis.** Fixed design and saved assignment; development-only selection; independent test partition under the assumptions. No public preregistration is claimed.',
         '',f'- Logs listed: {len(infos)}; selected steps: {len(steps)}; recorded step/order rows: {len(orders)}.',
         f'- Confirmed supported gains: {supported}; confirmed rule-outs: {ruled}; other selected steps: {len(steps)-supported-ruled}.',
         f'- Added-value steps beyond applicable population baselines: {added}.',
         f'- Reconstruction R rules out under all three orders while U0 fails in at least one: {rec}.','']
    if added: msg+=['**Editorial policy:** strong interval-added-value evidence; consider Process Science.']
    elif rec: msg+=['**Editorial policy:** reconstruction-focused contribution; the original interval-added-value criterion was not met. Consider Process Science with this qualification.']
    elif supported+ruled: msg+=['**Editorial policy:** limited added value; consider a modest journal submission or a conference/workshop.']
    else: msg+=['**Editorial policy:** no confirmed decision; consider a shorter manuscript. Do not start another experimental stage just to obtain a positive result.']
    msg+=['','## How to interpret the tables','',
          '- `confirmation_summary.csv` uses the original three-order agreement and added-value rules. `defence_per_step.csv` makes baseline comparisons explicit.',
          '- `defence_per_order.csv` reports integer counts, accuracy percentages, and bound endpoints in percentage points. A negative fitted gap is possible; it is not the optimal gain.',
          '- H is deterministic for the observed cohort, not a new-case population bound. `fixed_cohort_upper_including_H_pp` is descriptive for that separate target only.',
          '- The oracle headroom equals U0 minus the interval-only upper bound (before taking the minimum with R). Small headroom explains why the oracle may add little beyond U0.',
          '- All tie orders define potentially different targets; agreement is a robustness rule, not evidence that one order is true.',
          '- All population guarantees remain conditional on independent, common-population units and the specified eligibility rules. Random assignment does not establish those assumptions.',
          '- Archived simulation comparisons are exploratory and evaluate inclusion of the **optimal** gain. Naive Wald intervals target trained-rule differences, not the optimal gain; the pooled cross-fitted interval is heuristic. No claim about Williamson et al. is made.',
          '- The archived simulations and primary diagnostics are summaries of previous saved outputs, not new runs. They were not used to select any test steps here.','']
    write(out/'REVIEW_SUMMARY.md','\n'.join(msg)+'\n')
