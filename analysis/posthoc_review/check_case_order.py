"""Read the published archive and reproduce the post hoc case-relative tie check."""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path, help='Root of the paper repository')
    parser.add_argument('--events', required=True, type=Path, help='Converted Stage D events folder')
    parser.add_argument('--out', required=True, type=Path, help='Folder for review outputs')
    args = parser.parse_args()
    analysis = args.repo.resolve() / 'analysis'
    events, out = args.events.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(analysis))
    os.chdir(analysis)
    import run_stageD_v5 as d
    from run_all_steps_heldout import family_of
    from run_revoke_example import previous_activity
    from pred_limit.benchmark import all_point_examples, r_set

    d.check_plan(str(events), d.LOGS)
    frozen_steps = d.read_plan_b('results/local_validation/FROZEN_SELECTION.md')
    archived = pd.read_csv('results/exploratory_all_steps_heldout_per_step.csv')
    family_size = len(archived)
    eta = d.ALPHA / (5 * len(d.ORDERS) * family_size)
    selected_eta = d.per_bound_level(len(frozen_steps))
    heldout_steps = {(s['log'], s['step']): s for s in frozen_steps}
    rows, selected, mixture = [], [], {}
    family = set()
    for log in ('BPI13i', 'BPI18', 'RTFM'):
        units = d.unit_map(log, str(events))
        frame, _, _ = d.load(log, str(events), d.LOGS, units, d.load_roles(d.ASSIGNMENT, log))
        if frame.empty:
            continue
        # Consecutive rank in source order among this case's retained events.
        frame = frame.sort_values(['case', 'file_order'], kind='stable').copy()
        frame['file_order'] = frame.groupby('case', sort=False).cumcount()
        steps = family_of(log, d.prepare(frame, 'file', units))
        family.update((log, step) for step in steps)
        feasible = set()
        for order in d.ORDERS:
            split = d.prepare(frame, order, units)
            if split['infeasible']:
                continue
            train_all = all_point_examples(split['train'])
            test_all = all_point_examples(split['test'])
            for step in sorted(steps):
                test = d.one_per_unit(test_all.get(step, []), units)
                if order == 'file' and len(test) >= d.MIN_TEST:
                    feasible.add(step)
                if step not in feasible:
                    continue
                train = d.strip(train_all[step])
                seq = d.seq_predictor('prefix_majority', train, None)
                red = d.set_predictor('set_cur_len', train)
                result = d.interval(train, test, seq, red, eta)
                rows.append(dict(log=log, step=step, order=order, **result))
                if (log, step) in heldout_steps:
                    plan = heldout_steps[(log, step)]
                    if (plan['seq_learner'], plan['set_learner']) != ('prefix_majority', 'set_cur_len'):
                        raise ValueError('Selected learners differ from the audited release')
                    selected.append(dict(log=log, step=step, order=order, **d.interval(train, test, seq, red, selected_eta)))
                    if order == 'file':
                        states = defaultdict(Counter)
                        full = Counter()
                        for _, prefix, _ in test:
                            states[r_set(prefix)][previous_activity(prefix)] += 1
                            full[prefix] += 1
                        mixed = [v for v in states.values() if v['decide_complete'] and v['finish editing_complete']]
                        mixture = {'reduced_states': len(states), 'states_with_both_predecessors': len(mixed),
                                   'applicants_in_these_states': sum(sum(v.values()) for v in mixed),
                                   'distinct_prefixes': len(full), 'prefixes_observed_once': sum(n == 1 for n in full.values())}
    if family != set(zip(archived.log, archived.step)):
        raise ValueError('Development-defined family differs from archive')
    per_order = pd.DataFrame(rows)
    per_order.to_csv(out / 'case_relative_per_order.csv', index=False)
    pd.DataFrame(selected).to_csv(out / 'case_relative_selected_step.csv', index=False)
    counts = []
    orig = archived.set_index(['log', 'step'])
    for (log, step), group in per_order.groupby(['log','step']):
        simple = group[['ceiling_only','recon_ub']].min(axis=1)
        counts.append({'log':log, 'step':step, 'archived_decision':orig.loc[(log,step),'confirmed_decision'],
                       'case_relative_decision':d.confirmed(group.decision.tolist()),
                       'max_U_points':100*group.upper_end.max(), 'max_R_points':100*group.recon_ub.max(),
                       'simple_population_rule_out':bool(simple.max() < d.MARGIN)})
    pd.DataFrame(counts).to_csv(out / 'case_relative_by_step.csv', index=False)
    (out / 'prev_activity_mixed_states.json').write_text(json.dumps(mixture, indent=2)+'\n')
    print('Wrote aggregate results for', len(counts), 'steps and', len(selected), 'selected-step orderings')


if __name__ == '__main__':
    main()
