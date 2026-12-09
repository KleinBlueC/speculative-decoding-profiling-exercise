from __future__ import annotations
import csv, json, statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
GRAPH = REPO / 'output/cudagraph'
CONTROL = GRAPH / 'control_compile_eager'
ANALYSIS = GRAPH / 'analysis'
ANALYSIS.mkdir(parents=True, exist_ok=True)
CASES = [
    'instructcoder_b2_pair1_ar_k0_warm3',
    'instructcoder_b2_pair1_eagle3_k2_warm3',
    'instructcoder_b8_ar_k0_warm3',
    'instructcoder_b8_eagle3_k8_warm3',
]

def read_json(path: Path):
    return json.loads(path.read_text())

def output_summary(doc):
    results = doc['results']
    tokens = sum(int(x['completion_tokens']) for x in results)
    token_map = {x['source_id']: x['token_ids'] for x in results}
    return tokens, token_map

def phase_summary(root: Path, case_id: str, repeat: int):
    batch = 2 if '_b2_' in case_id else 8
    method = 'ar' if '_ar_' in case_id else 'eagle3'
    k = 0 if method == 'ar' else (2 if batch == 2 else 8)
    prefix = f'{method}_k{k}'
    case_root = root / 'L1_scheduler_step/runs/instructcoder' / f'b{batch}' / case_id
    result = read_json(case_root / f'{prefix}_offline_b{batch}_r{repeat}.json')
    timings = read_json(case_root / f'{prefix}_step_timings_b{batch}_r{repeat}.json')
    totals = {name: 0.0 for name in ('target_verification','drafting','sampling','rejection_sampling')}
    for step in timings['steps']:
        for name, values in step.get('phase_ms', {}).items():
            if name in totals:
                totals[name] += sum(map(float, values))
    totals['system_overhead'] = sum(float(s.get('system_overhead_ms',0)) for s in timings['steps'])
    proposed = accepted = 0
    if method == 'eagle3':
        spec = read_json(case_root / f'{prefix}_spec_metrics_b{batch}_r{repeat}.json')
        for step in spec:
            for req in step.get('requests', []):
                proposed += int(req.get('proposed_draft_tokens',0))
                accepted += int(req.get('accepted_prefix_tokens',0))
    tokens, token_map = output_summary(result)
    return {'elapsed_s':float(result['elapsed_s']), 'tokens':tokens,
            'steps':len(timings['steps']), 'phases':totals,
            'acceptance': accepted/proposed if proposed else None,
            'proposed':proposed,'accepted':accepted,'token_map':token_map,
            'runtime':result['runtime_config']}

def main():
    l0_rows=[]
    for case_id in CASES:
        for rep in range(1,6):
            graph_path = GRAPH/'L0_warm3'/case_id / f"{'ar_k0' if '_ar_' in case_id else ('eagle3_k2' if '_b2_' in case_id else 'eagle3_k8')}_offline_b{2 if '_b2_' in case_id else 8}_r{rep}.json"
            ctrl_path = CONTROL/'L0_matched'/case_id / graph_path.name
            g,c=read_json(graph_path),read_json(ctrl_path)
            gt,gmap=output_summary(g); ct,cmap=output_summary(c)
            if (g['selected_source_ids'] != c['selected_source_ids'] or gmap != cmap or gt != ct):
                raise RuntimeError(f'Output mismatch in L0 pair {case_id} repeat {rep}')
            if g['runtime_config']['cudagraph_mode'] != 'PIECEWISE' or c['runtime_config']['cudagraph_mode'] != 'NONE':
                raise RuntimeError(f'Unexpected graph mode in {case_id} repeat {rep}')
            l0_rows.append({'case_id':case_id,'B':g['concurrency'],'method':g['method'],'K':g['k'],'repeat':rep,
                'tokens':gt,'graph_wall_s':g['elapsed_s'],'no_graph_compiled_wall_s':c['elapsed_s'],
                'graph_tokens_s':gt/g['elapsed_s'],'no_graph_compiled_tokens_s':ct/c['elapsed_s'],
                'graph_over_control_speed_ratio':c['elapsed_s']/g['elapsed_s'],
                'outputs_token_ids_match':True,'warmup_tokens_graph':g['warmup_tokens'],
                'warmup_repeats_graph':g['warmup_repeats'],'compile_backend_graph':g['runtime_config']['compile_backend_override'],
                'compile_backend_control':c['runtime_config']['compile_backend_override']})
    with (ANALYSIS/'L0_graph_vs_compiled_no_graph.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=l0_rows[0].keys());w.writeheader();w.writerows(l0_rows)
    summary=[]
    for case_id in CASES:
        rows=[r for r in l0_rows if r['case_id']==case_id]
        summary.append({'case_id':case_id,'B':rows[0]['B'],'method':rows[0]['method'],'K':rows[0]['K'],'repeats':len(rows),
            'graph_wall_mean_s':statistics.mean(r['graph_wall_s'] for r in rows),
            'control_wall_mean_s':statistics.mean(r['no_graph_compiled_wall_s'] for r in rows),
            'graph_throughput_mean_tok_s':statistics.mean(r['graph_tokens_s'] for r in rows),
            'control_throughput_mean_tok_s':statistics.mean(r['no_graph_compiled_tokens_s'] for r in rows),
            'graph_over_control_mean_speed_ratio':statistics.mean(r['graph_over_control_speed_ratio'] for r in rows),
            'all_output_token_ids_match':all(r['outputs_token_ids_match'] for r in rows)})
    with (ANALYSIS/'L0_graph_vs_compiled_no_graph_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)

    l1_rows=[]
    for case_id in CASES:
        for rep in range(1,4):
            g=phase_summary(GRAPH/'L1',case_id,rep)
            c=phase_summary(CONTROL,case_id,rep)
            if g['tokens'] != c['tokens'] or g['token_map'] != c['token_map']:
                raise RuntimeError(f'Output mismatch in L1 pair {case_id} repeat {rep}')
            row={'case_id':case_id,'B':2 if '_b2_' in case_id else 8,'method':'ar' if '_ar_' in case_id else 'eagle3',
                 'K':0 if '_ar_' in case_id else (2 if '_b2_' in case_id else 8),'repeat':rep,'output_tokens':g['tokens'],
                 'graph_wall_s':g['elapsed_s'],'control_wall_s':c['elapsed_s'],
                 'graph_scheduler_steps':g['steps'],'control_scheduler_steps':c['steps'],
                 'graph_acceptance':g['acceptance'],'control_acceptance':c['acceptance'],
                 'outputs_token_ids_match':True}
            for phase in ('target_verification','drafting','sampling','rejection_sampling','system_overhead'):
                row[f'graph_{phase}_ms']=g['phases'][phase]
                row[f'control_{phase}_ms']=c['phases'][phase]
            l1_rows.append(row)
    with (ANALYSIS/'L1_graph_vs_compiled_no_graph.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=l1_rows[0].keys());w.writeheader();w.writerows(l1_rows)
    for case_id in CASES:
        rows=[r for r in l1_rows if r['case_id']==case_id]
        print(case_id,'L0 graph/control throughput',round(next(x['graph_throughput_mean_tok_s'] for x in summary if x['case_id']==case_id),2),round(next(x['control_throughput_mean_tok_s'] for x in summary if x['case_id']==case_id),2),'L1 wall',round(statistics.mean(r['graph_wall_s'] for r in rows),3),round(statistics.mean(r['control_wall_s'] for r in rows),3),'target/draft graph',round(statistics.mean(r['graph_target_verification_ms'] for r in rows),1),round(statistics.mean(r['graph_drafting_ms'] for r in rows),1),'control',round(statistics.mean(r['control_target_verification_ms'] for r in rows),1),round(statistics.mean(r['control_drafting_ms'] for r in rows),1),'accept',rows[0]['graph_acceptance'],rows[0]['control_acceptance'])
    print('L0/L1 graph-control outputs verified identical by prompt token IDs.')

if __name__=='__main__': main()
