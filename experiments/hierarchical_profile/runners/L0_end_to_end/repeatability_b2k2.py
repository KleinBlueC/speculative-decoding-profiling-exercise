#!/usr/bin/env python3
import csv, json, os, pathlib, random, subprocess, time
root=pathlib.Path.home()/'AAASecond/codes/speculative_decoding_profiling'
hier=root/'experiments/hierarchical_profile'
source=root/'experiments/hierarchical_profile/results/L0_end_to_end/benchmark/eagle3/run_summary.csv'
out=hier/'results/repeatability/instructcoder_b2k2_warm3_20261208'
out.mkdir(parents=True,exist_ok=True)
rows=[r for r in csv.DictReader(source.open()) if r['dataset']=='instructcoder' and r['concurrency']=='2' and (r['method']=='AR' or r['method']=='EAGLE3 k2')]
by_repeat={}
for r in rows: by_repeat.setdefault(int(r['repeat']),{})[r['method']]=r['source_ids'].split(';')
assert len(by_repeat)==5 and all(set(x)=={'AR','EAGLE3 k2'} for x in by_repeat.values())
image='kleinbluecqh/profile-vllm-sd@sha256:9648c1dea715b60e7f4c37c6de64c7ce1fe7e34dbacd84fc6d5bec561e4a7cdf'
model='/home/feelcoder/huggingface/models/Qwen--Qwen3-8B-AWQ'
drafter='/home/feelcoder/huggingface/models/AngelSlim--Qwen3-8B_eagle3'
trace=hier/'inputs/prompt_traces/instructcoder_30.jsonl'
runner='/experiments/profiling_core/runtime/run_cell.py'
records=[]
order=[]
for pair in range(1,6):
 for rep in range(1,4):
  methods=['ar','eagle3'] if (pair+rep)%2 else ['eagle3','ar']
  order.extend((pair,rep,m) for m in methods)
for idx,(pair,rep,method) in enumerate(order,1):
 ids=by_repeat[pair]['AR']
 runid=f'p{pair}_rep{rep}_{method}'
 hostout=out/runid
 hostout.mkdir(exist_ok=True)
 artifacts=[hostout/f'{method}_k{2 if method=="eagle3" else 0}_offline_b2_r{mrep}.json' for mrep in range(1,4)]
 if all(a.is_file() for a in artifacts):
  run_rows=[]
  for mrep,artifact in enumerate(artifacts,1):
   d=json.loads(artifact.read_text())
   row={'run_id':runid,'pair_batch':pair,'independent_rep':rep,'measurement_repeat':mrep,'method':method,
        'prompt_ids':';'.join(ids),'container_wall_s':None,'exit_code':0,'gpu_before':'resumed_from_artifact','artifact_exists':True,
        'measured_wall_s':d['elapsed_s'],'output_tokens':sum(x['completion_tokens'] for x in d['results']),
        'input_tokens':sum(x['prompt_tokens'] for x in d['results']),'result_ids_match':d['selected_source_ids']==ids,
        'trace_sha256':d['trace_sha256'],'warmup_tokens':d['warmup_tokens'],'warmup_repeats':d.get('warmup_repeats',3),
        'per_request_wall_tokens':'|'.join(str(x['completion_tokens']) for x in d['results'])}
   run_rows.append(row); records.append(row)
  (out/'progress.json').write_text(json.dumps({'completed':idx,'total':len(order),'last':run_rows,'records':records},indent=2))
  print(f"REPEATABILITY {idx}/{len(order)} {runid} resumed={[round(x['measured_wall_s'],3) for x in run_rows]}",flush=True)
  continue
 telemetry=subprocess.run(['nvidia-smi','--query-gpu=temperature.gpu,utilization.gpu,memory.used,clocks.current.sm,pstate','--format=csv,noheader,nounits'],text=True,capture_output=True).stdout.strip()
 env={
 'PROFILE_CORE_ROOT':'/experiments/profiling_core','PROFILE_LEVEL':'L0','PROFILE_RUN_MODE':'benchmark',
 'PROFILE_CAPTURE_TOOL':'none','PROFILE_MODEL':'/models','PROFILE_CONCURRENCY':'2',
 'PROFILE_METHOD':method,'PROFILE_K':'2' if method=='eagle3' else '0',
 'PROFILE_SPEC_MODEL':'/drafter','PROFILE_TRACE':'/data/prompt_traces/instructcoder_30.jsonl',
 'PROFILE_OUT':f'/results/{runid}','PROFILE_PROMPT_IDS':','.join(ids),
 'PROFILE_MEASURED_REPEATS':'3','PROFILE_WARMUP_TOKENS':'48','PROFILE_WARMUP_REPEATS':'3','PROFILE_MAX_TRACE_SAMPLES':'30',
 'PROFILE_MAX_NUM_SEQS':'2','PROFILE_MAX_TOKENS':'48','PROFILE_MAX_LEN':'256',
 'PROFILE_MAX_BATCHED_TOKENS':'128','PROFILE_IGNORE_EOS':'1','PROFILE_ENABLE_THINKING':'0',
 'PROFILE_GPU_UTIL':'0.86','PROFILE_ENFORCE_EAGER':'1','PROFILE_RANDOM_SEED':'1729',
 'VLLM_ENABLE_V1_MULTIPROCESSING':'0','PROFILE_NVTX':'0','PROFILE_LAYERWISE_NVTX':'0',
 }
 cmd=['docker','run','--rm','--name',f'repeat-{runid}','--gpus','device=0','--ipc=host',
      '--mount',f'type=bind,source={model},target=/models,readonly',
      '--mount',f'type=bind,source={drafter},target=/drafter,readonly',
      '--mount',f'type=bind,source={hier/"inputs"},target=/data,readonly',
      '--mount',f'type=bind,source={root/"experiments"},target=/experiments,readonly',
      '--mount',f'type=bind,source={out},target=/results']
 for k,v in env.items():cmd.extend(['-e',f'{k}={v}'])
 cmd.extend(['--entrypoint','python3',image,runner])
 start=time.time()
 res=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 elapsed=time.time()-start
 (hostout/'container.log').write_text(res.stdout)
 artifacts=[hostout/f'{method}_k{2 if method=="eagle3" else 0}_offline_b2_r{mrep}.json' for mrep in range(1,4)]
 run_rows=[]
 for mrep,artifact in enumerate(artifacts,1):
  row={'run_id':runid,'pair_batch':pair,'independent_rep':rep,'measurement_repeat':mrep,
       'method':method,'prompt_ids':';'.join(ids),'container_wall_s':elapsed,
       'exit_code':res.returncode,'gpu_before':telemetry,'artifact_exists':artifact.is_file()}
  if artifact.is_file():
   d=json.loads(artifact.read_text())
   row.update({'measured_wall_s':d['elapsed_s'],'output_tokens':sum(x['completion_tokens'] for x in d['results']),
               'input_tokens':sum(x['prompt_tokens'] for x in d['results']),
               'result_ids_match':d['selected_source_ids']==ids,'trace_sha256':d['trace_sha256'],
               'warmup_tokens':d['warmup_tokens'],'warmup_repeats':d['warmup_repeats'],
               'per_request_wall_tokens':'|'.join(str(x['completion_tokens']) for x in d['results'])})
  run_rows.append(row); records.append(row)
 (out/'progress.json').write_text(json.dumps({'completed':len(order[:idx]),'total':len(order),'last':run_rows,'records':records},indent=2))
 print(f"REPEATABILITY {idx}/{len(order)} {runid} exit={res.returncode} measured={[round(x['measured_wall_s'],3) for x in run_rows if 'measured_wall_s' in x]} container={elapsed:.1f}s GPU={telemetry}",flush=True)
 if res.returncode or len(run_rows)!=3 or any(not x.get('result_ids_match') for x in run_rows):
  print(res.stdout[-3500:],flush=True)
with (out/'repeatability.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

