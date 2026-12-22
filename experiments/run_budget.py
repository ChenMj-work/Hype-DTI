"""Cluster training worker. Run through tools/train_clusters.py."""
import argparse,json,os,sys,time
from pathlib import Path
from budget_protocol import PROTOCOL,Boundary

HERE=Path(__file__).resolve().parent

def write(path,value):
 Path(path).write_text(json.dumps(value,indent=2))

def worker(options):
 import bio_runtime,run_historical as base
 root=options.root.resolve()
 manifest=json.loads((HERE/'split_manifests'/(options.dataset+'.json')).read_text())
 from budget_protocol import FILES,read_dataset
 actual=read_dataset(root,options.dataset)
 assert {n:[list(t) for t in actual[n]] for n in FILES}==manifest['files'],'Frozen split files changed'
 pre=json.loads((options.attempt/'preflight.json').read_text()); assert pre['success']
 if options.method=='full':
  original=base.patch_source
  base.patch_source=lambda source:bio_runtime.patch_full(source,original)
  pipeline,edits,source=base.load_pipeline()
  config=vars(pipeline.add_args(argparse.ArgumentParser()).parse_args([]))
  config.update(json.loads((HERE/'configs/original_full'/('{}'+ '_10shots_{}.json').format(manifest['family'],manifest['partition'])).read_text()))
 else:
  pipeline,edits,source=bio_runtime.baseline_pipeline(HERE)
  config=vars(pipeline.add_args(argparse.ArgumentParser()).parse_args([]))
 output=options.attempt
 (output/'models').mkdir(parents=True,exist_ok=False); (output/'pkls').mkdir()
 config.update(dataset=options.dataset,seed=options.seed,device=options.device,device_num=options.device,
  load_self_model=None,load_rel_model=None,load_tuned_rel_model=None,kge_psd_filename=None,self_psd_filename=None,
  historical_variant='full',historical_joint=False,historical_joint_pilot=False,historical_paired_joint=False,
  historical_numeric_guard=False,historical_relation_parity_only=False,historical_protocol=PROTOCOL,
  historical_root=str(root),historical_output=str(output),historical_models=str(output/'models'),historical_pkls=str(output/'pkls'),
  historical_environment=base.environment(options.device),bio_budget_protocol=True,bio_method=options.method)
 boundary=Boundary(root,manifest,output); bio_runtime.install(pipeline,boundary)
 write(output/'split_manifest.json',manifest); write(output/'resolved_config.json',config)
 write(output/'provenance.json',dict(protocol=PROTOCOL,method=options.method,training_seed=options.seed,
  source_sha256=base.source_hashes(),patches=edits,split_sha256=manifest['sha256'],config=config,
  immutable_input_hashes=pre['inputs_sha256'],esm_files_sha256=pre['esm_files_sha256'],
  evaluation='Strict validation-best complete S4 state for both methods; native S1-S3 retained states preserved',
  baseline_configuration='Identified original source defaults and native joint S4; exact old unlogged command not claimed'))
 (output/'patched_pipeline.py').write_text(source)
 os.chdir(str(root)); sys.argv=['bio_'+options.method,'--dataset',options.dataset,'--device',str(options.device)]
 print('[bio-run] method={} dataset={} seed={} device={}'.format(options.method,options.dataset,options.seed,options.device),flush=True)
 started=time.monotonic()
 pipeline.main(argparse.Namespace(**config),'bio_'+output.name)
 result=json.loads((output/'result.json').read_text())
 assert result['final_state_reload_max_probability_error']<=1e-6
 assert boundary.stage_order==['train_relation_pure','train_self','train_relation','train_projector'],boundary.stage_order
 write(output/'completed.json',dict(success=True,protocol=PROTOCOL,method=options.method,dataset=options.dataset,seed=options.seed,
  wall_seconds=time.monotonic()-started,split_sha256=manifest['sha256'],source_sha256=base.source_hashes()))
 print('[bio-complete] '+json.dumps(result['final_state_test']),flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--method", choices=["full", "mosedti"], required=True)
    parser.add_argument("--dataset", choices=["bio_cluster_20261204_ago_p"+str(i) for i in range(5)], required=True)
    parser.set_defaults(seed=0, device=0)
    os.environ.setdefault("DGLBACKEND", "pytorch")
    worker(parser.parse_args())
