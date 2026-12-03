"""Cached training initializers preserve experiment RNG and report actual work."""
import json

from libcity.data.traffic_cache import prepare_arrays
from libcity.utils.runtime_checkpoint import rng_state,restore_rng


def cached_preprocessing(context,data,*,namespace,fields,build):
    saved=rng_state()
    try:
        return prepare_arrays(data,build,context.tracker.logger,namespace=namespace,fields=fields)
    finally: restore_rng(saved)


def preprocessing_report(context,name,report,*,filename=None):
    context.bundle.split_summary[name]=report
    directory=context.directory/'training';directory.mkdir(parents=True,exist_ok=True)
    path=directory/(filename or name.replace('_','-')+'.json')
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return path
