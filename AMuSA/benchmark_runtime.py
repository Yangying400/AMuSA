#!/usr/bin/env python3
"""Benchmark the existing AMuSA run_pipeline without modifying its source."""
import argparse
import importlib
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import psutil


def cpu_name():
    if platform.system() == 'Linux':
        try:
            for line in Path('/proc/cpuinfo').read_text().splitlines():
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
        except OSError:
            pass
    if platform.system() == 'Windows':
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def load_pipeline(args):
    if args.pipeline_file:
        path = Path(args.pipeline_file).expanduser().resolve()
        sys.path.insert(0, str(path.parent))
        sys.path.insert(0, str(path.parent.parent))
        spec = importlib.util.spec_from_file_location('_amusa_benchmark_target', str(path))
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(args.pipeline_module)
    return module.run_pipeline


def sync_cuda_if_initialized():
    # Do not initialize CUDA just to benchmark a CPU run.
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.synchronize()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--pipeline_module', default='AMuSA.pipeline')
    source.add_argument('--pipeline_file', help='Path to the original Python file defining run_pipeline')
    p.add_argument('--type', dest='model_type', choices=['SBS', 'DBS', 'ID'], required=True)
    p.add_argument('--mutation_file', required=True)
    p.add_argument('--signature_file', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--base_model_dir', default=None)
    p.add_argument('--cosine_threshold', type=float, default=0.95)
    p.add_argument('--probability_threshold', type=float, default=0.05)
    p.add_argument('--min_contribution', type=float, default=0.05)
    p.add_argument('--min_improvement', type=float, default=None)
    p.add_argument('--max_active_signatures', type=int, default=7)
    args = p.parse_args()
    pipeline = load_pipeline(args)
    kwargs = vars(args).copy()
    kwargs.pop('pipeline_module')
    kwargs.pop('pipeline_file')
    # Hardware inspection and input counting are outside the measured interval.
    start_utc = datetime.now(timezone.utc).isoformat()
    sync_cuda_if_initialized()
    start = time.perf_counter()
    result = pipeline(**kwargs)
    sync_cuda_if_initialized()
    elapsed = time.perf_counter() - start

    catalog = pd.read_csv(Path(args.mutation_file).expanduser(), index_col=0)
    n_samples = result['replaced_predictions'].shape[1]
    n_contexts = {'SBS': 96, 'DBS': 78, 'ID': 83}[args.model_type]
    if catalog.shape not in ((n_contexts, n_samples), (n_samples, n_contexts)):
        raise ValueError('Input dimensions do not match the expected context and output sample counts: {}'.format(catalog.shape))
    counts = catalog.apply(pd.to_numeric, errors='raise').values
    import numpy as np
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
        raise ValueError('Mutation catalogue must contain finite nonnegative integer counts.')
    torch = sys.modules.get('torch')
    cuda_available = torch.cuda.is_available() if torch is not None else None
    cuda_initialized = torch.cuda.is_initialized() if torch is not None else None
    try:
        affinity = len(psutil.Process().cpu_affinity())
    except (AttributeError, NotImplementedError, psutil.Error):
        affinity = None
    os_release = None
    if Path('/etc/os-release').exists():
        os_release = Path('/etc/os-release').read_text().strip()
    record = {
        'started_utc': start_utc,
        'operating_system': platform.platform(),
        'os_release': os_release,
        'cpu_model': cpu_name(),
        'physical_cpu_cores': psutil.cpu_count(logical=False),
        'logical_cpu_cores': psutil.cpu_count(logical=True),
        'process_cpu_affinity_count': affinity,
        'system_ram_GiB': round(psutil.virtual_memory().total / 1024**3, 2),
        'python_version': platform.python_version(),
        'torch_version': str(torch.__version__) if torch is not None else None,
        'torch_cpu_threads': torch.get_num_threads() if torch is not None else None,
        'cuda_available': cuda_available,
        'cuda_initialized': cuda_initialized,
        'visible_gpu_models': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda_available else [],
        'number_of_samples': n_samples,
        'number_of_mutation_contexts': n_contexts,
        'total_mutations': int(counts.sum()),
        'low_cosine_samples': len(result['low_cosine_samples']),
        'improved_samples': len(result['improved_samples']),
        'runtime_seconds': round(elapsed, 3),
        'runtime_minutes': round(elapsed / 60, 4),
        'timing_scope': 'run_pipeline call, including final output writes; excludes wrapper imports, hardware inspection and model training',
        'pipeline_parameters': kwargs,
    }
    output = Path(args.output_dir).expanduser() / 'results' / args.model_type
    output.mkdir(parents=True, exist_ok=True)
    report = output / (args.model_type + '_runtime_benchmark.json')
    report.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\n========== Runtime benchmark ==========')
    print(json.dumps(record, indent=2, ensure_ascii=False))
    print('Benchmark saved to:', report)


if __name__ == '__main__':
    main()
