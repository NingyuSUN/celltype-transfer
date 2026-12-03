"""Stage the code dataset and kernels for Kaggle and push them with the kaggle CLI.

Usage (credentials come from the user's own kaggle CLI configuration):
  python kaggle/push.py code              # create or version the private code dataset
  python kaggle/push.py kernel ct1        # push one kernel: ct1, ct2, ct2b, ct3
  python kaggle/push.py kernel ct2 --smoke 1
Everything is private. Raw data, models and outputs never enter the code archive.
"""
import argparse
import json
import os
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = Path(os.environ.get('KAGGLE_BUILD_ROOT', ROOT/'work/kaggle_build'))/ROOT.name
EXCLUDE = ('data/', 'work/', 'logs/', '.git/', '.venv/')
KERNELS = {
    'ct1': {'slug': 'ct-prepare', 'file': 'k1_prepare.py', 'language': 'python', 'gpu': False, 'sources': []},
    'ct2': {'slug': 'ct-scgpt', 'file': 'k2_scgpt.py', 'language': 'python', 'gpu': True, 'sources': ['ct-prepare']},
    'ct2b': {'slug': 'ct-refit', 'file': 'k2b_refit.py', 'language': 'python', 'gpu': False, 'sources': ['ct-prepare', 'ct-scgpt']},
    'ct3': {'slug': 'ct-evaluate', 'file': 'k3_evaluate.py', 'language': 'python', 'gpu': False, 'sources': ['ct-refit']},
}


def kaggle(*args):
    print('$ kaggle', *args, flush=True)
    return subprocess.run(['kaggle', *args], check=True, text=True, capture_output=True).stdout


def username():
    for line in kaggle('config', 'view').splitlines():
        if line.strip().startswith('- username:'):
            return line.split(':', 1)[1].strip()
    raise SystemExit('kaggle CLI has no configured username')


def tracked_files():
    listed = subprocess.run(['git', 'ls-files', '--cached'], cwd=ROOT,
                            check=True, text=True, capture_output=True).stdout.splitlines()
    return [p for p in listed if not p.startswith(EXCLUDE) and (ROOT/p).is_file()]


def push_code(user):
    target = BUILD/'code'
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target/'celltype-transfer-src.archive', 'w:gz') as tar:
        for path in tracked_files():
            tar.add(ROOT/path, arcname=path)
    meta = {'title': 'celltype-transfer-code', 'id': f'{user}/celltype-transfer-code', 'licenses': [{'name': 'other'}]}
    (target/'dataset-metadata.json').write_text(json.dumps(meta, indent=2))
    exists = 'celltype-transfer-code' in kaggle('datasets', 'list', '--mine', '--search', 'celltype-transfer-code')
    if exists:
        print(kaggle('datasets', 'version', '-p', str(target), '-m', 'code update', '-q', '-t'))
    else:
        print(kaggle('datasets', 'create', '-p', str(target), '-q', '-t'))


def render_kernel_source(name, smoke):
    spec = KERNELS[name]
    text = (ROOT/'kaggle'/spec['file']).read_text()
    if spec['file'] == 'k2_scgpt.py':
        marker = 'SMOKE_DEFAULT = None'
        if marker not in text:
            raise ValueError('expected SMOKE_DEFAULT = None marker in k2_scgpt.py')
        text = text.replace(marker, f'SMOKE_DEFAULT = {smoke!r}', 1)
    return spec, text


def push_kernel(user, name, smoke):
    spec, text = render_kernel_source(name, smoke)
    target = BUILD/name
    target.mkdir(parents=True, exist_ok=True)
    (target/spec['file']).write_text(text)
    meta = {
        'id': f'{user}/{spec["slug"]}',
        'title': spec['slug'],
        'code_file': spec['file'],
        'language': spec['language'],
        'kernel_type': 'script',
        'is_private': True,
        'enable_gpu': spec['gpu'],
        'enable_internet': True,
        'dataset_sources': [f'{user}/celltype-transfer-code'],
        'kernel_sources': [f'{user}/{s}' for s in spec['sources']],
        'competition_sources': [],
    }
    if spec['gpu']:
        meta['machine_shape'] = 'NvidiaTeslaT4'
    (target/'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(kaggle('kernels', 'push', '-p', str(target)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('what', choices=['code', 'kernel'])
    parser.add_argument('name', nargs='?', choices=list(KERNELS))
    parser.add_argument('--smoke', type=int, help='engineering smoke epochs for the ct2 kernel')
    args = parser.parse_args()
    if args.what == 'kernel' and not args.name:
        parser.error("argument name is required when what is 'kernel'")
    user = username()
    if args.what == 'code':
        push_code(user)
    else:
        push_kernel(user, args.name, args.smoke)


if __name__ == '__main__':
    main()
