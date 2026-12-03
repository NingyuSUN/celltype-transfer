"""Kaggle kernel CT2 (GPU T4 x2, internet): scGPT zero-shot and three fine-tuning seeds, then seal.

GPU 0 runs the zero-shot embedding and one seed; GPU 1 runs the other seeds.
Inputs are CT1 outputs only (label-free target). push.py substitutes SMOKE_DEFAULT.
"""
import glob
import os
import subprocess
import sys
import tarfile
import threading

SMOKE_DEFAULT = None  # fine-tuning epochs for an engineering smoke run, else None
SMOKE = int(os.environ['CT_SMOKE_EPOCHS']) if os.environ.get('CT_SMOKE_EPOCHS') else SMOKE_DEFAULT

archive = glob.glob('/kaggle/input/**/celltype-transfer-src.archive', recursive=True)
assert len(archive) == 1, archive
with tarfile.open(archive[0]) as tar:
    tar.extractall('/tmp/ct', filter='data')
sys.path.insert(0, '/tmp/ct/kaggle')
import support  # noqa: E402

prepared = glob.glob('/kaggle/input/**/prepared/prepare_receipt.json', recursive=True)
assert len(prepared) == 1, prepared
prepared = prepared[0].rsplit('/', 1)[0]
simple = glob.glob('/kaggle/input/**/predictions/simple.json', recursive=True)[0].rsplit('/', 1)[0]
model_dir = glob.glob('/kaggle/input/**/scgpt_human/**/best_model.pt', recursive=True)[0].rsplit('/', 1)[0]
python = support.environment('scgpt', 'locks/scgpt-cuda.txt', '3.11', 'cu121')
support.install_scgpt(python)
env = support.python_env()
gpus = [line for line in subprocess.run(['nvidia-smi', '-L'], check=False, capture_output=True, text=True).stdout.splitlines()
        if line.startswith('GPU ')]
assert gpus, 'no GPU visible'
common = ['--prepared', prepared, '--output-root', support.WORKING, '--model-dir', model_dir, '--device', 'cuda']
smoke = ['--epochs', SMOKE] if SMOKE else []
queues = {0: [['zero_shot']], 1: []}
for i, seed in enumerate([0, 1, 2]):
    queues[(i+1) % len(gpus) if len(gpus) > 1 else 0].append(['finetune', '--seed', seed, *smoke])
failures = []


def worker(gpu):
    for job in queues.get(gpu, []):
        try:
            support.run([python, 'scripts/run_methods.py', *job, *common], log=f'ct2_{"_".join(map(str, job[:3]))}.log',
                        env={**env, 'CUDA_VISIBLE_DEVICES': str(gpu)})
        except SystemExit as error:
            failures.append(str(error))


threads = [threading.Thread(target=worker, args=(g,)) for g in range(min(2, len(gpus)))]
for t in threads:
    t.start()
for t in threads:
    t.join()
if failures:
    raise SystemExit('\n'.join(failures))
command = [python, 'scripts/seal.py', '--prediction-root', support.WORKING/'predictions', '--prediction-root', simple,
           '--output-root', support.WORKING/'sealed']
if SMOKE:
    command.append('--allow-smoke')
support.run(command, log='ct2_seal.log', env=env)
support.write_receipt('ct2', {'system': support.system_info(), 'smoke_epochs': SMOKE, 'code_archive': archive[0]})
print('CT2 complete')
