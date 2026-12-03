"""Kaggle kernel CT1 (CPU, internet): hash-verified downloads, label-free target inputs, simple baselines.

Outputs prepared inputs, the scGPT checkpoint copy and baseline target
probabilities. The raw CELLxGENE files are not written to the output, so later
kernels cannot read target labels from them.
"""
import glob
import hashlib
import sys
import tarfile
from pathlib import Path

archive = glob.glob('/kaggle/input/**/celltype-transfer-src.archive', recursive=True)
assert len(archive) == 1, archive
with tarfile.open(archive[0]) as tar:
    tar.extractall('/tmp/ct', filter='data')
sys.path.insert(0, '/tmp/ct/kaggle')
import support  # noqa: E402
import yaml  # noqa: E402

protocol = yaml.safe_load(Path('/tmp/ct/configs/protocol_v1.yaml').read_text())
raw = '/tmp/raw'
source = support.fetch(protocol['data']['source']['url'], f'{raw}/source.h5ad', protocol['data']['source']['sha256'])
target = support.fetch(protocol['data']['target']['url'], f'{raw}/target.h5ad', protocol['data']['target']['sha256'])
python = support.environment('scgpt', 'locks/scgpt-cpu.txt', '3.11', 'cpu')
support.install_scgpt(python)
checkpoint = support.WORKING/'scgpt_human'
support.run([python, '-m', 'gdown', '--folder', '-q',
             'https://drive.google.com/drive/folders/1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y', '-O', checkpoint],
            log='ct1_checkpoint.log', env=support.python_env())
expected = protocol['methods']['M1_scgpt_finetune']['checkpoint']['sha256']
for name, digest in expected.items():
    found = glob.glob(f'{checkpoint}/**/{name}', recursive=True)
    assert len(found) == 1, (name, found)
    actual = hashlib.sha256(Path(found[0]).read_bytes()).hexdigest()
    assert actual == digest, f'{name}: checkpoint hash {actual} differs from the protocol'
model_dir = found[0].rsplit('/', 1)[0]
env = support.python_env()
support.run([python, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'tests'], log='ct1_tests.log',
            env={**env, 'SCGPT_MODEL_DIR': model_dir})
support.run([python, 'scripts/prepare.py', '--source', source, '--target', target, '--vocab', f'{model_dir}/vocab.json',
             '--output-root', support.WORKING/'prepared'], log='ct1_prepare.log', env=env)
support.run([python, 'scripts/run_methods.py', 'simple', '--prepared', support.WORKING/'prepared',
             '--output-root', support.WORKING], log='ct1_simple.log', env=env)
support.write_receipt('ct1', {'system': support.system_info(), 'model_dir': model_dir, 'code_archive': archive[0]})
print('CT1 complete')
