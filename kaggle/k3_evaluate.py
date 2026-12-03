"""Kaggle kernel CT3 (CPU, internet): re-download the target file, derive labels, score sealed predictions."""
import glob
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
target = support.fetch(protocol['data']['target']['url'], '/tmp/raw/target.h5ad', protocol['data']['target']['sha256'])
sealed = glob.glob('/kaggle/input/**/sealed/prediction_seal.json', recursive=True)
assert len(sealed) == 1, sealed
python = support.environment('scgpt', 'locks/scgpt-cpu.txt', '3.11', 'cpu')
support.run([python, 'scripts/evaluate.py', '--target', target, '--sealed', sealed[0].rsplit('/', 1)[0],
             '--output-root', support.WORKING/'report'], log='ct3_evaluate.log', env=support.python_env())
support.write_receipt('ct3', {'system': support.system_info(), 'code_archive': archive[0]})
print('CT3 complete')
