"""Kaggle kernel CT2b (CPU): amendment A2 refit of the B3 classifier on frozen embeddings, then reseal.

Reads CT1 outputs (prepared inputs, simple baselines) and CT2 outputs
(fine-tuning predictions, frozen zero-shot embeddings). No target labels exist
in either; the new seal supersedes the CT2 seal for evaluation.
"""
import glob
import sys
import tarfile

archive = glob.glob('/kaggle/input/**/celltype-transfer-src.archive', recursive=True)
assert len(archive) == 1, archive
with tarfile.open(archive[0]) as tar:
    tar.extractall('/tmp/ct', filter='data')
sys.path.insert(0, '/tmp/ct/kaggle')
import support  # noqa: E402


def one(pattern):
    found = glob.glob(pattern, recursive=True)
    assert len(found) == 1, (pattern, found)
    return found[0]


prepared = one('/kaggle/input/**/ct-prepare/prepared/prepare_receipt.json').rsplit('/', 1)[0]
simple = one('/kaggle/input/**/ct-prepare/predictions/simple.json').rsplit('/', 1)[0]
embeddings = one('/kaggle/input/**/ct-scgpt/predictions/zero_shot_embeddings.npz')
finetune = embeddings.rsplit('/', 1)[0]
python = support.environment('scgpt', 'locks/scgpt-cpu.txt', '3.11', 'cpu')
support.install_scgpt(python)
env = support.python_env()
support.run([python, 'scripts/run_methods.py', 'zero_shot_refit', '--prepared', prepared, '--embeddings', embeddings,
             '--output-root', support.WORKING], log='ct2b_refit.log', env=env)
support.run([python, 'scripts/seal.py', '--prediction-root', support.WORKING/'predictions', '--prediction-root', finetune,
             '--prediction-root', simple, '--output-root', support.WORKING/'sealed'], log='ct2b_seal.log', env=env)
support.write_receipt('ct2b', {'system': support.system_info(), 'embeddings': embeddings, 'code_archive': archive[0]})
print('CT2b complete')
