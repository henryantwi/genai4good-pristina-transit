"""Write upload/zindi_test_run.ipynb: a clean Kaggle notebook that sets up Ollama and answers every Test question.
Run it with Kaggle's "Save Version -> Save & Run All (Commit)" so it keeps running without the browser.
Outputs (in /kaggle/working): Submission.md, test_preds.jsonl, run.log."""
import json
from pathlib import Path

SETUP = r'''import glob, os, subprocess, time
SRC = os.path.dirname(glob.glob('/kaggle/input/**/SRC_013eda19f72a__tpo-trees.csv', recursive=True)[0])
CODE = glob.glob('/kaggle/input/**/qa/planner.py', recursive=True)[0].rsplit('/qa/', 1)[0]
print(SRC, CODE)
sh = lambda cmd: subprocess.run(cmd, shell=True)
sh(f"rm -rf /kaggle/working/zindi && cp -r {CODE} /kaggle/working/zindi && mkdir -p /kaggle/working/zindi/sources")
# Kaggle unpacks uploaded .zip files into folders; pack those back under the manifest's .zip name, link the rest
import csv, zipfile
DST = '/kaggle/working/zindi/sources'
listed = {os.path.basename(r['File']) for r in csv.DictReader(open('/kaggle/working/zindi/SourceManifest.csv', encoding='utf-8'))}
for n in sorted(os.listdir(SRC)):
    p = os.path.join(SRC, n)
    if os.path.isdir(p) and n + '.zip' in listed:
        with zipfile.ZipFile(os.path.join(DST, n + '.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
            for root, _, files in os.walk(p):
                for f in sorted(files):
                    z.write(os.path.join(root, f), os.path.relpath(os.path.join(root, f), p))
        print('re-zipped', n + '.zip', len(zipfile.ZipFile(os.path.join(DST, n + '.zip')).namelist()), 'members')
    else:
        os.symlink(p, os.path.join(DST, n))
missing = sorted(f for f in listed if not os.path.exists(os.path.join(DST, f)))
print('sources linked:', len(os.listdir(DST)), '| manifest files missing:', missing)
sh("pip -q install rank_bm25 odfpy python-docx laspy lazrs shapely pyproj 2>&1 | tail -2")
# Ollama now ships only as .tar.zst: make sure zstd exists, show installer output, fall back to unpacking in Python
import shutil, tarfile, urllib.request
sh("which zstd || (apt-get update -qq && apt-get install -y -qq zstd) 2>&1 | tail -3")
sh("which ollama || (which zstd && curl -fsSL https://ollama.com/install.sh | sh 2>&1 | tail -5)")
sh("which ollama || pip -q install zstandard")
None if shutil.which('ollama') else tarfile.open(fileobj=__import__('zstandard').ZstdDecompressor().stream_reader(urllib.request.urlopen('https://ollama.com/download/ollama-linux-amd64.tar.zst')), mode='r|').extractall('/usr/local')
print('ollama at', shutil.which('ollama'))
subprocess.Popen("pgrep -x ollama > /dev/null || ollama serve > /kaggle/working/ollama.log 2>&1", shell=True, start_new_session=True)
time.sleep(10)
sh("ollama --version; ollama pull qwen3.5:2b-q4_K_M 2>&1 | tail -1; ollama list; nvidia-smi --query-gpu=name,memory.used --format=csv")
assert shutil.which('ollama'), 'ollama install failed'
'''

TRAIN = r'''# Train check: plain planning vs thinking-mode planning; the better one (by reference numbers found) is used for Test
import json, re
import pandas as pd
os.chdir('/kaggle/working/zindi')
train = pd.read_csv('Train.csv').set_index('ID')

def nums(s):
    out = set()
    for x in re.findall(r'\d[\d,]*(?:\.\d+)?', str(s)):
        x = x.replace(',', '')
        if '.' in x:
            x = x.rstrip('0').rstrip('.')
        if len(x.replace('.', '')) >= 2:
            out.add(x)
    return out

def score(path):
    total = 0.0
    for l in open(path, encoding='utf-8'):
        p = json.loads(l)
        ref, got = nums(train.loc[p['ID'], 'Answer']), nums(p['answer'])
        total += len(ref & got) / len(ref) if ref else 0.5
    return round(total, 2)

scores = {}
for name, extra in (('plain', {}), ('think', {'QA_THINK_PLAN': 'on'})):
    sh("rm -f outputs/train_preds.jsonl")
    t = time.time()
    subprocess.run("python qa/pipeline.py train > /kaggle/working/train_%s.log 2>&1" % name, shell=True, env=dict(os.environ, QA_MODE='plan', **extra))
    sh(f"cp outputs/train_preds.jsonl /kaggle/working/train_{name}.jsonl; python qa/compare.py /kaggle/working/train_{name}.jsonl > /kaggle/working/compare_{name}.txt")
    scores[name] = (score(f'/kaggle/working/train_{name}.jsonl'), round(time.time() - t))
    print(name, 'score', scores[name][0], 'of', len(train), 'in', scores[name][1], 's')
    for l in open(f'/kaggle/working/train_{name}.jsonl', encoding='utf-8'):
        p = json.loads(l)
        print('   ', p['ID'], p.get('route'), '|', p['answer'][:160].replace('\n', ' '))
THINK = 'on' if scores['think'][0] > scores['plain'][0] and scores['think'][1] < 3 * scores['plain'][1] + 60 else 'off'
print('Test will use QA_THINK_PLAN =', THINK)
'''

RUN = r'''os.chdir('/kaggle/working/zindi')
env = dict(os.environ, QA_MODE='plan', QA_THINK_PLAN=THINK)
for attempt in range(3):  # pipeline resumes from outputs/test_preds.jsonl, so a crash only costs the current question
    r = subprocess.run("python qa/pipeline.py test >> /kaggle/working/run.log 2>&1", shell=True, env=env)
    n = sum(1 for l in open('outputs/test_preds.jsonl', encoding='utf-8') if l.strip())
    print(f"attempt {attempt + 1}: exit {r.returncode}, {n} answers")
    if n >= 600:
        break
    sh("pgrep -x ollama > /dev/null || (nohup ollama serve > /kaggle/working/ollama.log 2>&1 &)")
    time.sleep(10)
sh("python qa/pipeline.py submit && cp Submission.md outputs/test_preds.jsonl /kaggle/working/")
sh("tail -5 /kaggle/working/run.log; ls -la /kaggle/working")
'''


def cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


import sys

# --rerun: no Train comparison; answers only the Test questions missing from outputs/test_preds.jsonl shipped in the code
# dataset (the pipeline resumes), then rebuilds Submission.md from all answers.
rerun = "--rerun" in sys.argv
cells = [cell(SETUP), cell("THINK = 'off'  # plain planning scored best on Train (4.67 vs 3.33 of 9)\n"
                           "import os, subprocess, time\n"
                           "n0 = sum(1 for l in open('/kaggle/working/zindi/outputs/test_preds.jsonl', encoding='utf-8') if l.strip())\n"
                           "print('answers shipped with the code:', n0)\n"), cell(RUN)] if rerun else [cell(SETUP), cell(TRAIN), cell(RUN)]
nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 4}
out = Path(__file__).with_name("zindi_rerun.ipynb" if rerun else "zindi_test_run.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
