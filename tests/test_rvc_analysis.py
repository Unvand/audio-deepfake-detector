import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from audio_deepfake_detector.src import rvc_analysis as r


def table():
 return pd.DataFrame(dict(file_id=['a','b','c','d'],speaker_id=['p','p','q','q'],true_label=[0,1,0,1],fake_score=[.1,.4,.2,.7],n_segments=[1]*4))


def test_metrics():
 f=table();m=r.metrics(f)
 assert [m[k] for k in ('tn','fp','fn','tp')]==[2,0,1,1]
 assert m['roc_auc']==1 and m['f1']==pytest.approx(2/3)
 assert r.metrics(f,.3)['accuracy']==1
 assert r.THRESHOLD==.5
 assert r.metrics(f.iloc[:1])['roc_auc'] is None
 assert r.intervals(f)['speakers']==2
 assert r.intervals(f.assign(speaker_id=''))['intervals'] is None


def test_save(tmp_path):
 f=table();s=f.assign(segment_index=0)
 cfg={'checkpoint':{'epoch':13,'sha256':r.BEST_SHA},'threshold':.5}
 out=r.save_analysis(f,s,cfg,tmp_path)
 f2,_,_=r.load_result(out)
 assert len(f2)==4 and list(out.glob('*.png'))
 assert r.save_analysis(f,s,cfg,tmp_path)!=out
 (out/'file_predictions.csv').write_text('broken')
 with pytest.raises(ValueError):r.load_result(out)


def test_manifest(tmp_path):
 sf=pytest.importorskip('soundfile')
 root=tmp_path/'audio/REAL';root.mkdir(parents=True)
 p=root/'x.wav';sf.write(p,np.ones(1600)*.1,16000)
 csv=tmp_path/'manifest.csv'
 f=pd.DataFrame([dict(file_id='private-name',relative_path='audio/REAL/x.wav',label='REAL',speaker_id='name')])
 f.to_csv(csv,index=False)
 valid=r.validate_manifest(tmp_path,set())
 assert valid.file_id.iloc[0]!='private-name' and valid.duration_seconds.iloc[0]==.1
 with pytest.raises(ValueError):r.validate_manifest(tmp_path,{r.sha(p)})
 for path in ('../x.wav','/etc/passwd','audio/../manifest.csv'):
  f.assign(relative_path=path).to_csv(csv,index=False)
  with pytest.raises(ValueError):r.validate_manifest(tmp_path,set())
 pd.concat([f,f]).to_csv(csv,index=False)
 with pytest.raises(ValueError):r.validate_manifest(tmp_path,set())


def test_cpu_notebook():
 nb=json.loads(Path('audio_deepfake_detector/notebooks/19_rvc_generalization_analysis.ipynb').read_text())
 for c in nb['cells']:
  if c['cell_type']=='code':
   code=''.join(c['source']);compile(code,'notebook','exec')
   assert 'ipywidgets' not in code and 'on_click' not in code
 subprocess.run([sys.executable,'-c',"from audio_deepfake_detector.src import rvc_analysis;import sys;assert 'torch' not in sys.modules"],check=True)


def test_report():
 from docx import Document
 d=Document('docs/VKR_EXPERIMENT_RESULTS.docx')
 assert len(d.tables)>=10 and len(d.inline_shapes)>=14
 assert any('Сравнительная оценка моделей' in p.text for p in d.paragraphs)
 f=pd.read_csv('docs/evidence/rvc18_file_predictions.csv')
 assert len(f)==8 and r.metrics(f)['roc_auc']==1
 assert [r.metrics(f)[k] for k in ('tn','fp','fn','tp')]==[4,0,3,1]
