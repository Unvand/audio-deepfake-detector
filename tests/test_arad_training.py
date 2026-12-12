"""Автономные проверки без загрузки энкодера и корпуса."""
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np
import torch

from audio_deepfake_detector.src import arad_training as a
from audio_deepfake_detector.src.xlsr_training import XLSRConfig, XLSRDetector


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('scale',torch.ones(1))

    def forward(self,x,attention_mask):
        return SimpleNamespace(last_hidden_state=x[:,::400,None]*self.scale)

    def _get_feat_extract_output_lengths(self,n):
        return n//400


def test_resume(tmp_path):
    torch.set_num_threads(1)
    cfg=XLSRConfig(batch_size=2,epochs=2,accumulation=2)
    def fresh():
        a.seed_all(42)
        return XLSRDetector(Encoder(),1,cfg)
    model=fresh()
    loaders={s:a.DataLoader([(np.full(160+i*400,(-1.)**i,np.float32),i%2,s+str(i))
                             for i in range(6)],batch_size=2,collate_fn=a.collate)
             for s in ['train','validation']}
    a.smoke(model,loaders['train'])
    work=tmp_path/'work'
    work.mkdir()
    (work/'derived_manifest.csv').write_text('synthetic')
    identity={'encoder_sha256':a.encoder_digest(model.encoder),
              'derived':a.file_sha256(work/'derived_manifest.csv')}
    run=a.Run(tmp_path/'run',tmp_path/'work',cfg,identity,'test')
    with pytest.raises(ValueError):
        run.fit(model,dict(loaders,test=[]))
    run.fit(model,loaders,limit=1)
    with pytest.raises(FileExistsError):
        run.fit(model,loaders,new=True)
    with pytest.raises(ValueError):
        a.Run(run.path,run.work,replace(cfg,seed=99),identity,'test').inspect()
    model=fresh()
    history=run.fit(model,loaders)
    assert [r['epoch'] for r in history]==[1,2]
    control=a.Run(tmp_path/'control',run.work,cfg,identity,'test')
    control.fit(fresh(),loaders)
    for k,v in run.inspect()['head'].items():
        assert torch.equal(v,control.inspect()['head'][k])
    a.plot_history(run)
    out=a.evaluate(run,model,loaders['validation'],'validation')
    assert (out/'evaluation.png').is_file()
    assert run.best(model)[0]['epoch']==max(history,key=lambda r:r['f1'])['epoch']
    path=run.path/'best_model.pth'
    path.write_bytes(b'x'*path.stat().st_size)
    with pytest.raises(ValueError):
        run.inspect()
    run.inspect(repair=True)
    assert run.inspect()['epoch']==2
    (run.path/'checkpoint_metadata.json').write_text('{}')
    with pytest.raises(ValueError):
        run.inspect()


def test_notebook():
    data=json.loads(Path('audio_deepfake_detector/notebooks/17_arad_xlsr_training.ipynb').read_text())
    assert len(data['cells'])==38
    for cell in data['cells']:
        if cell['cell_type']=='code':
            code=''.join(cell['source'])
            compile(code,cell['id'],'exec')
            assert 'ipywidgets' not in code and 'on_click' not in code


def test_download_reuse_and_tamper(tmp_path,monkeypatch):
    import hashlib
    name='data/train-00000.parquet'
    data=b'synthetic'
    snapshot={'files':{name:{'size':len(data),'sha256':hashlib.sha256(data).hexdigest()}}}
    monkeypatch.setattr(a.arad,'official_snapshot',lambda revision:snapshot)
    (tmp_path/'data').mkdir()
    (tmp_path/name).write_bytes(data)
    a.ensure_data(tmp_path,verify=False)
    (tmp_path/name).write_bytes(b'X'*len(data))
    with pytest.raises(ValueError):
        a.ensure_data(tmp_path,download=False,verify=False)


def test_manifest_guard(tmp_path):
    (tmp_path/'arad_xlsr_pilot_manifest.csv').write_text('corrupt')
    (tmp_path/'arad_pilot_config.json').write_text('{}')
    with pytest.raises(ValueError,match='SHA'):
        a.read_pilot(tmp_path)


def test_loader_checks_labels_and_mask(tmp_path):
    import io
    import hashlib
    import soundfile as sf
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pandas as pd
    (tmp_path/'data').mkdir()
    rows, manifest = [], []
    for i,s in enumerate(['train','validation']):
        buf=io.BytesIO()
        sf.write(buf,np.ones(1728+i)*.2,16000,format='WAV')
        data=buf.getvalue()
        rows.append(dict(audio=dict(bytes=data),label=i))
        manifest.append(dict(audio_path=f'data/train-a.parquet#row={i}',split=s,
                             sample_id=s,content_sha256=hashlib.sha256(data).hexdigest(),
                             duration_sec=(1728+i)/16000,label=['fake','real'][i],label_id=1-i))
    pq.write_table(pa.Table.from_pylist(rows),tmp_path/'data/train-a.parquet')
    frame=pd.DataFrame(manifest)
    batch=next(iter(a.audio_loaders(tmp_path,frame,2)['train']))
    assert batch[0].shape==(1,64000) and batch[1].sum()==1728 and batch[2].item()==1
    frame.loc[0,'label_id']=0
    with pytest.raises(ValueError):
        a.audio_loaders(tmp_path,frame,2)
