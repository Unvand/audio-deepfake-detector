"""Анализ сохранённых прогнозов без зависимости от PyTorch."""
import hashlib
import json
from pathlib import Path
from uuid import uuid4
from importlib.metadata import version
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from .training_metrics import equal_error_rate

THRESHOLD = .5
BEST_SHA = 'b52e29bb4f5a126c7f201ee5613f05a43f2118352b9d066e98b61399e488577c'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def metrics(frame, threshold=THRESHOLD):
    y, score = frame.true_label.to_numpy(), frame.fake_score.to_numpy()
    if not len(y) or not set(y) <= {0, 1} or not np.isfinite(score).all() or not ((score >= 0) & (score <= 1)).all():
        raise ValueError('Некорректные метки или оценки')
    tn, fp, fn, tp = map(int, confusion_matrix(y, score >= threshold, labels=[0, 1]).ravel())
    div = lambda a, b: a/b if b else None
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tn+tp)/len(y),
        balanced_accuracy=((tp/(tp+fn)+tn/(tn+fp))/2 if len(set(y)) == 2 else None),
        precision=div(tp,tp+fp), recall=div(tp,tp+fn), f1=div(2*tp,2*tp+fp+fn),
        fpr=div(fp,fp+tn), fnr=div(fn,fn+tp),
        roc_auc=float(roc_auc_score(y,score)) if len(set(y)) == 2 else None,
        eer=equal_error_rate(y,score) if len(set(y)) == 2 else None)


def load_result(folder):
    folder = Path(folder)
    checks = read(folder/'checksums.json')
    for name in ('file_predictions.csv','segment_predictions.csv','evaluation_config.json','metrics.json'):
        if name not in checks:
            raise ValueError('Нет контрольной суммы '+name)
    for name, digest in checks.items():
        if Path(name).name != name or sha(folder/name) != digest:
            raise ValueError('Повреждён результат '+name)
    cfg = read(folder/'evaluation_config.json')
    if cfg['checkpoint']['sha256'] != BEST_SHA or cfg['checkpoint']['epoch'] != 13 or cfg['threshold'] != THRESHOLD:
        raise ValueError('Неверный checkpoint или порог')
    files = pd.read_csv(folder/'file_predictions.csv')
    segments = pd.read_csv(folder/'segment_predictions.csv')
    if files.file_id.duplicated().any() or segments.duplicated(['file_id','segment_index']).any():
        raise ValueError('Повтор ID')
    labels=files.set_index('file_id').true_label
    if not segments.file_id.map(labels).eq(segments.true_label).all():
        raise ValueError('Не совпали метки сегментов')
    for table in (files,segments):
        if not table.fake_score.ge(.5).astype(int).eq(table.predicted_label).all():
            raise ValueError('Прогнозы не соответствуют порогу')
    grouped = segments.groupby('file_id').agg(fake_score=('fake_score','mean'), n_segments=('fake_score','size'))
    expected = files.set_index('file_id').sort_index()
    if set(grouped.index) != set(expected.index) or not np.allclose(grouped.fake_score,expected.fake_score) or not grouped.n_segments.equals(expected.n_segments):
        raise ValueError('Агрегация сегментов не совпала')
    saved = read(folder/'metrics.json')
    for level, table in [('file',files),('segment',segments)]:
        for key, value in metrics(table).items():
            if key in saved[level] and value is not None and not np.isclose(value,saved[level][key]):
                raise ValueError('Метрика не совпала '+key)
    return files, segments, cfg


def intervals(frame):
    """95% percentile bootstrap по дикторам, без предположения независимости файлов."""
    if 'speaker_id' not in frame or frame.speaker_id.isna().any() or frame.speaker_id.eq('').any():
        return {'method':'N/A — неизвестны дикторы', 'intervals':None}
    groups = [g for _,g in frame.groupby('speaker_id')]
    if len(groups)<2:
        return {'method':'N/A — менее двух дикторов','intervals':None}
    rng = np.random.default_rng(42)
    estimates = {k:[] for k in ('accuracy','recall','fpr')}
    for _ in range(1000):
        m = metrics(pd.concat([groups[i] for i in rng.integers(len(groups),size=len(groups))]))
        for k in estimates:
            if m[k] is not None: estimates[k].append(m[k])
    return {'method':'95% percentile bootstrap, 1000 повторов по дикторам, seed 42. При малом числе дикторов интервалы нестабильны.',
            'speakers':len(groups),'intervals':{k:np.quantile(v,[.025,.975]).tolist() if v else None for k,v in estimates.items()}}


def figures(files):
    plots={}
    def new(name,title,x,y):
        fig, ax=plt.subplots(layout='constrained')
        ax.set(title=title,xlabel=x,ylabel=y)
        plots[name]=fig
        return ax
    ax=new('scores','Оценки исходных файлов','Файл','FAKE-score')
    ax.bar(range(len(files)),files.fake_score,color=['steelblue' if y==0 else 'orange' for y in files.true_label])
    if len(files)<=30: ax.set_xticks(range(len(files)),files.file_id.str[:8],rotation=60)
    ax.axhline(.5,color='black',linestyle='--')
    ax=new('distribution','Распределение оценок','FAKE-score','Число файлов')
    for y,g in files.groupby('true_label'): ax.hist(g.fake_score,bins=np.linspace(0,1,21),alpha=.5,label=['REAL','FAKE'][y])
    ax.legend()
    if files.true_label.nunique()==2:
        ax=new('roc','ROC, ограниченная выборка','FPR','TPR')
        x,y,_=roc_curve(files.true_label,files.fake_score)
        ax.plot(x,y,marker='o')
    for col in ('pair_id','speaker_id'):
        if col in files and 0<files[col].nunique()<=30:
            ax=new(col,'Средние оценки по группам',col,'FAKE-score')
            files.groupby([col,'true_label']).fake_score.mean().unstack().plot.bar(ax=ax)
    wrong=files[files.true_label != files.fake_score.ge(.5).astype(int)]
    ax=new('errors','Ошибки при пороге 0,5','Файл','FAKE-score')
    ax.bar(wrong.file_id.str[:8] if len(wrong)<=30 else range(len(wrong)),wrong.fake_score)
    for col in ('n_segments','duration_seconds'):
        if col in files:
            ax=new(col,'Зависимость оценки от '+col,col,'FAKE-score')
            ax.scatter(files[col],files.fake_score,c=files.true_label,cmap='coolwarm')
    ax=new('confusion','Матрица ошибок','Прогноз','Истинный класс')
    cm=confusion_matrix(files.true_label,files.fake_score.ge(.5),labels=[0,1])
    ax.imshow(cm,cmap='Blues')
    for (i,j),v in np.ndenumerate(cm):ax.text(j,i,str(v),ha='center')
    ax.set_xticks([0,1],['REAL','FAKE']);ax.set_yticks([0,1],['REAL','FAKE'])
    return plots


def save_analysis(files,segments,cfg,parent,diagnostic=True):
    out=Path(parent)/uuid4().hex
    out.mkdir(parents=True,exist_ok=False)
    def dump(name,data):
        (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
    files=files.copy()
    segments=segments.copy()
    for table in (files,segments):
        table['predicted_label']=table.fake_score.ge(THRESHOLD).astype(int)
    files.to_csv(out/'file_predictions.csv',index=False)
    segments.to_csv(out/'segment_predictions.csv',index=False)
    dump('evaluation_config.json',cfg)
    dump('metrics.json',{'file':metrics(files),'segment':metrics(segments),'uncertainty':intervals(files)})
    stats=files.groupby('true_label').fake_score.agg(['min','max','mean','median'])
    stats.to_csv(out/'score_statistics.csv')
    gap=stats.loc[1,'min']-stats.loc[0,'max'] if len(stats)==2 else None
    if diagnostic:
        thresholds=pd.DataFrame([dict(threshold=float(t),**metrics(files,t)) for t in np.linspace(0,1,101)])
        thresholds.to_csv(out/'threshold_analysis.csv',index=False)
        fig,ax=plt.subplots(layout='constrained')
        thresholds.plot(x='threshold',y=['accuracy','precision','recall','f1'],ax=ax)
        ax.set(title='Ретроспективная иллюстрация порога',xlabel='Порог',ylabel='Метрика')
        fig.savefig(out/'thresholds.png');plt.close(fig)
    for col in ('speaker_id','pair_id','attack_type','duration_group'):
        if col in files:
            pd.DataFrame([dict(group=k,**metrics(g)) for k,g in files.groupby(col)]).to_csv(out/(col+'_metrics.csv'),index=False)
    for name,fig in figures(files).items():fig.savefig(out/(name+'.png'),dpi=150);plt.close(fig)
    (out/'diagnostic_analysis.md').write_text(f'# Анализ REAL/FAKE\n\nПорог 0,5. Разрыв min FAKE − max REAL равен {gap}.\n\n'+
        'Порог не калибруется на этом наборе. Ранжирование и классификация при фиксированном пороге оцениваются отдельно. Длительность неизвестна, если её нет в CSV. Число сегментов не заменяет точную длительность. Независимость по дикторам не подтверждена.\n')
    dump('checksums.json',{p.name:sha(p) for p in out.iterdir()})
    return out


def validate_manifest(root,old_hashes):
    """Проверить пути и аудио, вернуть внутренние пути и обезличенные ID."""
    import soundfile as sf
    root=Path(root).resolve()
    frame=pd.read_csv(root/'manifest.csv',dtype=str).fillna('')
    if not {'file_id','relative_path','label'}<=set(frame):raise ValueError('Нет обязательных полей')
    if frame.file_id.eq('').any() or frame.file_id.duplicated().any():raise ValueError('Пустой или повторный ID')
    rows=[];seen=set(old_hashes)
    aliases={c:{v:f'{c}_{i:04d}' for i,v in enumerate(sorted(set(frame.get(c,[]))-set(['']))) } for c in ('speaker_id','pair_id','attack_type','source_dataset')}
    for row in frame.to_dict('records'):
        rel=Path(row['relative_path']);path=(root/rel).resolve()
        if rel.is_absolute() or '..' in rel.parts or not path.is_relative_to(root/'audio') or not path.is_file() or path.stat().st_size==0:
            raise ValueError('Недопустимый путь или пустое аудио')
        if row['label'] not in ('REAL','FAKE'):raise ValueError('Метка должна быть REAL или FAKE')
        digest=sha(path)
        if digest in seen:raise ValueError('Дубликат либо пересечение с v1')
        seen.add(digest)
        wave,rate=sf.read(path,always_2d=True,dtype='float32')
        if not len(wave) or not np.isfinite(wave).all():raise ValueError('Некорректное аудио')
        identifier=hashlib.sha256(row['file_id'].encode()).hexdigest()[:16]
        duration=len(wave)/rate
        rows.append(dict(file_id=identifier,source_file_id=identifier,audio_path=str(path),sha256=digest,
            true_label=int(row['label']=='FAKE'),true_class=row['label'],sample_rate=rate,duration_seconds=duration,
            duration_group='<4 с' if duration<4 else '4–16 с' if duration<16 else '≥16 с',
            **{c:aliases[c].get(row.get(c,''),'') for c in aliases}))
    if not rows:raise ValueError('Пустой manifest')
    result=pd.DataFrame(rows)
    if result.file_id.duplicated().any():raise ValueError('Коллизия ID')
    return result


def evaluate_new(root,run,old,parent,commit,*,mlaad=False):
    """Только явный вызов загружает модель. Предобработка идентична №18."""
    from . import arad_external as a
    import torch
    from transformers import Wav2Vec2Model
    if mlaad:
        from . import mlaad_evaluation as me
        _,_,reference=me.verified_plan(run.parents[2])
        rows=me.validate_local(root,reference,old)
        rows['book']=reference.book
        rows['speaker_id']=reference.reader
        rows['pair_id']=reference.pair_id
        rows['attack_type']=reference.attack_type
        rows['source_dataset']=reference.source_dataset
        rows['file_id']=reference.file_id
    else:
        rows=validate_manifest(root,set(old.sha256))
    state,cfg=a.checkpoint(run)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('CUDA',torch.cuda.is_available(),torch.cuda.get_device_name() if device.type=='cuda' else 'CPU')
    model=None
    def predict(batch):
        nonlocal model
        if model is None:
            encoder=Wav2Vec2Model.from_pretrained(cfg.model_id,revision=state['identity']['model_revision'])
            model=a.restore(encoder,state,cfg,device)
        return a.external.evaluate_files(batch,model,cfg,device)
    config=dict(checkpoint=a.BEST,threshold=.5,preprocessing=a.AUDIO,aggregation='mean segment sigmoid score per file',
        manifest_sha256=sha(Path(root)/'manifest.csv'),git_commit=commit,model_revision=a.arad.MODEL_REV,
        timestamp=datetime.now(timezone.utc).isoformat(),device=str(device),batch_size=2,
        versions={k:version(k) for k in ('torch','transformers','numpy','pandas','soundfile','scipy','scikit-learn')},
        encoder_sha256=state["identity"]["encoder_sha256"],input_sha256=dict(zip(rows.file_id,rows.sha256)))
    if mlaad:
        config.update(dataset='MLAAD RU RVC',audit=me.AUDIT,ready=me.READY,run_id=a.RUN)
    # Зафиксировать входные данные до вычисления прогнозов.
    audit=Path(parent)/('input_'+uuid4().hex);audit.mkdir(parents=True)
    rows.drop(columns='audio_path').to_csv(audit/'dataset_manifest.csv',index=False)
    (audit/'evaluation_config.json').write_text(json.dumps(config,indent=2))
    files,segments=me.resume(rows,config,parent,predict) if mlaad else predict(rows)
    if a.external.sha256_file(Path(run)/'best_model.pth')!=BEST_SHA or (model is not None and a.arad.encoder_digest(model.encoder)!=model.encoder_sha256):
        raise ValueError('Изменились веса')
    if sha(Path(root)/'manifest.csv')!=config['manifest_sha256']:
        raise ValueError('Manifest изменился во время оценки')
    files=files.merge(rows.drop(columns=['audio_path','source_file_id','sha256','true_label','true_class','speaker_id']),on='file_id',validate='one_to_one')
    out=save_analysis(files,segments,config,parent,False)
    rows.drop(columns='audio_path').to_csv(out/'dataset_manifest.csv',index=False)
    pd.DataFrame([dict(dataset=name,**metrics(f)) for name,f in [('v1',old),('v2',files)]]).to_csv(out/'comparison.csv',index=False)
    if mlaad:
        me.report(out,files,config)
    (out/'checksums.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir() if p.name!='checksums.json'}))
    return out
