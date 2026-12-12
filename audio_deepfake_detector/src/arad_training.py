"""ArAD-only. Каждая запись даёт одно окно, энкодер остаётся замороженным."""
import json
import random
import re
import time
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, ConfusionMatrixDisplay
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from . import arad_data as arad
from .drive_checkpoint_io import publish_verified, file_sha256
from .training_metrics import binary_metrics
from .xlsr_training import masked_mean
from .xlsr_feature_cache import encoder_digest

REV = '9dbe1c09acc5907741dcd8c64d7a1d092ff1886d'
MODEL_REV = '1a640f32ac3e39899438a2931f9924c02f080a54'
PILOT = 'cdd0ef027631f2567997f21697b24a3810faebb8296ff9a90354d4cdacefd9f2'
META = '64c130f902048c5f129cdcc099396655cc7fe27a5f21a125dd08d8d7556a8fcb'


def ensure_data(root, download=True, test=False, verify=True):
    snapshot = arad.official_snapshot(REV)
    try:
        print(arad.verify_download(root, snapshot, include_test=test, sha256_check=True))
    except ValueError:
        if not download:
            raise
        print(arad.download_arad(root, snapshot, include_test=test))
    if verify:
        import pyarrow.parquet as pq
        for name in arad.selected_files(snapshot, include_test=test):
            if pq.ParquetFile(root / name).schema_arrow.names != ['audio', 'label']:
                raise ValueError(name)
    return snapshot


def read_pilot(folder):
    path = folder / 'arad_xlsr_pilot_manifest.csv'
    cfg = json.loads((folder / 'arad_pilot_config.json').read_text())
    if (file_sha256(path) != PILOT or cfg['manifest_sha256'] != PILOT or
            cfg['revision'] != REV or cfg['author_test_used'] is not False or
            cfg['target_sample_rate'] != 16000 or cfg['seconds'] != 4 or
            cfg['label_mapping'] != {'source_fake_0':'project_fake_1','source_real_1':'project_real_0'}):
        raise ValueError('Не совпали SHA, ревизия или настройки пилота №16')
    df = pd.read_csv(path, float_precision='round_trip')
    if (not df.dataset_revision.eq(REV).all() or not df.audio_path.str.startswith('data/train-').all()
            or not df.label.map(arad.PROJECT_LABELS).equals(df.label_id)
            or any(df[k].duplicated().any() for k in ['sample_id','segment_id','audio_path','content_sha256'])
            or df.groupby(['split','label']).size().to_dict() != {
                (s,l):n for s,n in [('train',1600),('validation',400)] for l in ['real','fake']}):
        raise ValueError('Неверное разбиение, дубли или классы')
    return df


def derive(df, work, minimum):
    if not 0 <= minimum <= 3:
        raise ValueError('Порог вне диапазона 0–3 с')
    work.mkdir(exist_ok=True, parents=True)
    groups = df.groupby(['split','label']).duration_sec
    print(pd.DataFrame({f'< {t} с':groups.apply(lambda x: (x<t).sum()) for t in (.25,.5,1,2)}))
    short = df.duration_sec < minimum
    print('Исключения и остаток', pd.crosstab([df.split,df.label], short.rename('исключено')))
    kept = df[~short].sort_values('segment_id')
    if set(kept.groupby(['split','label']).groups) != set(groups.groups):
        raise ValueError('После фильтрации исчез класс')
    if short[df.split.eq('validation')].any():
        print('Изменился состав validation. Это отдельная конфигурация эксперимента.')
    for name, data in [('derived_manifest',kept),('excluded',df[short])]:
        data.to_csv(work / (name+'.csv'), index=False, lineterminator='\n')
    fig, ax = plt.subplots()
    for label,g in df.groupby('label'):
        ax.hist(g.duration_sec,bins=np.linspace(0,3,31),alpha=.55,label=label)
    ax.axvline(minimum,color='black')
    ax.set(xlabel='Длительность, с',ylabel='Записи',title='Пилот до фильтрации')
    ax.legend()
    fig.savefig(work/'duration.png')
    plt.show()
    plt.close(fig)
    return kept, dict(revision=REV, original=PILOT, minimum=minimum,
                      derived=file_sha256(work/'derived_manifest.csv'), model_revision=MODEL_REV)


def audio_loaders(root, frame, batch, author=False):
    """Один проход по Parquet. Короткие волны хранятся только в RAM."""
    split = 'test' if author else 'train'
    if set(frame.split) != ({'test'} if author else {'train','validation'}):
        raise ValueError('Неверные split')
    wanted = frame.set_index('audio_path',verify_integrity=True).to_dict('index')
    rows = {s:[] for s in sorted(frame.split.unique())}
    for _, path, i, raw in tqdm(arad.parquet_rows(root,splits=(split,)),desc='Проверка WAV'):
        row = wanted.pop(f'{path}#row={i}',None)
        if row is None:
            continue
        payload = arad.read_audio_bytes(raw['audio'])
        label, target = arad.normalize_label(raw['label'], arad.SOURCE_LABELS)
        wave, rate, channels = arad.decode_audio(payload)
        if (sha256(payload).hexdigest()!=row['content_sha256'] or (label,target)!=(row['label'],row['label_id'])
                or rate!=16000 or channels!=1 or len(wave)>64000
                or len(wave)!=round(row['duration_sec']*rate)):
            raise ValueError(row['sample_id'])
        rows[row['split']].append((wave,target,row['sample_id']))
    if wanted:
        raise ValueError('Не все записи найдены в Parquet')
    return {s:DataLoader(data,batch_size=batch,collate_fn=collate) for s,data in rows.items()}


def collate(rows):
    windows = [arad.waveform_window(w,16000,0) for w,_,_ in rows]
    return (torch.from_numpy(np.stack([w for w,_ in windows])),
            torch.from_numpy(np.stack([m for _,m in windows])),
            torch.tensor([float(y) for _,y,_ in rows]),[name for _,_,name in rows])


def pooled(model, wave, mask):
    # Для <400 отсчётов нет полного кадра XLS-R. Оставляем один кадр с padding,
    # сохраняя реальную входную маску и отмечая это в прогнозах.
    model.encoder.eval()
    with torch.no_grad():
        encoder_mask = mask.clone()
        encoder_mask[:, :400] = True
        hidden = model.encoder(wave,attention_mask=encoder_mask.long()).last_hidden_state
        lengths = model.encoder._get_feat_extract_output_lengths(mask.sum(1)).clamp_min(1)
        valid = torch.arange(hidden.size(1),device=wave.device)[None,:] < lengths[:,None]
        return masked_mean(hidden,valid)


def smoke(model, loader):
    device = next(model.parameters()).device
    x,m,y,_ = next(iter(loader))
    model.zero_grad(set_to_none=True)
    z = model.head(pooled(model,x.to(device),m.to(device))).flatten()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(z,y.to(device))
    loss.backward()
    if not torch.isfinite(loss) or not all(p.grad is not None and torch.isfinite(p.grad).all()
                                           for p in model.head.parameters()):
        raise ValueError('Ошибка градиента')
    print(x.shape,m.shape,z.shape,loss.item(), 'GPU МиБ',torch.cuda.max_memory_allocated()/2**20)
    model.zero_grad(set_to_none=True)


def features(model, loader):
    device = next(model.parameters()).device
    xs,ys,ids,lengths = [],[],[],[]
    for x,m,y,names in tqdm(loader,desc='Frozen XLS-R'):
        xs.append(pooled(model,x.to(device),m.to(device)).cpu())
        ys.append(y)
        ids.extend(names)
        lengths.extend(m.sum(1).tolist())
    return torch.cat(xs),torch.cat(ys),ids,lengths


def score(head, data, threshold):
    x,y,ids,lengths = data
    head.eval()
    with torch.no_grad():
        logits = head(x.to(next(head.parameters()).device)).flatten().cpu()
    s = logits.sigmoid().numpy()
    pred = (s>=threshold).astype(int)
    metrics = binary_metrics(y.numpy(),s,threshold)
    metrics['roc_auc'] = float(roc_auc_score(y,s))
    metrics.update(zip(['tn','fp','fn','tp'],map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())))
    metrics['loss'] = torch.nn.functional.binary_cross_entropy_with_logits(logits,y).item()
    return metrics,pd.DataFrame(dict(sample_id=ids,label=y.numpy(),fake_score=s,prediction=pred,
                                     valid_samples=lengths,padded_frame=np.array(lengths)<400))

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_path(base, name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name):
        raise ValueError('Недопустимое имя эксперимента')
    return base/'training_arad_xlsr_v1'/'runs'/name


class Run:
    """Источник восстановления — малые снимки эпох с отдельной квитанцией SHA."""

    def __init__(self, path, work, config, identity, commit):
        config.validate()
        self.path, self.work, self.cfg = Path(path), Path(work), config
        self.identity, self.commit = identity, commit

    def write(self, name, data):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode()
        return publish_verified(lambda p: p.write_bytes(data), self.path/name, self.work)

    def load(self, name, receipt):
        p = self.path/name
        if p.stat().st_size != receipt['bytes'] or file_sha256(p) != receipt['sha256']:
            raise ValueError(f'Повреждён {name}. Проверьте резервные снимки epochs.')
        state = torch.load(p, map_location='cpu', weights_only=False)
        old, new = state['config'].copy(), asdict(self.cfg)
        old.pop('epochs')
        new.pop('epochs')
        n = state['epoch']
        history = state['history']
        best = max(history, key=lambda r: r['f1'])
        if (old != new or state['identity'] != self.identity or n > self.cfg.epochs
                or n != receipt['epoch'] or n != len(history) or n != history[-1]['epoch']
                or state['best_epoch'] != best['epoch'] or state['best_f1'] != best['f1']):
            raise ValueError('Несовместимые данные, эпоха или параметры. Выберите новый EXPERIMENT_NAME.')
        return state

    def snapshot(self, n):
        prefix = f'epochs/{n:04d}'
        receipt = json.loads((self.path/(prefix+'.json')).read_text())
        if receipt['epoch'] != n:
            raise ValueError('Неверный номер резервной эпохи')
        return self.load(prefix+'.pth', receipt), receipt

    def aliases(self, state):
        meta = {}
        for name, n in [('best_model', state['best_epoch']), ('last_checkpoint', state['epoch'])]:
            _, receipt = self.snapshot(n)
            dest = self.path/(name+'.pth')
            if not dest.exists() or file_sha256(dest) != receipt['sha256']:
                self.write(dest.name, (self.path/f'epochs/{n:04d}.pth').read_bytes())
            self.load(dest.name, receipt)
            meta[name] = receipt
        self.write('training_history.json', state['history'])
        self.write('training_history.csv', pd.DataFrame(state['history']).to_csv(index=False).encode())
        self.write('training_config.json', state['config'])
        self.write('manifest_identity.json', self.identity)
        self.write('training_progress.json', {k:state[k] for k in ['epoch','best_epoch','best_f1','stale','commit']})
        self.write('checkpoint_metadata.json', meta)

    def inspect(self, repair=False):
        if not self.path.exists():
            return None
        records = sorted((self.path/'epochs').glob('*.json'))
        if not records:
            raise ValueError('Нет подтверждённой эпохи. Проверьте каталог или задайте новое имя.')
        if [int(p.stem) for p in records] != list(range(1,len(records)+1)):
            raise ValueError('Пропущена квитанция эпохи. Дождитесь синхронизации Drive.')
        state, last = self.snapshot(int(records[-1].stem))
        _, best = self.snapshot(state['best_epoch'])
        progress = self.path/'training_progress.json'
        if progress.exists() and json.loads(progress.read_text())['epoch'] > state['epoch']:
            raise ValueError('Drive ещё не показал последний снимок. Восстановление остановлено.')
        if repair:
            self.aliases(state)
        meta = json.loads((self.path/'checkpoint_metadata.json').read_text())
        if meta != dict(best_model=best, last_checkpoint=last):
            raise ValueError('Метаданные устарели. Проверьте снимки и включите REPAIR_ALIASES.')
        self.load('last_checkpoint.pth', last)
        self.load('best_model.pth', best)
        if json.loads((self.path/'training_history.json').read_text()) != state['history']:
            raise ValueError('История повреждена. Используйте REPAIR_ALIASES.')
        return state

    def best(self, model):
        state = self.inspect()
        if state is None:
            raise FileNotFoundError(self.path)
        receipt = json.loads((self.path/'checkpoint_metadata.json').read_text())['best_model']
        best = self.load('best_model.pth', receipt)
        if encoder_digest(model.encoder) != self.identity['encoder_sha256']:
            raise ValueError('Изменился энкодер')
        model.head.load_state_dict(best['head'])
        model.eval()
        return best, receipt

    def save(self, state, head, validation):
        prefix = f"epochs/{state['epoch']:04d}"
        if (self.path/(prefix+'.json')).exists():
            raise FileExistsError(prefix)

        def writer(p):
            torch.save(state, p)
            torch.load(p, map_location='cpu', weights_only=False)

        path = self.path/(prefix+'.pth')
        sha = publish_verified(writer, path, self.work)
        receipt = dict(epoch=state['epoch'], sha256=sha, bytes=path.stat().st_size)
        saved = self.load(path.relative_to(self.path), receipt)
        head.load_state_dict(saved['head'])
        if score(head, validation, self.cfg.threshold)[0]['f1'] != state['history'][-1]['f1']:
            raise ValueError('F1 после загрузки не совпал')
        self.write(prefix+'.json', receipt)
        self.aliases(state)


    def fit(self, model, loaders, *, resume=True, new=False, limit=None):
        cfg = self.cfg
        if self.path.exists() and (new or not resume):
            raise FileExistsError('Для нового запуска нужно уникальное имя')
        if set(loaders) != {'train','validation'} or cfg.mode != 'frozen' or any(
                p.requires_grad for p in model.encoder.parameters()):
            raise ValueError('Требуются frozen и только train/validation')
        if encoder_digest(model.encoder) != self.identity['encoder_sha256']:
            raise ValueError('Не совпал энкодер')
        state = self.inspect()
        start = state['epoch'] if state else 0
        if start >= cfg.epochs or (state and state['stale'] >= cfg.patience):
            return state['history']
        if limit is not None and limit < 1:
            raise ValueError('Лимит должен быть положительным')
        if file_sha256(self.work/'derived_manifest.csv') != self.identity['derived']:
            raise ValueError('Изменился производный CSV. Повторите подготовку данных.')
        train, valid = (features(model, loaders[s]) for s in ('train','validation'))
        if set(train[2]) & set(valid[2]):
            raise ValueError('Пересечение выборок')
        head = model.head
        device = next(head.parameters()).device
        opt = torch.optim.AdamW(head.parameters(), lr=cfg.head_lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', patience=2)
        history, stale, best, best_n = [], 0, -1., 0
        seed_all(cfg.seed)
        if state:
            head.load_state_dict(state['head'])
            opt.load_state_dict(state['optimizer'])
            sched.load_state_dict(state['scheduler'])
            history, stale, best, best_n = (state[k] for k in ['history','stale','best_f1','best_epoch'])
            torch.set_rng_state(state['rng'])
            random.setstate(state['python'])
            np.random.set_state(state['numpy'])
            if device.type == 'cuda' and state['cuda'] is not None:
                torch.cuda.set_rng_state_all(state['cuda'])
        else:
            self.path.mkdir(parents=True, exist_ok=False)
        for filename in ['derived_manifest.csv','excluded.csv','duration.png']:
            if (self.work/filename).exists():
                self.write(filename, (self.work/filename).read_bytes())
        batches = DataLoader(TensorDataset(*train[:2]), batch_size=cfg.batch_size, shuffle=True)
        for n in range(start+1, min(cfg.epochs,start+(limit or cfg.epochs))+1):
            tick = time.monotonic()
            head.train()
            opt.zero_grad(set_to_none=True)
            total = 0.
            bar = tqdm(batches, desc=f'Эпоха {n}/{cfg.epochs}')
            for i,(x,y) in enumerate(bar):
                z = head(x.to(device)).flatten()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(z,y.to(device),reduction='sum')
                if not torch.isfinite(loss):
                    raise ValueError('Неконечный loss')
                first = (i//cfg.accumulation)*cfg.accumulation*cfg.batch_size
                (loss/min(cfg.accumulation*cfg.batch_size,len(train[1])-first)).backward()
                if (i+1)%cfg.accumulation == 0 or i+1 == len(batches):
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                total += loss.item()
                bar.set_postfix(loss=loss.item()/len(y))
            metrics,_ = score(head,valid,cfg.threshold)
            f1 = metrics['f1']
            sched.step(f1)
            if f1 > best:
                best,best_n,stale = f1,n,0
            else:
                stale += 1
            row = dict(epoch=n,train_loss=total/len(train[1]),validation_loss=metrics.pop('loss'),
                       seconds=time.monotonic()-tick,gpu_mib=torch.cuda.max_memory_allocated()/2**20,
                       best_epoch=best_n,**metrics)
            history.append(row)
            self.save(dict(epoch=n,history=history,best_epoch=best_n,best_f1=best,stale=stale,
                           config=asdict(cfg),identity=self.identity,commit=self.commit,
                           head=head.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                           rng=torch.get_rng_state(),python=random.getstate(),numpy=np.random.get_state(),
                           cuda=torch.cuda.get_rng_state_all() if device.type=='cuda' else None),head,valid)
            print('Сохранено и проверено',row)
            if stale >= cfg.patience:
                break
        return history


def plot_history(run):
    df = pd.DataFrame(run.inspect()['history']).set_index('epoch')
    fig, axes = plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for ax, cols in zip(axes.flat,[['train_loss','validation_loss'],['accuracy'],['f1','eer'],['precision','recall']]):
        df[cols].plot(ax=ax,marker='o',xlabel='Эпоха')
    fig.savefig(run.work/'history.png')
    run.write('history.png',(run.work/'history.png').read_bytes())
    plt.show()
    plt.close(fig)


def evaluate(run, model, loader, split):
    best, receipt = run.best(model)
    if split == 'test':
        last = run.inspect()
        if last['epoch'] < run.cfg.epochs and last['stale'] < run.cfg.patience:
            raise ValueError('Выбор модели ещё не завершён')
    metrics, pred = score(model.head, features(model,loader), run.cfg.threshold)
    if split == 'validation' and metrics['f1'] != best['best_f1']:
        raise ValueError('Повторный Validation F1 не совпадает с историей')
    out = run.path/'evaluations'/split/uuid4().hex
    out.mkdir(parents=True)
    pred.to_csv(out/'predictions.csv',index=False)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    config = dict(split=split,checkpoint=receipt,commit=run.commit,identity=run.identity,
                  threshold=run.cfg.threshold,short_frames=int(pred.padded_frame.sum()))
    (out/'evaluation_config.json').write_text(json.dumps(config,indent=2))
    fig,ax = plt.subplots(1,3,figsize=(13,4),layout='constrained')
    fpr,tpr,_ = roc_curve(pred.label,pred.fake_score)
    ax[0].plot(fpr,tpr)
    ax[0].set(title='ROC',xlabel='FPR',ylabel='TPR')
    ConfusionMatrixDisplay.from_predictions(pred.label,pred.prediction,display_labels=['REAL','FAKE'],
                                            ax=ax[1],colorbar=False)
    ax[1].set(xlabel='Прогноз',ylabel='Класс')
    for label,g in pred.groupby('label'):
        ax[2].hist(g.fake_score,bins=np.linspace(0,1,21),alpha=.6,label=['REAL','FAKE'][int(label)])
    ax[2].set(xlabel='FAKE-score',ylabel='Записи')
    ax[2].legend()
    fig.savefig(out/'evaluation.png')
    plt.show()
    plt.close(fig)
    summary = [f"# ArAD {split}, эпоха {best['epoch']}",f"SHA-256 {receipt['sha256']}",
               f"Один дополненный кадр для записей короче 25 мс — {config['short_frames']}.",
               'Разделение по дикторам и перенос на русскую речь не подтверждены.']
    summary.extend(f'- {k} = {v}' for k,v in metrics.items())
    (out/'summary.md').write_text('\n\n'.join(summary),encoding='utf-8')
    (out/'checksums.json').write_text(json.dumps({p.name:file_sha256(p) for p in out.iterdir()},indent=2))
    print(out,metrics)
    return out


def author_loader(root, reports, pilot, batch):
    path = reports/'arad_metadata.csv'
    if file_sha256(path) != META:
        raise ValueError('Не совпал SHA метаданных №15')
    df = pd.read_csv(path,float_precision='round_trip')
    test = df[df.split.eq('test')]
    if len(test)!=3913 or set(test.content_sha256) & set(pilot.content_sha256):
        raise ValueError('Неверный состав test')
    return audio_loaders(root,test,batch,author=True)['test']
