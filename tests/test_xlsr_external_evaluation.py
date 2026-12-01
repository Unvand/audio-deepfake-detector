"""Синтетические проверки внешней оценки; реальные записи и XLS-R 300M не нужны."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")
pytest.importorskip("tensorboard")

from audio_deepfake_detector.src import xlsr_external_evaluation as external
from audio_deepfake_detector.src.xlsr_training import XLSRConfig
from scripts.build_vkr_report import append_summary, attach_evaluation_figures


class SmallDetector(torch.nn.Module):
    def forward(self, waveform, attention_mask):
        assert attention_mask.dtype == torch.bool
        assert waveform.shape == attention_mask.shape
        valid = (waveform * attention_mask).sum(1) / attention_mask.sum(1)
        return valid * 5


@pytest.fixture
def inputs(tmp_path):
    root = tmp_path / "private"; (root / "input" / "REAL" / "FriendA").mkdir(parents=True)
    (root / "input" / "FAKE" / "FriendA").mkdir(parents=True)
    sf.write(root / "input" / "REAL" / "FriendA" / "a.wav", np.full(8_000, -.2), 16_000)
    sf.write(root / "input" / "FAKE" / "FriendA" / "b.wav", np.full((72_000, 2), .2), 24_000)
    return root


def test_audio_resample_segment_mask(inputs):
    config = XLSRConfig()
    short = external.audio_segments(inputs / "input/REAL/FriendA/a.wav", config)
    assert len(short) == 1 and short[0][0].shape == (64_000,)
    assert short[0][1].sum() == 8_000
    long = external.audio_segments(inputs / "input/FAKE/FriendA/b.wav", config)
    assert len(long) == 1 and long[0][1].sum() == 48_000
    scores = external.infer_file(SmallDetector(), inputs / "input/REAL/FriendA/a.wav", config,
                                 torch.device("cpu"), batch_size=1)
    assert len(scores) == 1 and 0 <= scores[0] <= 1


def test_checkpoint_validation_without_download(tmp_path, monkeypatch):
    checkpoint = tmp_path / "best_model.pth"
    config = XLSRConfig()
    torch.save({"config": vars(config), "model": SmallDetector().state_dict(), "epoch": 11}, checkpoint)
    monkeypatch.setattr(external.XLSRDetector, "from_pretrained", lambda _cfg: SmallDetector())
    model, loaded, state, sha, device = external.load_external_model(checkpoint, torch.device("cpu"))
    assert isinstance(model, SmallDetector) and not model.training
    assert loaded.threshold == config.threshold and state["epoch"] == 11
    assert sha == external.sha256_file(checkpoint) and device.type == "cpu"
    torch.save({"config": vars(replace(config, seconds=3.0)), "model": {}, "epoch": 11}, checkpoint)
    with pytest.raises(ValueError, match="16 кГц / 4 с"):
        external.load_external_model(checkpoint, torch.device("cpu"))


def test_comparison_strict_identity_and_paired_counts(inputs, tmp_path):
    scanned, errors = external.scan_external_files(inputs)
    assert errors.empty
    private = external.anonymize_files(scanned)
    xlsr = pd.DataFrame({"file_id": private.file_id, "speaker_id": private.speaker_id,
                         "true_label": private.true_label, "true_class": private.true_class,
                         "fake_score": [.2, .8], "predicted_label": [0, 1], "correct": [True, True]})
    cnn = private[["source_file_id", "relative_path", "true_label"]].copy()
    cnn["fake_score"] = [.8, .8]; cnn["predicted_label"] = [1, 1]
    folder = tmp_path / "cnn"; folder.mkdir()
    cnn.to_csv(folder / "file_predictions.csv", index=False)
    (folder / "evaluation_config.json").write_text(json.dumps({"threshold": .5,
        "input_sha256": dict(zip(private.relative_path, private.sha256, strict=True))}))
    pair = external.compare_with_cnn(xlsr, private, folder)
    assert external.comparison_counts(pair) == {"both_correct": 1, "both_wrong": 0,
                                                 "only_cnn_wrong": 1, "only_xlsr_wrong": 0}
    assert external.safe_metrics(xlsr, .5)["f1"] == 1
    wrong = json.loads((folder / "evaluation_config.json").read_text())
    wrong["input_sha256"][private.relative_path.iloc[0]] = "changed"
    (folder / "evaluation_config.json").write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="изменились"):
        external.compare_with_cnn(xlsr, private, folder)


def test_inference_save_anonymity_and_checkpoint_immutable(inputs, tmp_path):
    checkpoint = tmp_path / "best_model.pth"; checkpoint.write_bytes(b"mock-checkpoint")
    checksum = external.sha256_file(checkpoint)
    model = SmallDetector()
    before = {key: value.clone() for key, value in model.state_dict().items()}
    def loader(_path):
        return model, XLSRConfig(), {"epoch": 11}, checksum, torch.device("cpu")
    scanned, _ = external.scan_external_files(inputs)
    cnn_run = tmp_path / "cnn_previous"; cnn_run.mkdir()
    previous = scanned[["source_file_id", "relative_path", "true_label"]].copy()
    previous["fake_score"] = [.8, .8]
    previous["predicted_label"] = [1, 1]
    previous.to_csv(cnn_run / "file_predictions.csv", index=False)
    (cnn_run / "evaluation_config.json").write_text(json.dumps({"threshold": .5,
        "input_sha256": dict(zip(scanned.relative_path, scanned.sha256, strict=True))}))
    result = external.run_external(checkpoint, inputs, cnn_run=cnn_run,
                                   batch_size=1, model_loader=loader)
    assert result["config"]["n_files"] == 2
    assert result["config"]["n_segments"] == 2
    assert result["metrics"]["file"]["accuracy"] == 1
    assert external.sha256_file(checkpoint) == checksum
    assert all(torch.equal(before[key], value) for key, value in model.state_dict().items())
    output = external.save_results(result, tmp_path / "output")
    assert (output / "plots/xlsr_confusion.png").exists()
    assert (output / "plots/cnn_confusion.png").exists()
    assert (output / "model_comparison.csv").exists()
    assert (output / "segment_predictions.csv").exists()
    assert external.save_results(result, tmp_path / "output") != output
    for path in output.rglob("*"):
        if path.is_file() and path.suffix != ".png":
            assert "FriendA" not in path.read_text()


def test_gpu_inference_when_available(inputs):
    if not torch.cuda.is_available():
        pytest.skip("CUDA недоступна в тестовой среде")
    model = SmallDetector().cuda()
    scores = external.infer_file(model, inputs / "input/REAL/FriendA/a.wav", XLSRConfig(),
                                 torch.device("cuda"), batch_size=1)
    assert len(scores) == 1


def test_report_figures_can_be_added_after_real_run(tmp_path):
    source = tmp_path / "run" / "evaluation_summary.md"
    (source.parent / "plots").mkdir(parents=True)
    (source.parent / "plots" / "xlsr_confusion.png").write_bytes(b"synthetic-plot")
    summary = "# Внешнее диагностическое сравнение XLS-R и CNN\n\n![XLS-R](plots/xlsr_confusion.png)\n"
    prepared = attach_evaluation_figures(summary, source, tmp_path)
    assert "(vkr_external_" in prepared
    assert len(list(tmp_path.glob("vkr_external_*.png"))) == 1
    journal = append_summary("# Журнал\n", prepared)
    assert append_summary(journal, prepared) == journal
