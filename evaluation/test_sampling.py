import sys
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

import test_video_mme_v2 as runner


def test_fps_overrides_nframe_for_cached_frames(tmp_path):
    with patch('decord.VideoReader') as reader:
        video = reader.return_value
        video.__len__.return_value = 8
        video.get_avg_fps.return_value = 4
        video.__getitem__.return_value.asnumpy.return_value = np.zeros((2, 2, 3), dtype=np.uint8)

        fixed, _, _ = runner.extract_frames('clip.mp4', nframe=2, cache_dir=tmp_path)
        timed, _, _ = runner.extract_frames('clip.mp4', nframe=2, fps=1.0, cache_dir=tmp_path)
        fps_only, _, _ = runner.extract_frames('clip.mp4', fps=1.0, cache_dir=tmp_path)

    assert set(fixed).isdisjoint(timed)
    assert timed == fps_only


@pytest.mark.parametrize('args, suffix, answer', [
    ([], '64frame', 'A'),
    (['--fps', '1'], '1.0fps', 'B'),
])
def test_resume_uses_sampling_mode(tmp_path, monkeypatch, args, suffix, answer):
    monkeypatch.chdir(tmp_path)
    for mode, prediction in [('64frame', 'A'), ('1.0fps', 'B')]:
        pd.DataFrame({'index': [0], 'prediction': [prediction]}).to_csv(
            f'Video-MME-v2_model_{mode}.tsv', sep='\t', index=False)

    monkeypatch.setitem(sys.modules, 'transformers', None)  # Resume should not load a model.
    monkeypatch.setattr(sys, 'argv', ['runner', '--model', 'model', *args])
    monkeypatch.setattr(pd, 'read_parquet', lambda path: pd.DataFrame({'video_id': ['001']}))
    evaluate = Mock()
    monkeypatch.setattr(runner, 'evaluate', evaluate)
    runner.main()

    data, path = evaluate.call_args.args
    assert path == f'Video-MME-v2_model_{suffix}.tsv'
    assert data['prediction'].tolist() == [answer]
