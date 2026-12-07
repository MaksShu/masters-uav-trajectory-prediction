import pytest
from experiments.kaggle.tracking import iou, match_frame_for_evaluation, extract_tracks


def row(x=0, frame=0, video="v"):
    return dict(
        x=x, y=0, x1=x - 5, y1=-5, x2=x + 5, y2=5, frame_index=frame, video_id=video
    )


def test_iou_known():
    assert iou([0, 0, 2, 2], [1, 0, 3, 2]) == pytest.approx(1 / 3)
    assert iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0


def test_one_to_one_and_missing():
    result = match_frame_for_evaluation([row(0), row(1)], [row(0), row(100)])
    assert len(result["matches"]) == 1
    assert result["unmatched_reference"] == [1]
    assert len(result["unmatched_observed"]) == 1


def test_nearest_rejects_different_frame_video_distance():
    result = match_frame_for_evaluation(
        [row(0)],
        [row(0, frame=1), row(0, video="other"), row(100)],
        method="nearest",
        max_distance_px=10,
    )
    assert result["matches"] == []


def test_inputs_unchanged_and_nearest_score():
    observed, reference = [row(3)], [row(0)]
    assert (
        match_frame_for_evaluation(observed, reference, method="nearest")["matches"][0][
            "score"
        ]
        == 3
    )
    assert observed[0]["x"] == 3 and reference[0]["x"] == 0


def test_missing_weights_no_download(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_tracks(
            "unused.zip", "unused.csv", tmp_path / "missing.pt", tmp_path / "out.csv"
        )
    assert not (tmp_path / "out.csv").exists()
