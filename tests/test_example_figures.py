import numpy as np

from pi_p.example_figures import clahe_pair, false_negatives, false_positives


def test_clahe_pair_is_twice_as_wide():
    img = np.random.default_rng(0).integers(0, 80, (64, 96, 3), dtype=np.uint8)
    assert clahe_pair(img, 2.0, 8).shape == (64, 192, 3)


def test_unmatched_detection_is_false_positive():
    gt = np.array([[3, 10, 10, 50, 50]], dtype=np.float32)  # cls x1 y1 x2 y2
    good = [10, 10, 50, 50, 0.9, 3]
    wrong_place = [100, 100, 140, 140, 0.8, 3]
    wrong_class = [10, 10, 50, 50, 0.7, 4]
    fps = false_positives(np.array([good, wrong_place, wrong_class], dtype=np.float32), gt)
    assert fps[:, 4].tolist() == np.float32([0.8, 0.7]).tolist()


def test_object_without_detection_is_false_negative():
    gt = np.array([[3, 10, 10, 50, 50], [3, 100, 100, 140, 140]], dtype=np.float32)
    det = np.array([[10, 10, 50, 50, 0.9, 3]], dtype=np.float32)
    assert false_negatives(det, gt).tolist() == [[3, 100, 100, 140, 140]]
