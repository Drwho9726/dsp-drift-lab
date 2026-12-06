import numpy as np
import pytest

from dsp_drift_lab.classifiers import (
    ShrinkageLDA,
    Standardizer,
    accuracy,
    train_reference_classifier,
)


def _three_class_data(seed: int = 0):
    rng = np.random.default_rng(seed)
    means = np.array([[-4.0, 0.0], [0.0, 4.0], [4.0, 0.0]])
    X = np.vstack([means[index] + rng.normal(0.0, 0.5, (100, 2)) for index in range(3)])
    y = np.repeat([1, 2, 3], 100)
    return X, y


def test_standardizer_has_zero_mean_and_unit_std() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(3.0, 2.0, size=(200, 4))
    standardizer = Standardizer.fit(X)
    transformed = standardizer.transform(X)
    assert np.allclose(transformed.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(transformed.std(axis=0), 1.0, atol=1e-12)


def test_lda_classifies_separated_clusters() -> None:
    X, y = _three_class_data()
    model = ShrinkageLDA(shrinkage=0.1).fit(X, y)
    prediction = model.predict(X)
    assert accuracy(y, prediction) > 0.95
    assert model.classes_.tolist() == [1, 2, 3]


def test_lda_score_for_class() -> None:
    X, y = _three_class_data()
    model = ShrinkageLDA().fit(X, y)
    scores = model.predict_score_for(X, 2)
    assert scores.shape == (X.shape[0],)
    assert float(scores[y == 2].mean()) > float(scores[y != 2].mean())


def test_train_reference_classifier() -> None:
    X, y = _three_class_data()
    standardizer, model = train_reference_classifier(X, y)
    transformed = standardizer.transform(X)
    assert accuracy(y, model.predict(transformed)) > 0.95


def test_classifier_input_validation() -> None:
    with pytest.raises(ValueError):
        ShrinkageLDA(shrinkage=1.5)
    with pytest.raises(ValueError):
        ShrinkageLDA().fit(np.zeros((5, 3)), np.ones(5))
    with pytest.raises(RuntimeError):
        ShrinkageLDA().predict(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        Standardizer.fit(np.zeros((1, 3)))
    with pytest.raises(ValueError):
        accuracy([1, 2], [1])
