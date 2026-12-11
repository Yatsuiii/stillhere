import numpy as np
import encode


def synth(seed=0, n=120, d=40, v=30, noise=1.0, stories=12):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)); W = rng.standard_normal((d, v)) * 0.5
    Y = X @ W + noise * rng.standard_normal((n, v))
    g = np.repeat(np.arange(stories), n // stories).astype(str)
    return X, Y, g


def test_recovers_real_signal():
    X, Y, g = synth()
    assert encode.subject_score(X, Y, g) > 0.5


def test_unrelated_features_score_near_zero():
    X, Y, g = synth(); X2 = np.random.default_rng(5).standard_normal(X.shape)
    assert abs(encode.subject_score(X2, Y, g)) < 0.15  # was -0.15 under the pooled score, see PREREG 9


def test_shuffled_rows_score_near_zero():
    X, Y, g = synth(); Y = Y[np.random.default_rng(1).permutation(len(Y))]
    assert abs(encode.subject_score(X, Y, g)) < 0.15


def test_scale_and_constant_do_not_matter():
    X, Y, g = synth()
    a = encode.subject_score(X, Y, g); b = encode.subject_score(X * 10 + 3, Y, g)
    assert abs(a - b) < 1e-6


def test_constant_feature_does_not_crash():
    X, Y, g = synth(); X[:, 0] = 1.0
    assert np.isfinite(encode.subject_score(X, Y, g))


def test_story_leakage_is_blocked():
    # features equal to the story id: a model that can see the story at test time would score high; grouped folds must not
    n, v, stories = 120, 30, 12
    rng = np.random.default_rng(2)
    g = np.repeat(np.arange(stories), n // stories).astype(str)
    story_signal = rng.standard_normal((stories, v))
    Y = story_signal[np.repeat(np.arange(stories), n // stories)] + 0.1 * rng.standard_normal((n, v))
    X = np.eye(stories)[np.repeat(np.arange(stories), n // stories)]       # one-hot story
    assert encode.subject_score(X, Y, g) < 0.2
