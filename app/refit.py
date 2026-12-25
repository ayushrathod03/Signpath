"""Refitting the word model with your own recordings, in a SEPARATE process.

Training the classifier takes a lot of CPU. Done inside the app it competed with
the camera and made the video lag, so it now runs in its own process, and the
result is saved (models/word_sign_mine.joblib) so it is not repeated at every start.
"""


def single_thread(model):
    """Predict with one CPU thread so the camera keeps the other cores."""
    try:
        params = model.get_params()
        model.set_params(**{k: 1 for k in params if k == "n_jobs" or k.endswith("__n_jobs")})
    except Exception:  # noqa: BLE001
        pass
    return model


def fit_model(model, X, y):
    model.fit(X, y)
    return single_thread(model)
