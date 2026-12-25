# SignPath

SignPath is a web app that recognizes sign language letters and word signs from a webcam in real time.

**Authors:** SriHarsha Rao Ramaraju and Ayush Rathod

## Datasets
- Letters: Kaggle Alphabet dataset
- Word signs: Microsoft Citizen dataset

## Setup (Windows)
1. Install Python 3.12 or 3.11 (3.13 does not work with MediaPipe).
2. Double-click `start.bat` once. The first run creates the Python environment and installs the packages. Close it when it finishes.
3. Download the two datasets. They are not included in this repository.

## Train the models
The trained models are not included, so train them once before using the app.

1. **Letters:** run `train_letter_model.bat` and choose the Kaggle Alphabet dataset folder.
2. **Word signs (20 common signs):** run `train_word_model.bat` and choose the Microsoft Citizen dataset folder.
3. **All word signs (optional, takes many hours):** run `extract_word_features.bat`, then `train_full_word_model.bat`.

The models are saved in the `models/` folder.

## Run
Double-click `start.bat`. The browser opens at http://127.0.0.1:8001. A webcam is required.

## Online version
`docs/` is a version of SignPath that runs entirely in the visitor's browser, published with GitHub Pages. The camera picture never leaves the visitor's device, and no server is needed.

- `docs/recognizer.js` is a port of the recognition code in `app/`. Change both together.
- `docs/models/` holds small versions of the trained models. To make them again after training, double-click `prepare_online_models.bat`.
- Dataset photos and videos are not published. The online version shows drawings and written descriptions instead, and has no "Record my version".
- `docs/vendor/mediapipe/` is Google's MediaPipe (Apache License 2.0).

To try it on your computer, run `python -m http.server 8080 --directory docs` and open http://localhost:8080.

## Project layout
- `app/` is the Python backend (server and word sign logic)
- `web/` is the frontend (HTML, CSS and JavaScript)
- `train_*.py` and `extract_word_features.py` are the training scripts
