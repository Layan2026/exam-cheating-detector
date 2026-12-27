# Exam Cheating Detector

A desktop app that watches a webcam during an online exam, reads the student's **head pose** and **eye gaze**, and gives a live verdict: *not cheating*, *suspicious* or *cheating*. Built for a university Pattern Recognition course.

![Live demo](docs/demo.gif)

## How it works

1. **Face and landmarks**: dlib finds the face and 68 landmarks in each frame.
2. **Calibration**: for the first ~2 seconds the student looks at the screen, and the app learns their normal head and eye position.
3. **Features**: head pose (forward / right / left / down) and gaze direction (right / left / center), measured against that normal position.
4. **Model**: a classifier turns the two features into a probability of cheating.
5. **Alert**: a short glance is only "suspicious". It becomes an alert when it lasts longer than a limit you set (1 second by default).

The app also warns when more than one face is in the frame, keeps an alerts log, and exports it as CSV.

## Results

Six models, tested on the same 852 rows (80/20 split, `random_state=42`):

| Model | Type | Accuracy | Precision | Recall | F1 | Time per frame (CPU) |
|---|---|---|---|---|---|---|
| SVM | trained from scratch | 0.883 | 1.00 | 0.739 | 0.850 | 1 ms |
| Random Forest | trained from scratch | 0.883 | 1.00 | 0.739 | 0.850 | 4 ms |
| MLP | trained from scratch | 0.883 | 1.00 | 0.739 | 0.850 | 1 ms |
| TabPFN | pretrained | 0.883 | 1.00 | 0.739 | 0.850 | 11.6 s |
| TabICL | pretrained | 0.883 | 1.00 | 0.739 | 0.850 | 22.4 s |
| TabDPT | pretrained | 0.883 | 1.00 | 0.739 | 0.850 | 10.0 s |

![Model comparison tab](docs/model-comparison.png)

**Why are they all the same?** Two features with 4 and 3 values give only 12 possible inputs. In the dataset, 11 of the 12 are always labelled cheating, so every model learns the same rule: anything except "head forward, eyes center" is cheating. The limit is the features, not the model.

The pretrained models are too slow for live video, so their answers for the 12 inputs were computed once and saved in `pretrained_models.json`.

## Run it

```bash
pip install -r requirements.txt
```

Download the dlib landmark model (about 100 MB, not included here), unzip it, and put the `.dat` file next to `cheating_detector_gui.py`:
http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2

```bash
python cheating_detector_gui.py
```

If the camera does not open, change "Camera 0" to "Camera 1" in the window.

## Files

| File | What it is |
|---|---|
| `cheating_detector_gui.py` | The desktop app |
| `cheating_detector_v2.ipynb` | First version of the detector, step by step |
| `Preprocessing.ipynb` | Raw dataset (5,500 rows) to clean dataset (4,259 rows, 2 features + label) |
| `Random_Forest.ipynb`, `MLP.ipynb` | Models trained from scratch (the SVM code is in `cheating_detector_v2.ipynb`) |
| `TabPFN.ipynb`, `TabICL.ipynb`, `tabDPT.py` | Pretrained tabular models |
| `build_pretrained_models.py` | Tests all six models and builds `pretrained_models.json` |
| `Comparison.ipynb` | Compares the saved results |
| `*.pkl` | Trained models used by the app |

## Limits

- About 1 in 4 cheating cases in the test set looks like "forward + center" and is missed.
- It does not detect phones. Someone holding a phone while looking at the screen is not flagged.
- Looking away is not proof of cheating. Precision is 1.00 on this dataset's test rows, not a promise about real exams, so alerts should be reviewed by a person.
- The scores come from the dataset. Accuracy on live webcam video was not measured.

Next step: add features the dataset already has, such as phone presence and hand activity.

## Team

- Layan Elghouti ([@Layan2026](https://github.com/Layan2026))
- Jumana Elghouti
- Salma Maher

## Credits

- Dataset: M. K. Hossen and M. S. Uddin, *Students suspicious behaviors detection dataset for AI-powered online exam proctoring*, Mendeley Data, 2025, [doi:10.17632/39xs8th543.1](https://doi.org/10.17632/39xs8th543.1), CC BY 4.0. `data/Students_head_gaze_encoded.csv` is a processed version of it.
- Face landmarks: [dlib](http://dlib.net). Its 68-point model was trained on the iBUG 300-W dataset, which does not allow commercial use.
