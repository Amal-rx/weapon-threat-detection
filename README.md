# Weapon Threat Detection — YOLOv8 + Pose Estimation

A real-time security-camera system that doesn't just detect a handgun — it estimates whether the person holding it is in a **threatening posture**, and only then raises an alarm.

Most weapon detectors fire on any visible gun. This project combines a custom-trained **YOLOv8 pistol detector** with **YOLOv8-pose** keypoints and simple arm geometry, so a holstered or lowered weapon scores lower than an arm extended and aiming.

![Live demo: DANGER triggered](docs/demo.jpg)
*Live webcam test: gun detected (70%), extended-arm posture classified as a threat, score 8/8 → alarm.*

---

## How it works

```mermaid
flowchart LR
    A[Webcam frame] --> B[YOLOv8n pistol detector<br/>custom-trained]
    A --> C[YOLOv8n-pose<br/>17 body keypoints]
    B -->|conf > 0.7| D[Gun box<br/>+5 points]
    C --> E[Person closest<br/>to the gun]
    D --> E
    E --> F[Shoulder–elbow–wrist<br/>angle, both arms]
    F -->|angle > 150°<br/>arm extended| G[+3 points]
    G --> H{Score ≥ 8?}
    H -->|yes| I[DANGER box + alarm]
    H -->|no| J[Normal HUD]
```

1. **Detect the weapon.** A YOLOv8n model fine-tuned on a pistol dataset finds the most confident gun in the frame. Above 0.7 confidence it adds 5 to the threat score.
2. **Find who's holding it.** YOLOv8-pose detects people; the person whose box centre is closest to the gun's centre is treated as the holder.
3. **Read the arm.** For both arms, the angle at the elbow (shoulder–elbow–wrist) is computed with `arctan2`. An angle above 150° means a nearly straight, extended arm — a typical aiming posture — and adds 3 points.
4. **Decide.** Only when the score reaches 8 (gun **and** aiming posture) does the system draw a red `DANGER` box over the gun and sound an alarm. A tactical HUD shows the live score and status either way.

## Results

Detector trained on 2,666 images and evaluated on 446 held-out validation images (single class: `pistol`).

| Metric (validation, final epoch) | Value |
|---|---|
| Precision | 0.829 |
| Recall | 0.731 |
| mAP@0.5 | **0.808** |
| mAP@0.5:0.95 | 0.554 |

Best mAP@0.5:0.95 was 0.562 at epoch 87.

**Speed (live, on GPU):** ~6 ms per frame for the pistol detector (416 px) and ~9 ms for pose (640 px), so the full pipeline runs comfortably in real time. Validation losses flatten after ~60 epochs, so the model isn't heavily overfitting.

<p float="left">
  <img src="docs/results.png" width="62%" />
  <img src="docs/BoxPR_curve.png" width="36%" />
</p>

![Validation predictions](docs/val_batch0_pred.jpg)
*Custom detector on validation images (confidence shown per box).*

Confusion matrix: [`docs/confusion_matrix_normalized.png`](docs/confusion_matrix_normalized.png) · Label distribution: [`docs/labels.jpg`](docs/labels.jpg)

## Training setup

| | |
|---|---|
| Base model | YOLOv8n (COCO-pretrained) |
| Dataset | [Pistols v1 (Roboflow Universe)](https://universe.roboflow.com/joseph-nelson/pistols), from the University of Granada weapons-detection work — public domain |
| Split | 2,666 train / 446 val |
| Image size | 416 × 416 |
| Epochs | 100 (early-stopping patience 15) |
| Batch | 32, single GPU, augmentation on |

## Run it

```bash
git clone https://github.com/amal-rx/weapon-threat-detection.git
cd weapon-threat-detection
pip install -r requirements.txt

cd "Security System"
python main.py            # live webcam demo — press q to quit
python main.py --train    # retrain (needs the dataset, see below)
```

The trained weights (`runs/detect/train/weights/best.pt`) are included. The pose model downloads automatically on first run.

**To retrain:** download the Pistols dataset from Roboflow in YOLO format into `Security System/datasets/`, then use `split_dataset.py` to create the train/val split in `datasets/Final_Prototype/`.

The alarm beep uses `winsound` and only sounds on Windows; everything else is cross-platform.

## Project structure

```
Security System/
├── main.py            # detection + pose + threat scoring loop, training entry point
├── visuals.py         # HUD overlay (grid, score bar, status panel)
├── split_dataset.py   # 80/20 train/val split helper
└── runs/detect/train/
    ├── args.yaml      # exact training configuration
    └── weights/best.pt
docs/                  # figures used in this README
```

## Limitations

- **Domain gap.** The dataset is mostly studio and stock photos. Real CCTV footage (low resolution, odd angles, poor lighting) will perform worse.
- **Recall of 0.73** means roughly 1 in 4 guns in the validation set is missed — not acceptable for a deployed safety system.
- **Simple posture rule.** One elbow-angle threshold can't distinguish aiming from, say, pointing a phone. Only the 3 most confident people are checked.
- **Single frame.** Each frame is judged independently; there's no tracking or temporal smoothing, so the alarm can flicker.

## Next steps

- Motor tracking: rotate the camera toward the gun via an Arduino over serial (prototype code is in `main.py`, currently disabled).
- Train on CCTV-style data and add hard negatives (phones, tools, hands).
- Track people across frames (e.g. ByteTrack) and require the threat to persist for several frames before alarming.
- Replace the angle threshold with a small classifier on the full set of keypoints.

## Notes

AI assistance was used for the HUD overlay (`visuals.py`) and parts of the NumPy geometry; the detection pipeline, threat-scoring logic, dataset preparation and training are my own work.

**Author:** Amal Qasim Hasan — AI & Robotics Engineering, Al-Nahrain University
