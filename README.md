# Weapon Threat Detection

A real-time security camera that detects a handgun **and** checks whether the person holding it is aiming, so it only alarms on an actual threat.

![Live demo: DANGER triggered](docs/demo.jpg)

*Live test: gun detected (70%), extended arm classified as a threat, score 8/8 → alarm.*

## How it works

```mermaid
flowchart LR
    A[Camera frame] --> B[YOLOv8 pistol detector]
    A --> C[YOLOv8 pose]
    B --> D[Person closest to the gun]
    C --> D
    D --> E[Arm angle > 150°?]
    E -->|yes| F[DANGER + alarm]
```

1. A **custom-trained YOLOv8** model finds the gun (+5 points if confidence > 0.7).
2. **YOLOv8-pose** finds people; the one closest to the gun is the holder.
3. If their **shoulder–elbow–wrist angle is above 150°** (arm extended, aiming), +3 points.
4. At **8 points** the system marks DANGER and sounds an alarm.

## Results

Trained on 2,666 images, tested on 446 held-out images ([Pistols dataset](https://universe.roboflow.com/joseph-nelson/pistols), University of Granada).

| Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Speed |
|---|---|---|---|---|
| 0.83 | 0.73 | **0.81** | 0.55 | ~15 ms/frame (GPU) |

![Training curves](docs/results.png)

## Run it

```bash
pip install -r requirements.txt
cd "Security System"
python main.py          # webcam demo, press q to quit
python main.py --train  # retrain (needs the dataset)
```

## Limitations & next steps

- Trained mostly on studio photos; real CCTV footage will be harder.
- About 1 in 4 guns is missed (recall 0.73).
- One angle rule can't tell aiming from pointing a phone. Next: a small classifier on all pose keypoints, and tracking across frames.
- Planned: a motor that turns the camera toward the gun (Arduino, prototype in `main.py`).

---

AI assistance was used for the HUD overlay and parts of the NumPy math; the pipeline, threat logic, dataset and training are my own.
**Amal Qasim Hasan** · AI & Robotics Engineering, Al-Nahrain University
