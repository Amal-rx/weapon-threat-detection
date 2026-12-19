from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path

try:
    import winsound  # Windows-only beep
except ImportError:
    winsound = None

BASE_DIR = Path(__file__).resolve().parent


# Note: AI assistance was used for parts of the NumPy geometry (angle/distance math);
# I reviewed and fixed much of it myself.

def train():
    model = YOLO("yolov8n.pt")
    result = model.train(
        data=str(BASE_DIR / "datasets" / "Final_Prototype" / "data.yaml"),
        epochs=100,
        imgsz=416,
        batch=32,
        device=0,
        patience=15,
        augment=True
    )
    print(f"success train, check in the result in here : {result.save_dir}")


from visuals import draw_frame

model1 = YOLO(str(BASE_DIR / "runs" / "detect" / "train" / "weights" / "best.pt"))  # custom pistol detector
model2 = YOLO("yolov8n-pose.pt")  # pretrained pose model (auto-downloaded)

'''
# Planned: rotate a camera mount toward the gun via an Arduino over serial.
import serial

def gun_place(gun_box):
    motor = serial.Serial('COM3', 11055)
    gx1, gy1, gx2, gy2 = gun_box

    if gx1 > 320:
        motor.write(b'L')

    if gx2 > 320:
        motor.write(b'R')
'''
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - \
              np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180:
        angle = 360 - angle
    return angle


def only_person_near_gun(gun_box, pose_results):
    if pose_results[0].boxes is None or len(pose_results[0].boxes) == 0:
        return None, float('inf')

    # get center of gun bounding box
    gx1, gy1, gx2, gy2 = gun_box
    gun_cx = (gx1 + gx2) / 2
    gun_cy = (gy1 + gy2) / 2

    closest_idx = None
    closest_dist = float('inf')



    for i, box in enumerate(pose_results[0].boxes.xyxy[:3]):
        px1, py1, px2, py2 = box.cpu().numpy().astype(int)
        person_cx = (px1 + px2) / 2
        person_cy = (py1 + py2) / 2
        # calculate distance between gun center and person center
        dist = np.sqrt((gun_cx - person_cx) ** 2 + (gun_cy - person_cy) ** 2)

        if dist <closest_dist:
            closest_dist = dist
            closest_idx = int(i)

    return closest_idx, closest_dist


def show():
    camera = cv2.VideoCapture(0)

    while True:
        ret, frame = camera.read()
        if not ret: break

        result1 = model1(frame)
        result2 = model2(frame)
        both_models = frame.copy()
        gun_detected = False
        threatening = False
        score = 0
        gun_box = None
        gun_conf = 0.0

        if len(result1) > 0 or len(result2) > 0:
            gun_score = result1[0].boxes.conf.max().item() if len(result1[0].boxes) > 0 else 0
            score_pose = result2[0].boxes.conf.max().item() if len(result2[0].boxes) > 0 else 0

            if gun_score > 0.7:
                gun_conf = 0.7
                gun_detected = True
                best_gun = result1[0].boxes.conf.argmax()
                gun_box = result1[0].boxes.xyxy[best_gun].cpu().numpy().astype(int)
                score = 5

               # gun_place(gun_box)

                person_idx, person_dist = only_person_near_gun(gun_box, result2)

                threatening = False

                # ADDED: check pose of only the person holding the gun
                if person_idx is not None and score_pose > 0.8:
                    keypoints = result2[0].keypoints.xy[person_idx].cpu().numpy()

                    # ADDED: extract left arm points (shoulder=5, elbow=7, wrist=9)
                    left_shoulder = keypoints[5]
                    left_elbow = keypoints[7]
                    left_wrist = keypoints[9]

                    # ADDED: extract right arm points (shoulder=6, elbow=8, wrist=10)
                    right_shoulder = keypoints[6]
                    right_elbow = keypoints[8]
                    right_wrist = keypoints[10]

                    # ADDED: calculate angle for both arms
                    left_angle = calculate_angle(left_wrist, left_elbow, left_shoulder)
                    right_angle = calculate_angle(right_wrist, right_elbow, right_shoulder)

                    # ADDED: if either arm is in threatening position
                    if (left_angle > 150 or right_angle > 150) and gun_detected:
                        threatening = True
                        score += 3

            # ADDED: only trigger danger if score high enough AND posture threatening
            if score >= 8 and threatening:
                score = 8
                # ADDED: draw gun box manually in RED instead of default color
                gx1, gy1, gx2, gy2 = [int(v) for v in gun_box]

                cv2.rectangle(both_models, (gx1, gy1), (gx2, gy2), (0, 0, 255), 2)
                cv2.putText(both_models, "DANGER", (gx1, gy1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                best_pose = result2[0].boxes.conf.argmax()




                pose_frame = result2[0][best_pose].plot(img=both_models)
                both_models = pose_frame

                # ADDED: beep sound - 1000hz frequency, 500ms duration
                if winsound:
                    winsound.Beep(1000, 300)


            else:
                both_models = frame.copy()

        both_models = draw_frame(
            both_models,
            gun_detected=gun_detected,
            gun_box=gun_box,
            gun_conf=gun_conf,
            threatening=threatening,
            score=score,
        )




        cv2.imshow("security working", both_models)
        out = cv2.waitKey(10)
        if out == ord('q'):
            break




if __name__ == "__main__":
    import sys
    if "--train" in sys.argv:
        train()
    else:
        show()
