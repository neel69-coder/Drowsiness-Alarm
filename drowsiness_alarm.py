import argparse
import math
import os
import platform
import threading
import time
import urllib.request
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


def camera_backend(name):
    backends = {
        "any": cv2.CAP_ANY,
        "dshow": cv2.CAP_DSHOW,
        "msmf": cv2.CAP_MSMF,
    }
    return backends[name]


def euclidean_distance(point_a, point_b):
    return math.dist(point_a, point_b)


def eye_aspect_ratio(eye_points):
    # EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    vertical_1 = euclidean_distance(eye_points[1], eye_points[5])
    vertical_2 = euclidean_distance(eye_points[2], eye_points[4])
    horizontal = euclidean_distance(eye_points[0], eye_points[3])
    if horizontal == 0:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def ensure_model(model_path):
    if os.path.exists(model_path):
        return

    print(f"Downloading MediaPipe face model to {model_path} ...")
    urllib.request.urlretrieve(MODEL_URL, model_path)


def landmark_points(face_landmarks, frame_width, frame_height, indexes):
    points = []
    for index in indexes:
        landmark = face_landmarks[index]
        points.append((int(landmark.x * frame_width), int(landmark.y * frame_height)))
    return points


class AlarmPlayer:
    def __init__(self, frequency=2500, duration_ms=600):
        self.frequency = frequency
        self.duration_ms = duration_ms
        self._playing = False
        self._lock = threading.Lock()

    def start(self):
        with self._lock:
            if self._playing:
                return
            self._playing = True

        thread = threading.Thread(target=self._play_once, daemon=True)
        thread.start()

    def _play_once(self):
        try:
            if platform.system() == "Windows":
                import winsound

                winsound.Beep(self.frequency, self.duration_ms)
            else:
                print("\a", end="", flush=True)
                time.sleep(self.duration_ms / 1000.0)
        finally:
            with self._lock:
                self._playing = False


def draw_eye(frame, points, color):
    cv2.polylines(frame, [np.array(points, dtype=np.int32)], True, color, 1)
    for point in points:
        cv2.circle(frame, point, 2, color, -1)


def open_writer(enabled, frame, fps, output_dir):
    if not enabled:
        return None, None

    os.makedirs(output_dir, exist_ok=True)
    height, width = frame.shape[:2]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"drowsiness_capture_{timestamp}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    return writer, output_path


def test_cameras(args):
    backend = camera_backend(args.backend)
    print(f"Testing camera indexes with backend: {args.backend}")
    for camera_index in range(args.max_camera_index + 1):
        cap = cv2.VideoCapture(camera_index, backend)
        if not cap.isOpened():
            print(f"Camera {camera_index}: not available")
            continue

        ok, frame = cap.read()
        if ok and frame is not None:
            height, width = frame.shape[:2]
            brightness = float(np.mean(frame))
            print(f"Camera {camera_index}: opened, frame {width}x{height}, brightness {brightness:.1f}")
        else:
            print(f"Camera {camera_index}: opened, but no frame")
        cap.release()


def run(args):
    ensure_model(args.model)

    cap = cv2.VideoCapture(args.camera, camera_backend(args.backend))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1:
        fps = 30.0

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=args.model),
        running_mode=VisionRunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=args.detection_confidence,
        min_face_presence_confidence=args.detection_confidence,
        min_tracking_confidence=args.tracking_confidence,
    )

    alarm = AlarmPlayer(frequency=args.alarm_frequency, duration_ms=args.alarm_duration)
    eye_closed_since = None
    writer = None
    output_path = None
    landmarker = FaceLandmarker.create_from_options(options)

    print("Drowsiness alarm started. Press 'q' to quit.")
    print(f"EAR threshold: {args.ear_threshold:.2f}, closed-eye time: {args.closed_seconds:.1f}s")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(time.monotonic() * 1000)
            results = landmarker.detect_for_video(mp_image, timestamp_ms)

            alarm_active = False
            status = "No face detected"
            ear = None

            if results.face_landmarks:
                face_landmarks = results.face_landmarks[0]
                left_eye = landmark_points(face_landmarks, width, height, LEFT_EYE)
                right_eye = landmark_points(face_landmarks, width, height, RIGHT_EYE)
                left_ear = eye_aspect_ratio(left_eye)
                right_ear = eye_aspect_ratio(right_eye)
                ear = (left_ear + right_ear) / 2.0
                both_eyes_closed = left_ear < args.ear_threshold and right_ear < args.ear_threshold

                draw_eye(frame, left_eye, (0, 255, 0))
                draw_eye(frame, right_eye, (0, 255, 0))

                if both_eyes_closed:
                    if eye_closed_since is None:
                        eye_closed_since = time.monotonic()

                    closed_for = time.monotonic() - eye_closed_since
                    status = f"Eyes closed: {closed_for:.1f}s"

                    if closed_for >= args.closed_seconds:
                        alarm_active = True
                        status = "ALARM: eyes closed too long"
                        alarm.start()
                else:
                    eye_closed_since = None
                    status = "Eyes open"
            else:
                eye_closed_since = None

            color = (0, 0, 255) if alarm_active else (0, 180, 255)
            cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            if ear is not None:
                cv2.putText(
                    frame,
                    f"EAR: {ear:.3f}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    f"L: {left_ear:.3f}  R: {right_ear:.3f}",
                    (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

            if alarm_active:
                cv2.rectangle(frame, (0, 0), (width - 1, height - 1), (0, 0, 255), 8)

            if writer is None and args.record:
                writer, output_path = open_writer(True, frame, fps, args.output_dir)

            if writer is not None:
                writer.write(frame)

            cv2.imshow("EAR Drowsiness Alarm", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        landmarker.close()
        cap.release()
        if writer is not None:
            writer.release()
            print(f"Saved recording: {output_path}")
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="OpenCV EAR-based drowsiness alarm system")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument("--backend", choices=["any", "dshow", "msmf"], default="dshow", help="OpenCV camera backend")
    parser.add_argument("--test-cameras", action="store_true", help="Check which camera indexes OpenCV can open")
    parser.add_argument("--max-camera-index", type=int, default=5, help="Highest camera index to test")
    parser.add_argument("--ear-threshold", type=float, default=0.16, help="EAR below this value counts as fully closed eyes")
    parser.add_argument("--closed-seconds", type=float, default=2.0, help="Seconds both eyes must remain closed before alarm")
    parser.add_argument("--width", type=int, default=1280, help="Camera frame width")
    parser.add_argument("--height", type=int, default=720, help="Camera frame height")
    parser.add_argument("--model", default="face_landmarker.task", help="Path to MediaPipe face landmarker model")
    parser.add_argument("--record", action="store_true", help="Save the annotated video stream to disk")
    parser.add_argument("--output-dir", default="recordings", help="Folder for saved recordings")
    parser.add_argument("--alarm-frequency", type=int, default=2500, help="Alarm beep frequency on Windows")
    parser.add_argument("--alarm-duration", type=int, default=600, help="Alarm beep duration in milliseconds")
    parser.add_argument("--detection-confidence", type=float, default=0.5, help="MediaPipe face detection confidence")
    parser.add_argument("--tracking-confidence", type=float, default=0.5, help="MediaPipe landmark tracking confidence")
    return parser.parse_args()


if __name__ == "__main__":
    parsed_args = parse_args()
    if parsed_args.test_cameras:
        test_cameras(parsed_args)
    else:
        run(parsed_args)
