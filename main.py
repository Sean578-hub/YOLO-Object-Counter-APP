from ultralytics import YOLO
import cv2
import random
import time

class yolo:
    def __init__(self, weights = "yolov8n.pt", conf = 0.25, imgsz = 640, class_filter = None):
        self.weights = weights
        self.conf = conf
        self.imgsz = imgsz
        self.class_filter = set(class_filter) if class_filter else None
        self.colors = {}
        self.model = None

    def ensure_model(self):
        if self.model is None:
            self.model = YOLO(self.weights)

    def color(self, cls_id):
        if cls_id not in self.colors:
            self.colors[cls_id] = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        return self.colors[cls_id]

    def draw_detection(self, frame_bgr):
        self.ensure_model()
        result = self.model(frame_bgr,  imgsz = self.imgsz, conf = self.conf, verbose = False)[0]
        names = result.names
        total_drawn = 0

        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                cls_name = names.get(cls_id, str(cls_id))

                if self.class_filter and cls_name not in self.class_filter:
                    continue

                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                color = self.color(cls_id)
                label = f"{cls_name} {conf*100:.1f}%"

                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)

                (tw, th),_ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                y_text_top = max(0, y1 - th - 6)
                cv2.rectangle(frame_bgr, (x1, y_text_top), (x1 + tw + 6, y_text_top + th + 6), color, -1)
                cv2.putText(frame_bgr, label, (x1 + 3, y_text_top + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

                total_drawn +=1

            counter_text = f"Objects detected: {total_drawn}"
            (ctw, cth),_ = cv2.getTextSize(counter_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            pad = 6
            cv2.rectangle(frame_bgr, (10, 10), (10 + ctw + 2*pad, 10 + cth + 2*pad), (0, 0, 0), -1)
            cv2.putText(frame_bgr, counter_text, (10 + pad, 10 + cth + pad), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

            return frame_bgr

def main():
    CAMERA_INDEX = 0
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    MIRROR = True
    SHOW_FPS = True

    detector = yolo(weights = "yolov8n.pt", conf = 0.25, imgsz = 640, class_filter = None)
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Cannot open camera")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    prev_time = time.time()
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if MIRROR:
            frame = cv2.flip(frame, 1)
        frame = detector.draw_detection(frame)

        cv2.imshow("YOLOv8 Object Counter - press Qor Esc to quit", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()












