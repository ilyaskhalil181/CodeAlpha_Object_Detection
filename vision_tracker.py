import cv2
from ultralytics import YOLO

def main():
    print("🧠 Initializing High-Precision AI Tracker...")
    model = YOLO("yolov8m.pt") 

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Could not open webcam source.")
        return

    print("🚀 Household Object Track Mode Active! Press 'q' to exit.")

    # 39: bottle, 41: cup, 64: laptop, 65: mouse, 66: remote, 67: keyboard, 68: cell phone, 74: book, 75: clock, 77: teddy bear
    target_classes = [39, 41, 64, 65, 66, 67, 68, 74, 75, 77]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Running tracking logic with a highly stable confidence threshold
        results = model.track(
            frame, 
            persist=True, 
            conf=0.55, 
            iou=0.3, 
            classes=target_classes, 
            verbose=False
        )

        annotated_frame = results[0].plot()
        cv2.imshow("CodeAlpha Targeted Object Tracker", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()