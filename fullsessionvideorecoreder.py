import cv2
from ultralytics import YOLO
import time
import platform

def find_usb_camera():
    """
    Automatically detects USB camera and returns its ID.
    Prioritizes USB cameras over built-in webcams.
    """
    print("Scanning for cameras...")
    
    # Check up to 10 camera indices
    available_cameras = []
    
    for i in range(10):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                # Get camera backend info
                backend = cap.getBackendName()
                width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                
                available_cameras.append({
                    'id': i,
                    'backend': backend,
                    'resolution': f"{int(width)}x{int(height)}"
                })
                print(f"  Camera {i}: {backend} - {int(width)}x{int(height)}")
            cap.release()
    
    if not available_cameras:
        print("No cameras found!")
        return 0
    
    # Strategy: Use the last available camera (usually USB cameras have higher IDs)
    # Built-in cameras are typically ID 0
    if len(available_cameras) > 1:
        selected = available_cameras[-1]['id']
        print(f"\n✓ Selected Camera ID {selected} (USB camera detected)")
    else:
        selected = available_cameras[0]['id']
        print(f"\n✓ Using Camera ID {selected}")
    
    return selected

# Automatically detect and select camera
camera_id = find_usb_camera()

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(camera_id)

# Get frame dimensions for video writers
ret, test_frame = cap.read()
if not ret:
    print("Error: Cannot read from camera")
    exit()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

CLASSES = [0, 15, 16, 17, 18, 19, 21, 14, 67, 56]

# Person detection recording
person_recording = False
person_out = None

# Full trip recording
session_timestamp = time.strftime("%Y%m%d_%H%M%S")
full_trip_filename = f"full_trip_{session_timestamp}.mp4"
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
full_trip_out = cv2.VideoWriter(
    full_trip_filename,
    fourcc,
    20.0,
    (frame_width, frame_height)
)

print(f"\n📹 Recording full trip to: {full_trip_filename}")
print("Press ESC to stop\n")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    results = model.track(
        frame,
        persist=True,
        classes=CLASSES,
        tracker="bytetrack.yaml"
    )

    person_detected = False

    for r in results:
        if r.boxes is None:
            continue

        boxes = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), cls in zip(boxes.astype(int), classes):
            label = model.names[cls]

            if cls == 0:
                person_detected = True

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # Handle person detection recording
    if person_detected and not person_recording:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        person_filename = f"person_detected_{timestamp}.mp4"
        person_out = cv2.VideoWriter(
            person_filename,
            fourcc,
            20.0,
            (frame_width, frame_height)
        )
        person_recording = True
        print(f"🚨 Person detected! Recording to: {person_filename}")

    if not person_detected and person_recording:
        person_out.release()
        person_out = None
        person_recording = False
        print("✓ Person detection clip saved")

    # Write to person detection video if recording
    if person_recording:
        person_out.write(frame)

    # Always write to full trip video
    full_trip_out.write(frame)

    cv2.imshow("detection using YOLO and OpenCV", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

# Clean up
if person_out is not None:
    person_out.release()

full_trip_out.release()
cap.release()
cv2.destroyAllWindows()

print(f"\n✅ Full trip saved to: {full_trip_filename}")