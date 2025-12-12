import cv2
import numpy as np

#Configuration
VIDEO_PATH = "videos/Automatic Number Plate Recognition (ANPR) _ Vehicle Number Plate Recognition (1).mp4"  
SHOW_DEBUG_WINDOWS = False         

MIN_AREA = 600
MAX_AREA = 30000
MIN_AR = 2.0       
MAX_AR = 7.0

def preprocess(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(blur, 50, 180)
    return gray, edges

def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("Error: Cannot open video:", VIDEO_PATH)
        return

    print("Code 1: General plate tracking | Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (800, 450))
        gray, edges = preprocess(frame)

        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]

        best_box = None
        best_score = 0

        for c in contours:
            area = cv2.contourArea(c)
            if area < MIN_AREA or area > MAX_AREA:
                continue

            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) < 4 or len(approx) > 8:
                continue

            x, y, w, h = cv2.boundingRect(approx)
            ar = float(w) / h
            if ar < MIN_AR or ar > MAX_AR:
                continue

            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            if hull_area == 0:
                continue
            solidity = float(area) / hull_area
            if solidity < 0.85:
                continue

            score = area * (1.0 + abs(ar - 4.0))
            if score > best_score:
                best_score = score
                best_box = (x, y, w, h)

        if best_box is not None:
            x, y, w, h = best_box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, "Plate Detected", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "Plate Not Found", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        h, w = frame.shape[:2]
        cv2.putText(frame, "Code 1: General plate tracking | Press 'Q' to quit",
                    (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1)

        cv2.imshow("Code 1 - General Number Plate Tracking", frame)

        if SHOW_DEBUG_WINDOWS:
            cv2.imshow("Code 1 - Edges", edges)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
