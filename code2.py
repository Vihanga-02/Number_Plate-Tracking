import cv2
import numpy as np

# Configuration
VIDEO_PATH = "videos/Automatic Number Plate Recognition (ANPR) _ Vehicle Number Plate Recognition (1).mp4"          
TEMPLATE_PATH = "templates/plate_template.png"

MATCH_METHOD = cv2.TM_CCOEFF_NORMED        
MATCH_THRESHOLD = 0.60                     

SHOW_DEBUG_WINDOWS = False                 


def preprocess_for_template(frame_gray):
   
    blurred = cv2.GaussianBlur(frame_gray, (3, 3), 0)
    equalized = cv2.equalizeHist(blurred)
    return equalized


def main():
   
    template = cv2.imread(TEMPLATE_PATH, cv2.IMREAD_GRAYSCALE)
    if template is None:
        print(f"[ERROR] Cannot load template image: {TEMPLATE_PATH}")
        return

    t_h, t_w = template.shape[:2]
    print(f"[INFO] Template loaded ({t_w}x{t_h}) from: {TEMPLATE_PATH}")

    template_proc = preprocess_for_template(template)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video file: {VIDEO_PATH}")
        return

    print("[INFO] Code 2 - Specific plate tracking (template matching)")
    print("[INFO] Press 'q' to quit.")

    ever_found = False       
    last_found_score = 0.0    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of video or cannot read frame.")
            break

      
        frame = cv2.resize(frame, (800, 450))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_proc = preprocess_for_template(gray)

      
        result = cv2.matchTemplate(gray_proc, template_proc, MATCH_METHOD)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)

        match_value = max_val
        top_left = max_loc
        found = match_value >= MATCH_THRESHOLD

        if found:
            ever_found = True
            last_found_score = match_value

            x, y = top_left
            bottom_right = (x + t_w, y + t_h)

            cv2.rectangle(frame, (x, y), bottom_right, (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Specific plate FOUND (score={match_value:.2f})",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        else:
        
            cv2.putText(
                frame,
                f"Specific plate NOT FOUND (best={match_value:.2f})",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        h, w = frame.shape[:2]
        if ever_found:
            cv2.putText(
                frame,
                f"Overall: Target plate HAS BEEN DETECTED in this video (best_score={last_found_score:.2f})",
                (20, h - 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                frame,
                "Overall: Target plate has NOT been detected yet",
                (20, h - 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.putText(
            frame,
            "Code 2: Template-based specific plate tracking | Press 'Q' to quit",
            (20, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow("Code 2 - Specific Number Plate Tracking", frame)

        if SHOW_DEBUG_WINDOWS:
            result_norm = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX)
            result_norm = np.uint8(result_norm)
            cv2.imshow("Code 2 - Template Match Map", result_norm)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
