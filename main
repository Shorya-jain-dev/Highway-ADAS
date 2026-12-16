
import cv2
import numpy as np
import os
import math
import time
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_VIDEO = "video.mp4"
OUTPUT_VIDEO = "output.mp4"

MODEL_NAME = "yolov8n.pt"

CONFIDENCE = 0.35
YOLO_IMAGE_SIZE = 640

VEHICLE_CLASSES = [2, 3, 5, 7]

VEHICLE_WIDTHS = {
    2: 1.8,
    3: 0.8,
    5: 2.5,
    7: 2.5
}

CAMERA_FOV = 70.0

# Trapezium ROI
ROI_TOP_Y = 0.55
ROI_TOP_LEFT = 0.37
ROI_TOP_RIGHT = 0.63
ROI_BOTTOM_LEFT = 0.04
ROI_BOTTOM_RIGHT = 0.96

# Hough detection
CANNY_LOW = 55
CANNY_HIGH = 150

HOUGH_THRESHOLD = 25
MIN_LINE_LENGTH = 25
MAX_LINE_GAP = 100

# Stable lane tracking
LANE_SMOOTHING = 0.10
LANE_MEMORY_FRAMES = 12

# Maximum permitted movement between frames
MAX_BOTTOM_JUMP = 0.035
MAX_TOP_JUMP = 0.055

MIN_LANE_WIDTH = 0.16
MAX_LANE_WIDTH = 0.75

# Lane alignment thresholds
LANE_WARNING_THRESHOLD = 0.25
LANE_CRITICAL_THRESHOLD = 0.35

# TTC thresholds
TTC_CAUTION = 5.0
TTC_WARNING = 3.0
TTC_CRITICAL = 1.5

SHOW_WINDOW = True


# ============================================================
# LANE DETECTOR
# ============================================================

class LaneDetector:

    def __init__(self):

        self.previous_left = None
        self.previous_right = None

        self.left_missing = 0
        self.right_missing = 0

    # --------------------------------------------------------
    # ROI
    # --------------------------------------------------------

    def region_of_interest(self, image):

        h, w = image.shape[:2]

        polygon = np.array([[
            (int(w * ROI_BOTTOM_LEFT), h - 1),
            (int(w * ROI_TOP_LEFT), int(h * ROI_TOP_Y)),
            (int(w * ROI_TOP_RIGHT), int(h * ROI_TOP_Y)),
            (int(w * ROI_BOTTOM_RIGHT), h - 1)
        ]], dtype=np.int32)

        mask = np.zeros_like(image)

        cv2.fillPoly(mask, polygon, 255)

        return cv2.bitwise_and(image, mask), polygon

    # --------------------------------------------------------
    # PREPROCESSING
    # --------------------------------------------------------

    def preprocess(self, frame):

        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        white = cv2.inRange(
            hls,
            np.array([0, 155, 0]),
            np.array([180, 255, 100])
        )

        yellow = cv2.inRange(
            hsv,
            np.array([12, 65, 80]),
            np.array([40, 255, 255])
        )

        combined = cv2.bitwise_or(white, yellow)

        kernel = np.ones((3, 3), np.uint8)

        combined = cv2.morphologyEx(
            combined,
            cv2.MORPH_CLOSE,
            kernel
        )

        combined = cv2.GaussianBlur(
            combined,
            (5, 5),
            0
        )

        return cv2.Canny(
            combined,
            CANNY_LOW,
            CANNY_HIGH
        )

    # --------------------------------------------------------
    # HOUGH
    # --------------------------------------------------------

    def detect_segments(self, edges):

        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=HOUGH_THRESHOLD,
            minLineLength=MIN_LINE_LENGTH,
            maxLineGap=MAX_LINE_GAP
        )

        if lines is None:
            return []

        return lines.reshape(-1, 4)

    # --------------------------------------------------------
    # CLASSIFY LINE CANDIDATES
    # --------------------------------------------------------

    def classify_lines(self, segments, width, height):

        left_candidates = []
        right_candidates = []

        center = width / 2
        bottom_y = height - 1

        for x1, y1, x2, y2 in segments:

            dx = x2 - x1
            dy = y2 - y1

            if abs(dx) < 5:
                continue

            slope = dy / dx

            if abs(slope) < 0.35 or abs(slope) > 5:
                continue

            x_bottom = x1 + (bottom_y - y1) / slope

            if not np.isfinite(x_bottom):
                continue

            if not 0 <= x_bottom < width:
                continue

            length = math.sqrt(dx * dx + dy * dy)

            candidate = (
                float(slope),
                float(x_bottom),
                float(length)
            )

            if slope < 0 and x_bottom < center:

                if 0.04 * width < x_bottom < 0.62 * width:
                    left_candidates.append(candidate)

            elif slope > 0 and x_bottom > center:

                if 0.38 * width < x_bottom < 0.96 * width:
                    right_candidates.append(candidate)

        return left_candidates, right_candidates

    # --------------------------------------------------------
    # WEIGHTED AVERAGE
    # --------------------------------------------------------

    def average_candidates(self, candidates):

        if not candidates:
            return None

        weights = np.array(
            [item[2] for item in candidates],
            dtype=np.float64
        )

        slopes = np.array(
            [item[0] for item in candidates],
            dtype=np.float64
        )

        positions = np.array(
            [item[1] for item in candidates],
            dtype=np.float64
        )

        median_position = np.median(positions)

        deviations = np.abs(positions - median_position)

        keep = deviations < max(
            35,
            np.std(positions) * 2.0
        )

        if not np.any(keep):
            return None

        weights = weights[keep]
        slopes = slopes[keep]
        positions = positions[keep]

        slope = np.average(slopes, weights=weights)

        bottom_x = np.average(positions, weights=weights)

        return float(slope), float(bottom_x)

    # --------------------------------------------------------
    # CONVERT TO x = a*y + b
    # --------------------------------------------------------

    def convert_line(self, line, height):

        if line is None:
            return None

        slope, bottom_x = line

        if abs(slope) < 0.001:
            return None

        a = 1.0 / slope

        b = bottom_x - a * (height - 1)

        return float(a), float(b)

    # --------------------------------------------------------
    # STABLE TEMPORAL TRACKING
    # Smooth visible endpoints instead of raw coefficients.
    # --------------------------------------------------------

    def smooth_boundary(
        self,
        current,
        previous,
        width,
        height
    ):

        if current is None:
            return previous

        if previous is None:
            return current

        alpha = LANE_SMOOTHING

        y_bottom = int(height * 0.90)
        y_top = int(height * ROI_TOP_Y)

        current_bottom = (
            current[0] * y_bottom + current[1]
        )

        previous_bottom = (
            previous[0] * y_bottom + previous[1]
        )

        current_top = (
            current[0] * y_top + current[1]
        )

        previous_top = (
            previous[0] * y_top + previous[1]
        )

        bottom_jump = abs(
            current_bottom - previous_bottom
        )

        top_jump = abs(
            current_top - previous_top
        )

        # Reject sudden movement independently at both ends.
        if bottom_jump > width * MAX_BOTTOM_JUMP:
            return previous

        if top_jump > width * MAX_TOP_JUMP:
            return previous

        # Smooth both endpoints.
        smooth_bottom = (
            alpha * current_bottom
            + (1 - alpha) * previous_bottom
        )

        smooth_top = (
            alpha * current_top
            + (1 - alpha) * previous_top
        )

        if y_bottom == y_top:
            return previous

        a = (
            smooth_bottom - smooth_top
        ) / (y_bottom - y_top)

        b = smooth_bottom - a * y_bottom

        return float(a), float(b)

    # --------------------------------------------------------
    # GET BOUNDARY X
    # --------------------------------------------------------

    def boundary_x(self, boundary, y):

        if boundary is None:
            return None

        return boundary[0] * y + boundary[1]

    # --------------------------------------------------------
    # LANE ALIGNMENT
    # --------------------------------------------------------

    def calculate_alignment(self, left, right, width, height):

        if left is None or right is None:
            return "UNKNOWN", 0.0

        y = int(height * 0.90)

        left_x = self.boundary_x(left, y)
        right_x = self.boundary_x(right, y)

        lane_center = (left_x + right_x) / 2

        lane_width = right_x - left_x

        if lane_width <= 0:
            return "UNKNOWN", 0.0

        image_center = width / 2

        offset = (
            lane_center - image_center
        ) / lane_width

        # Positive/negative indicates image alignment offset.
        # This assumes the camera is approximately centred.
        magnitude = abs(offset)

        if magnitude >= LANE_CRITICAL_THRESHOLD:

            return "ALIGNMENT WARNING", offset

        elif magnitude >= LANE_WARNING_THRESHOLD:

            return "ALIGNMENT CAUTION", offset

        return "CENTERED", offset

    # --------------------------------------------------------
    # DRAW BOUNDARY
    # --------------------------------------------------------

    def draw_boundary(self, frame, boundary, color):

        if boundary is None:
            return

        height, width = frame.shape[:2]

        a, b = boundary

        y_bottom = height - 1
        y_top = int(height * ROI_TOP_Y)

        x_bottom = int(
            np.clip(a * y_bottom + b, 0, width - 1)
        )

        x_top = int(
            np.clip(a * y_top + b, 0, width - 1)
        )

        cv2.line(
            frame,
            (x_bottom, y_bottom),
            (x_top, y_top),
            color,
            4
        )

    # --------------------------------------------------------
    # MAIN PROCESS
    # --------------------------------------------------------

    def process(self, frame):

        height, width = frame.shape[:2]

        edges = self.preprocess(frame)

        roi_edges, polygon = self.region_of_interest(edges)

        segments = self.detect_segments(roi_edges)

        left_candidates, right_candidates = self.classify_lines(
            segments,
            width,
            height
        )

        left_raw = self.average_candidates(left_candidates)

        right_raw = self.average_candidates(right_candidates)

        left = self.convert_line(left_raw, height)

        right = self.convert_line(right_raw, height)

        # Validate width when both new boundaries are available.
        if left is not None and right is not None:

            reference_y = int(height * 0.90)

            left_x = self.boundary_x(left, reference_y)
            right_x = self.boundary_x(right, reference_y)

            lane_width = right_x - left_x

            if not (
                MIN_LANE_WIDTH * width
                < lane_width
                < MAX_LANE_WIDTH * width
            ):

                left = None
                right = None

        # Independent missing-frame counters.
        if left is None:
            self.left_missing += 1
        else:
            self.left_missing = 0

        if right is None:
            self.right_missing += 1
        else:
            self.right_missing = 0

        # Independent left tracking.
        if left is not None:

            self.previous_left = self.smooth_boundary(
                left,
                self.previous_left,
                width,
                height
            )

        elif self.left_missing > LANE_MEMORY_FRAMES:

            self.previous_left = None

        # Independent right tracking.
        if right is not None:

            self.previous_right = self.smooth_boundary(
                right,
                self.previous_right,
                width,
                height
            )

        elif self.right_missing > LANE_MEMORY_FRAMES:

            self.previous_right = None

        output = frame.copy()

        cv2.polylines(
            output,
            polygon,
            True,
            (255, 180, 0),
            2
        )

        left_points = None
        right_points = None

        y_bottom = height - 1
        y_top = int(height * ROI_TOP_Y)

        if self.previous_left is not None:

            a, b = self.previous_left

            left_points = (
                (
                    int(np.clip(a * y_bottom + b, 0, width - 1)),
                    y_bottom
                ),
                (
                    int(np.clip(a * y_top + b, 0, width - 1)),
                    y_top
                )
            )

        if self.previous_right is not None:

            a, b = self.previous_right

            right_points = (
                (
                    int(np.clip(a * y_bottom + b, 0, width - 1)),
                    y_bottom
                ),
                (
                    int(np.clip(a * y_top + b, 0, width - 1)),
                    y_top
                )
            )

        # Draw lane area.
        if left_points is not None and right_points is not None:

            overlay = output.copy()

            lane_polygon = np.array([[
                left_points[0],
                left_points[1],
                right_points[1],
                right_points[0]
            ]], dtype=np.int32)

            cv2.fillPoly(
                overlay,
                lane_polygon,
                (0, 180, 0)
            )

            output = cv2.addWeighted(
                overlay,
                0.12,
                output,
                0.88,
                0
            )

        self.draw_boundary(
            output,
            self.previous_left,
            (0, 255, 0)
        )

        self.draw_boundary(
            output,
            self.previous_right,
            (0, 255, 0)
        )

        if left_points is not None and right_points is not None:

            status = "MIDDLE LANE TRACKED"

        else:

            status = "LANE DETECTION LIMITED"

        alignment, offset = self.calculate_alignment(
            self.previous_left,
            self.previous_right,
            width,
            height
        )

        return (
            output,
            status,
            self.previous_left,
            self.previous_right,
            alignment,
            offset
        )


# ============================================================
# VEHICLE TRACKING
# ============================================================

class VehicleTracker:

    def __init__(self):

        print("Loading YOLO model...")

        self.model = YOLO(MODEL_NAME)

        self.vehicle_history = {}
        self.last_seen = {}

        print("YOLO loaded.")

    # --------------------------------------------------------
    # DISTANCE ESTIMATION
    # --------------------------------------------------------

    def estimate_distance(self, box, class_id, frame_width):

        x1, y1, x2, y2 = box

        pixel_width = max(1, x2 - x1)

        real_width = VEHICLE_WIDTHS.get(class_id, 1.8)

        focal_length = (
            frame_width /
            (2 * math.tan(math.radians(CAMERA_FOV / 2)))
        )

        return max(
            0.5,
            real_width * focal_length / pixel_width
        )

    # --------------------------------------------------------
    # LANE POSITION
    # --------------------------------------------------------

    def classify_lane(self, box, left, right, height):

        if left is None or right is None:
            return "UNKNOWN"

        x1, y1, x2, y2 = box

        center_x = (x1 + x2) / 2

        bottom_y = int(
            np.clip(y2, 0, height - 1)
        )

        left_x = (
            left[0] * bottom_y + left[1]
        )

        right_x = (
            right[0] * bottom_y + right[1]
        )

        low = min(left_x, right_x)
        high = max(left_x, right_x)

        lane_width = high - low

        if lane_width <= 0:
            return "UNKNOWN"

        if low <= center_x <= high:
            return "EGO LANE"

        # Approximate adjacent-lane regions.
        # These are estimates, not independently detected boundaries.

        if (
            center_x < low
            and center_x >= low - lane_width * 1.5
        ):

            return "LEFT LANE"

        if (
            center_x > high
            and center_x <= high + lane_width * 1.5
        ):

            return "RIGHT LANE"

        return "UNKNOWN"

    # --------------------------------------------------------
    # TTC
    # --------------------------------------------------------

    def update_ttc(self, track_id, distance, video_time):

        if track_id not in self.vehicle_history:
            self.vehicle_history[track_id] = []

        history = self.vehicle_history[track_id]

        history.append((video_time, distance))

        if len(history) > 8:
            history.pop(0)

        self.last_seen[track_id] = video_time

        if len(history) < 4:
            return None, None

        first_time, first_distance = history[0]
        last_time, last_distance = history[-1]

        elapsed = last_time - first_time

        if elapsed <= 0:
            return None, None

        closing_speed = (
            first_distance - last_distance
        ) / elapsed

        if closing_speed <= 0.5:
            return closing_speed, None

        ttc = last_distance / closing_speed

        return closing_speed, ttc

    # --------------------------------------------------------
    # YOLO DETECTION
    # --------------------------------------------------------

    def detect(self, frame, video_time, left, right):

        height, width = frame.shape[:2]

        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=CONFIDENCE,
            imgsz=YOLO_IMAGE_SIZE,
            classes=VEHICLE_CLASSES,
            verbose=False
        )

        vehicles = []

        if not results:
            return vehicles

        boxes = results[0].boxes

        if boxes is None or boxes.id is None:
            return vehicles

        coordinates = boxes.xyxy.cpu().numpy()

        classes = boxes.cls.cpu().numpy().astype(int)

        track_ids = boxes.id.cpu().numpy().astype(int)

        for index, coordinates_box in enumerate(coordinates):

            x1, y1, x2, y2 = map(int, coordinates_box)

            class_id = int(classes[index])

            track_id = int(track_ids[index])

            box = (x1, y1, x2, y2)

            distance = self.estimate_distance(
                box,
                class_id,
                width
            )

            lane = self.classify_lane(
                box,
                left,
                right,
                height
            )

            speed, ttc = self.update_ttc(
                track_id,
                distance,
                video_time
            )

            vehicles.append({
                "id": track_id,
                "name": self.model.names[class_id],
                "box": box,
                "distance": distance,
                "lane": lane,
                "speed": speed,
                "ttc": ttc
            })

        # Remove stale tracks.
        stale_ids = [
            track_id
            for track_id, last_time in self.last_seen.items()
            if video_time - last_time > 3.0
        ]

        for track_id in stale_ids:

            self.vehicle_history.pop(track_id, None)

            self.last_seen.pop(track_id, None)

        return vehicles


# ============================================================
# COLLISION RISK
# ============================================================

def assess_collision_risk(vehicles):

    risk = 0

    mode = "CRUISING"

    alert = "SYSTEM NORMAL"

    for vehicle in vehicles:

        if vehicle["lane"] != "EGO LANE":
            continue

        ttc = vehicle["ttc"]

        if ttc is None:
            continue

        if ttc <= TTC_CRITICAL:

            risk = max(risk, 95)

            mode = "COLLISION WARNING"

            alert = "SIMULATED BRAKING WARNING"

        elif ttc <= TTC_WARNING:

            risk = max(risk, 80)

            mode = "FORWARD COLLISION WARNING"

            alert = "BRAKE PREPARE"

        elif ttc <= TTC_CAUTION:

            risk = max(risk, 55)

            mode = "CAUTION"

            alert = "REDUCE SPEED"

    return risk, mode, alert


# ============================================================
# DRAW VEHICLES
# ============================================================

def draw_vehicles(frame, vehicles):

    lane_colors = {
        "EGO LANE": (0, 0, 255),
        "LEFT LANE": (255, 180, 0),
        "RIGHT LANE": (255, 180, 0),
        "UNKNOWN": (180, 180, 180)
    }

    for vehicle in vehicles:

        x1, y1, x2, y2 = vehicle["box"]

        lane = vehicle["lane"]

        ttc = vehicle["ttc"]

        color = lane_colors.get(
            lane,
            (180, 180, 180)
        )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            frame,
            f'{vehicle["name"]} ID:{vehicle["id"]}',
            (x1, max(20, y1 - 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

        cv2.putText(
            frame,
            f'Approx: {vehicle["distance"]:.1f} m',
            (x1, max(40, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1
        )

        if ttc is not None:

            cv2.putText(
                frame,
                f'TTC: {ttc:.1f}s',
                (x1, min(y2 + 18, frame.shape[0] - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1
            )

        cv2.putText(
            frame,
            lane,
            (x1, min(y2 + 36, frame.shape[0] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1
        )

    return frame


# ============================================================
# DASHBOARD
# ============================================================

def draw_dashboard(
    frame,
    risk,
    mode,
    alert,
    lane_status,
    alignment,
    offset
):

    height, width = frame.shape[:2]

    cv2.rectangle(
        frame,
        (10, 10),
        (390, 185),
        (20, 20, 20),
        -1
    )

    cv2.putText(
        frame,
        "HIGHWAY ADAS PROTOTYPE",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"MODE: {mode}",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"RISK SCORE: {risk}/100",
        (20, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 165, 255),
        2
    )

    cv2.putText(
        frame,
        f"ALERT: {alert}",
        (20, 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 255),
        2
    )

    alignment_color = (
        (0, 255, 0)
        if alignment == "CENTERED"
        else (0, 165, 255)
    )

    cv2.putText(
        frame,
        f"LANE: {alignment}",
        (20, 155),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        alignment_color,
        2
    )

    cv2.putText(
        frame,
        lane_status,
        (20, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "DISTANCE AND TTC ARE APPROXIMATIONS",
        (max(10, width - 370), height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 255, 255),
        1
    )

    return frame


# ============================================================
# MAIN VIDEO PROCESSING
# ============================================================

def process_video():

    if not os.path.exists(INPUT_VIDEO):

        print(f"ERROR: Cannot find {INPUT_VIDEO}")

        return

    cap = cv2.VideoCapture(INPUT_VIDEO)

    if not cap.isOpened():

        print("ERROR: Could not open video.")

        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width <= 0 or height <= 0:

        print("ERROR: Invalid video dimensions.")

        cap.release()

        return

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    writer = cv2.VideoWriter(
        OUTPUT_VIDEO,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():

        print("ERROR: Could not create output video.")

        cap.release()

        return

    lane_detector = LaneDetector()

    vehicle_tracker = VehicleTracker()

    frame_number = 0

    start_time = time.time()

    print("\n====================================")
    print("HIGHWAY ADAS PROTOTYPE")
    print("====================================")
    print("Lane detection: Trapezium + Hough")
    print("Lane tracking: Endpoint smoothing")
    print("Lane alignment: Image-based estimate")
    print("Vehicle detection: YOLOv8")
    print("Tracking: ByteTrack")
    print("Lane classification: Three-region estimate")
    print("Distance: Approximate monocular estimate")
    print("TTC: Approximate")
    print("Output:", OUTPUT_VIDEO)
    print("====================================\n")

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            video_time = frame_number / fps

            # Lane detection.
            (
                lane_frame,
                lane_status,
                left,
                right,
                alignment,
                offset
            ) = lane_detector.process(frame)

            # Vehicle detection.
            vehicles = vehicle_tracker.detect(
                frame,
                video_time,
                left,
                right
            )

            # Collision risk.
            risk, mode, alert = assess_collision_risk(
                vehicles
            )

            # Draw vehicles.
            output = draw_vehicles(
                lane_frame,
                vehicles
            )

            # Dashboard.
            output = draw_dashboard(
                output,
                risk,
                mode,
                alert,
                lane_status,
                alignment,
                offset
            )

            writer.write(output)

            # Progress.
            if frame_number % 30 == 0:

                if total_frames > 0:

                    progress = (
                        frame_number / total_frames
                    ) * 100

                    print(
                        f"Frames: {frame_number}/{total_frames} "
                        f"({progress:.1f}%) | "
                        f"Vehicles: {len(vehicles)} | "
                        f"Mode: {mode} | "
                        f"Lane: {alignment}"
                    )

                else:

                    print(
                        f"Frames: {frame_number} | "
                        f"Vehicles: {len(vehicles)} | "
                        f"Mode: {mode} | "
                        f"Lane: {alignment}"
                    )

            # Live preview.
            if SHOW_WINDOW:

                cv2.imshow(
                    "Highway ADAS Prototype",
                    output
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):

                    print("Stopped by user.")

                    break

    except KeyboardInterrupt:

        print("\nProcessing interrupted.")

    finally:

        cap.release()

        writer.release()

        cv2.destroyAllWindows()

    elapsed = time.time() - start_time

    print("\n====================================")
    print("PROCESSING COMPLETED")
    print("====================================")
    print("Frames processed:", frame_number)
    print("Processing time:", round(elapsed, 2), "seconds")
    print("Output saved:", OUTPUT_VIDEO)
    print("====================================")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    process_video()
