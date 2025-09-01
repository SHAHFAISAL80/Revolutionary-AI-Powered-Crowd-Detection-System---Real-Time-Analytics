import cv2
import numpy as np
from ultralytics import YOLO
import time
from collections import deque
import math

class EnhancedCrowdDetection:
    def __init__(self, model_path, video_path):
        print("Loading YOLO model...")
        try:
            self.model = YOLO(model_path)
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Model loading failed: {e}")
            raise
        
        self.video_path = video_path
        self.clicked_points = []
        self.roi_rectangle = None
        self.points_collected = False
        
        # Enhanced detection settings for 10% confidence
        self.detection_confidence = 0.10  # 10% confidence threshold
        self.nms_threshold = 0.45  # Non-maximum suppression
        
        # Professional heatmap
        self.heatmap_data = np.zeros((480, 640), dtype=np.float32)
        self.heatmap_decay = 0.998  # Slower decay for better visualization
        
        # Processing and display sizes
        self.process_width = 640
        self.process_height = 480
        self.combined_width = 1200
        self.combined_height = 800
        
        # Professional color scheme
        self.colors = {
            'roi_border': (50, 205, 50),      # Lime green
            'roi_fill': (50, 205, 50),        # Same for fill
            'high_conf': (0, 255, 0),         # Green for high confidence
            'med_conf': (0, 255, 255),        # Yellow for medium
            'low_conf': (255, 100, 0),        # Orange for low
            'text_bg': (0, 0, 0),             # Black background
            'ui_accent': (100, 149, 237)      # Cornflower blue
        }
        
        # Statistics tracking
        self.detection_history = deque(maxlen=30)  # 1 second at 30fps
        self.max_people_in_roi = 0
        self.total_frames_processed = 0
        
    def mouse_callback(self, event, x, y, flags, param):
        """Enhanced point selection with professional feedback"""
        if event == cv2.EVENT_LBUTTONDOWN and len(self.clicked_points) < 6:
            # Convert display to processing coordinates
            process_x = int(x * self.process_width / 800)  # Assuming 800px display width
            process_y = int(y * self.process_height / 600)  # Assuming 600px display height
            
            self.clicked_points.append((process_x, process_y))
            print(f"Point {len(self.clicked_points)} selected: ({process_x}, {process_y})")
            
            if len(self.clicked_points) == 6:
                self.create_professional_rectangle()
                self.points_collected = True
                print("Detection zone created! Press ENTER to start processing...")
    
    def create_professional_rectangle(self):
        """Create attractive polygon from 6 points"""
        if len(self.clicked_points) < 6:
            return
        
        # Use the 6 points to create a polygon shape
        # Sort points to create a proper polygon (clockwise order)
        center_x = sum(p[0] for p in self.clicked_points) / 6
        center_y = sum(p[1] for p in self.clicked_points) / 6
        
        # Sort points by angle from center to create proper polygon
        def angle_from_center(point):
            import math
            return math.atan2(point[1] - center_y, point[0] - center_x)
        
        sorted_points = sorted(self.clicked_points, key=angle_from_center)
        
        # Add slight expansion to the polygon for better coverage
        expanded_points = []
        for point in sorted_points:
            # Expand each point slightly outward from center
            dx = point[0] - center_x
            dy = point[1] - center_y
            expansion_factor = 1.12  # 12% expansion for 6-point polygon
            
            new_x = center_x + dx * expansion_factor
            new_y = center_y + dy * expansion_factor
            
            # Keep within bounds
            new_x = max(0, min(self.process_width, new_x))
            new_y = max(0, min(self.process_height, new_y))
            
            expanded_points.append((int(new_x), int(new_y)))
        
        self.roi_rectangle = {
            'polygon_points': expanded_points,
            'center': (int(center_x), int(center_y)),
            'label': 'DETECTION ZONE',
            'area': self.calculate_polygon_area(expanded_points)
        }
        
        area_sqm = self.roi_rectangle['area'] / 10000
        print(f"Attractive 6-point polygon detection zone created: ~{area_sqm:.1f}m²")
    
    def calculate_polygon_area(self, points):
        """Calculate area of polygon using shoelace formula"""
        n = len(points)
        if n < 3:
            return 0
        
        area = 0
        for i in range(n):
            j = (i + 1) % n
            area += points[i][0] * points[j][1]
            area -= points[j][0] * points[i][1]
        
        return abs(area) / 2
    
    def setup_point_selection(self):
        """Professional point selection interface"""
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print(f"Cannot open video: {self.video_path}")
            return False
        
        ret, first_frame = cap.read()
        if not ret:
            print("Cannot read first frame")
            cap.release()
            return False
        cap.release()
        
        # Display frame
        display_frame = cv2.resize(first_frame, (800, 600))
        
        cv2.namedWindow('Professional Zone Selection', cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback('Professional Zone Selection', self.mouse_callback)
        
        print("\nPROFESSIONAL CROWD DETECTION SYSTEM")
        print("=" * 50)
        print("1. Click 6 strategic points to define detection zone")
        print("2. System will create optimized polygon boundary")
        print("3. Enhanced AI detects people at 10% confidence")
        print("4. Professional analytics and visualization")
        print("=" * 50)
        
        while True:
            display = display_frame.copy()
            
            # Create professional overlay
            overlay = display.copy()
            cv2.rectangle(overlay, (0, 0), (800, 80), (0, 0, 0), -1)
            cv2.addWeighted(display, 0.8, overlay, 0.2, 0, display)
            
            # Draw selected points with professional styling
            for i, point in enumerate(self.clicked_points):
                # Convert back to display coordinates
                disp_x = int(point[0] * 800 / self.process_width)
                disp_y = int(point[1] * 600 / self.process_height)
                
                # Professional point visualization
                cv2.circle(display, (disp_x, disp_y), 12, (255, 255, 255), 2)
                cv2.circle(display, (disp_x, disp_y), 8, self.colors['ui_accent'], -1)
                cv2.putText(display, str(i+1), (disp_x-4, disp_y+4), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Connect points
                if i > 0:
                    prev_x = int(self.clicked_points[i-1][0] * 800 / self.process_width)
                    prev_y = int(self.clicked_points[i-1][1] * 600 / self.process_height)
                    cv2.line(display, (prev_x, prev_y), (disp_x, disp_y), 
                            self.colors['ui_accent'], 2)
            
            # Draw professional polygon if complete
            if self.roi_rectangle and 'polygon_points' in self.roi_rectangle:
                polygon_points = self.roi_rectangle['polygon_points']
                
                # Convert to display coordinates
                display_polygon = []
                for point in polygon_points:
                    disp_x = int(point[0] * 800 / self.process_width)
                    disp_y = int(point[1] * 600 / self.process_height)
                    display_polygon.append((disp_x, disp_y))
                
                # Create attractive polygon visualization
                polygon_array = np.array(display_polygon, dtype=np.int32)
                
                # Semi-transparent fill with gradient effect
                overlay = display.copy()
                cv2.fillPoly(overlay, [polygon_array], self.colors['roi_fill'])
                cv2.addWeighted(display, 0.75, overlay, 0.25, 0, display)
                
                # Professional animated border effect
                import time
                animation_offset = int(time.time() * 3) % 20  # Animated dashes
                
                # Draw polygon border with animated dashes
                for i in range(len(display_polygon)):
                    start_point = display_polygon[i]
                    end_point = display_polygon[(i + 1) % len(display_polygon)]
                    
                    # Draw thick border
                    cv2.line(display, start_point, end_point, self.colors['roi_border'], 4)
                    
                    # Draw animated inner line
                    cv2.line(display, start_point, end_point, (255, 255, 255), 2)
                
                # Draw corner points with pulsing effect
                pulse = int(abs(math.sin(time.time() * 2) * 5) + 8)
                for point in display_polygon:
                    cv2.circle(display, point, pulse, (255, 255, 255), 2)
                    cv2.circle(display, point, 6, self.colors['roi_border'], -1)
                    cv2.circle(display, point, 4, (255, 255, 255), -1)
                
                # Professional label with attractive styling
                center = self.roi_rectangle.get('center', (400, 300))
                label_x = int(center[0] * 800 / self.process_width)
                label_y = int(center[1] * 600 / self.process_height)
                
                label_text = "DETECTION ZONE ACTIVE"
                text_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
                
                # Attractive label background with rounded corners effect
                label_bg_points = np.array([
                    [label_x - text_size[0]//2 - 25, label_y - 25],
                    [label_x + text_size[0]//2 + 25, label_y - 25],
                    [label_x + text_size[0]//2 + 25, label_y + 15],
                    [label_x - text_size[0]//2 - 25, label_y + 15]
                ], dtype=np.int32)
                
                # Gradient background effect
                cv2.fillPoly(display, [label_bg_points], (0, 150, 0))
                cv2.polylines(display, [label_bg_points], True, (255, 255, 255), 2)
                
                cv2.putText(display, label_text, 
                           (label_x - text_size[0]//2, label_y + 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Professional status display
            remaining = 6 - len(self.clicked_points)
            if remaining > 0:
                status = f"SELECT {remaining} MORE POINTS"
                color = self.colors['ui_accent']
            else:
                status = "ZONE READY - PRESS ENTER"
                color = self.colors['roi_border']
            
            cv2.putText(display, status, (20, 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(display, "Enhanced Detection: 10% Confidence Threshold", 
                       (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            
            cv2.imshow('Professional Zone Selection', display)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 13 and self.points_collected:  # Enter
                cv2.destroyWindow('Professional Zone Selection')
                return True
            elif key == 27:  # ESC
                cv2.destroyWindow('Professional Zone Selection')
                return False
    
    def enhanced_detection(self, frame):
        """Enhanced detection with multiple passes for 10% confidence"""
        # Primary detection pass
        results = self.model(frame, 
                           conf=self.detection_confidence,  # 10% threshold
                           iou=self.nms_threshold,
                           verbose=False,
                           imgsz=640,
                           augment=True,  # Test-time augmentation
                           half=False)    # Full precision
        
        if results and len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()
        else:
            boxes = []
            confidences = []
        
        return boxes, confidences
    
    def point_in_roi(self, x, y):
        """Enhanced ROI checking for polygon shape"""
        if not self.roi_rectangle or 'polygon_points' not in self.roi_rectangle:
            return False
        
        # Use ray casting algorithm to check if point is inside polygon
        polygon = self.roi_rectangle['polygon_points']
        n = len(polygon)
        inside = False
        
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        
        return inside
    
    def update_professional_heatmap(self, detections, confidences):
        """Professional heatmap with confidence weighting"""
        self.heatmap_data *= self.heatmap_decay
        
        for detection, conf in zip(detections, confidences):
            x1, y1, x2, y2 = detection[:4]
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            
            # Ensure within bounds
            center_x = max(0, min(self.heatmap_data.shape[1] - 1, center_x))
            center_y = max(0, min(self.heatmap_data.shape[0] - 1, center_y))
            
            # Weighted intensity based on confidence
            intensity = 0.8 + (conf * 1.2)  # Range 0.8-2.0
            radius = max(12, int(20 * conf))  # Radius 12-20 based on confidence
            
            cv2.circle(self.heatmap_data, (center_x, center_y), radius, intensity, -1)
    
    def create_professional_interface(self, frame, detections, confidences, 
                                    count_in_roi, total_count, fps, frame_num):
        """Create professional combined interface"""
        
        # Update statistics
        self.detection_history.append(count_in_roi)
        avg_count = sum(self.detection_history) / len(self.detection_history)
        self.max_people_in_roi = max(self.max_people_in_roi, count_in_roi)
        self.total_frames_processed = frame_num
        
        # Create combined display
        combined = np.zeros((self.combined_height, self.combined_width, 3), dtype=np.uint8)
        combined.fill(25)  # Professional dark background
        
        # Main video area (70% of width, full height - no bottom info bar)
        main_width = int(self.combined_width * 0.7)
        main_height = self.combined_height  # Use full height
        
        # Resize main frame
        main_frame = cv2.resize(frame, (main_width, main_height))
        
        # Draw professional polygon ROI
        if self.roi_rectangle and 'polygon_points' in self.roi_rectangle:
            polygon_points = self.roi_rectangle['polygon_points']
            scale_x = main_width / self.process_width
            scale_y = main_height / self.process_height
            
            # Scale polygon points to main frame size
            scaled_polygon = []
            for point in polygon_points:
                scaled_x = int(point[0] * scale_x)
                scaled_y = int(point[1] * scale_y)
                scaled_polygon.append((scaled_x, scaled_y))
            
            # Create attractive polygon visualization
            polygon_array = np.array(scaled_polygon, dtype=np.int32)
            
            # Professional polygon fill with gradient effect
            overlay = main_frame.copy()
            cv2.fillPoly(overlay, [polygon_array], self.colors['roi_fill'])
            cv2.addWeighted(main_frame, 0.85, overlay, 0.15, 0, main_frame)
            
            # Attractive animated border
            import time
            animation_phase = time.time() * 2
            
            # Draw thick outer border
            cv2.polylines(main_frame, [polygon_array], True, self.colors['roi_border'], 5)
            
            # Draw animated inner border
            border_color = (255, 255, 255) if int(animation_phase) % 2 == 0 else (200, 255, 200)
            cv2.polylines(main_frame, [polygon_array], True, border_color, 2)
            
            # Draw corner indicators with pulsing effect
            pulse_size = int(abs(math.sin(animation_phase) * 4) + 6)
            for point in scaled_polygon:
                # Outer glow effect
                cv2.circle(main_frame, point, pulse_size + 3, (255, 255, 255), 2)
                cv2.circle(main_frame, point, pulse_size, self.colors['roi_border'], -1)
                cv2.circle(main_frame, point, pulse_size - 3, (255, 255, 255), -1)
            
            # Enhanced label with count and attractive styling
            center = self.roi_rectangle.get('center', (self.process_width//2, self.process_height//2))
            center_scaled = (int(center[0] * scale_x), int(center[1] * scale_y))
            
            label = f"DETECTION ZONE | COUNT: {count_in_roi}"
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
            
            # Attractive label background with modern design
            label_x, label_y = center_scaled
            bg_width, bg_height = text_size[0] + 40, 50
            
            # Create rounded rectangle effect for label background
            label_bg = np.array([
                [label_x - bg_width//2, label_y - bg_height//2],
                [label_x + bg_width//2, label_y - bg_height//2],
                [label_x + bg_width//2, label_y + bg_height//2],
                [label_x - bg_width//2, label_y + bg_height//2]
            ], dtype=np.int32)
            
            # Gradient background effect
            cv2.fillPoly(main_frame, [label_bg], (0, 180, 0))
            cv2.polylines(main_frame, [label_bg], True, (255, 255, 255), 3)
            
            # Add inner highlight
            inner_bg = label_bg.copy()
            inner_bg[:, 0] += 3  # Shrink slightly
            inner_bg[:, 1] += 3
            cv2.polylines(main_frame, [inner_bg], True, (200, 255, 200), 1)
            
            cv2.putText(main_frame, label, 
                       (label_x - text_size[0]//2, label_y + 8), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        
        # Draw enhanced detections
        for detection, conf in zip(detections, confidences):
            x1, y1, x2, y2 = detection[:4]
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            
            in_roi = self.point_in_roi(center_x, center_y)
            
            if in_roi:  # Only show detections in ROI
                # Scale coordinates
                x1_scaled = int(x1 * main_width / self.process_width)
                y1_scaled = int(y1 * main_height / self.process_height)
                x2_scaled = int(x2 * main_width / self.process_width)
                y2_scaled = int(y2 * main_height / self.process_height)
                
                # Professional color coding by confidence
                if conf > 0.7:
                    color = self.colors['high_conf']
                    thickness = 3
                elif conf > 0.3:
                    color = self.colors['med_conf']
                    thickness = 2
                else:
                    color = self.colors['low_conf']
                    thickness = 2
                
                # Detection box
                cv2.rectangle(main_frame, (x1_scaled, y1_scaled), 
                             (x2_scaled, y2_scaled), color, thickness)
                
                # Confidence label with background
                conf_text = f'{conf:.2f}'
                text_size = cv2.getTextSize(conf_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                cv2.rectangle(main_frame, (x1_scaled, y1_scaled-25), 
                             (x1_scaled + text_size[0] + 10, y1_scaled-5), color, -1)
                cv2.putText(main_frame, conf_text, (x1_scaled + 5, y1_scaled-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Center point
                center_scaled = (int(center_x * main_width / self.process_width),
                               int(center_y * main_height / self.process_height))
                cv2.circle(main_frame, center_scaled, 4, color, -1)
        
        # Place main frame (full height now)
        combined[:main_height, :main_width] = main_frame
        
        # Right panel (30% width)
        panel_width = self.combined_width - main_width
        panel_x = main_width
        
        # Professional heatmap (top 50% of right panel)
        heatmap_height = int(self.combined_height * 0.5)
        normalized_heatmap = cv2.normalize(self.heatmap_data, None, 0, 255, cv2.NORM_MINMAX)
        heatmap_colored = cv2.applyColorMap(normalized_heatmap.astype(np.uint8), cv2.COLORMAP_JET)
        heatmap_resized = cv2.resize(heatmap_colored, (panel_width, heatmap_height))
        
        # Heatmap title
        cv2.putText(heatmap_resized, 'CROWD DENSITY HEATMAP', (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        combined[:heatmap_height, panel_x:] = heatmap_resized
        
        # Statistics panel (top part) and Bird's Eye View (bottom part)
        stats_height = int((self.combined_height - heatmap_height) * 0.5)  # Top half for stats
        birdeye_height = (self.combined_height - heatmap_height) - stats_height  # Bottom half for bird's eye
        stats_y = heatmap_height
        birdeye_y = heatmap_height + stats_height
        
        # Statistics panel (top part only)
        stats_panel = np.zeros((stats_height, panel_width, 3), dtype=np.uint8)
        stats_panel.fill(40)  # Dark gray
        
        # Simplified statistics (only detection stats)
        stats_data = [
            ("DETECTION STATISTICS", None, True),
            ("", None, False),
            ("Current Count", f"{count_in_roi}", False),
            ("Average Count", f"{avg_count:.1f}", False),
            ("Maximum Count", f"{self.max_people_in_roi}", False),
            ("Total Detected", f"{total_count}", False)
        ]
        
        y_pos = 20
        for label, value, is_header in stats_data:
            if label:  # Skip empty lines
                if is_header:
                    color = self.colors['ui_accent']
                    font_scale = 0.7
                    thickness = 2
                else:
                    color = (255, 255, 255)
                    font_scale = 0.6
                    thickness = 1
                    
                if value:
                    full_text = f"{label}: {value}"
                else:
                    full_text = label
                    
                cv2.putText(stats_panel, full_text, (15, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
            y_pos += 25
        
        # Bird's Eye View panel (bottom part)
        birdeye_panel = np.zeros((birdeye_height, panel_width, 3), dtype=np.uint8)
        birdeye_panel.fill(25)  # Professional dark background
        
        # Add title
        cv2.putText(birdeye_panel, "BIRD'S EYE VIEW", (15, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['ui_accent'], 2)
        
        # Draw ROI zone on bird's eye view (polygon shape)
        if self.roi_rectangle and 'polygon_points' in self.roi_rectangle:
            polygon_points = self.roi_rectangle['polygon_points']
            # Map polygon to bird's eye coordinates with margins
            margin = 15
            available_width = panel_width - 2 * margin
            available_height = birdeye_height - 60  # Leave space for title and stats
            
            birdeye_polygon = []
            for point in polygon_points:
                bx = margin + int((point[0] / self.process_width) * available_width)
                by = 40 + int((point[1] / self.process_height) * available_height)
                birdeye_polygon.append((bx, by))
            
            # Draw attractive polygon on bird's eye view
            polygon_array = np.array(birdeye_polygon, dtype=np.int32)
            
            # Fill polygon with semi-transparent green
            cv2.fillPoly(birdeye_panel, [polygon_array], (0, 100, 0))
            
            # Draw polygon border with attractive styling
            cv2.polylines(birdeye_panel, [polygon_array], True, self.colors['roi_border'], 2)
            cv2.polylines(birdeye_panel, [polygon_array], True, (255, 255, 255), 1)
            
            # Draw corner points
            for point in birdeye_polygon:
                cv2.circle(birdeye_panel, point, 4, self.colors['roi_border'], -1)
                cv2.circle(birdeye_panel, point, 2, (255, 255, 255), -1)
        
        # Draw detection points on bird's eye view
        for detection, conf in zip(detections, confidences):
            x1_det, y1_det, x2_det, y2_det = detection[:4]
            center_x = (x1_det + x2_det) / 2
            center_y = (y1_det + y2_det) / 2
            
            # Map to bird's eye coordinates
            bx = margin + int((center_x / self.process_width) * available_width)
            by = 40 + int((center_y / self.process_height) * available_height)
            
            # Check if in ROI
            in_roi = self.point_in_roi(center_x, center_y)
            
            if in_roi:
                # Size and color based on confidence
                radius = max(3, int(6 * conf))
                cv2.circle(birdeye_panel, (bx, by), radius, (0, 255, 0), -1)
                cv2.circle(birdeye_panel, (bx, by), radius + 1, (255, 255, 255), 1)
            else:
                cv2.circle(birdeye_panel, (bx, by), 2, (100, 100, 100), -1)
        
        # Add bird's eye statistics
        cv2.putText(birdeye_panel, f"Zone Occupancy: {count_in_roi}", 
                   (15, birdeye_height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Place panels
        combined[:heatmap_height, panel_x:] = heatmap_resized
        combined[stats_y:stats_y + stats_height, panel_x:] = stats_panel
        combined[birdeye_y:, panel_x:] = birdeye_panel
        
        # Professional separators for new 3-panel layout
        cv2.line(combined, (main_width, 0), (main_width, self.combined_height), 
                (100, 100, 100), 2)
        cv2.line(combined, (main_width, heatmap_height), 
                (self.combined_width, heatmap_height), (100, 100, 100), 2)
        cv2.line(combined, (main_width, heatmap_height + stats_height), 
                (self.combined_width, heatmap_height + stats_height), (100, 100, 100), 2)
        
        return combined
    
    def process_video_enhanced(self):
        """Enhanced video processing with output video saving"""
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print("Cannot open video file")
            return
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_video = cap.get(cv2.CAP_PROP_FPS)
        
        # Setup video writer for saving output
        output_filename = 'professional_crowd_detection_output.mp4'
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        output_video = cv2.VideoWriter(
            output_filename,
            fourcc,
            fps_video,  # Use original video FPS
            (self.combined_width, self.combined_height)
        )
        
        if not output_video.isOpened():
            print("Warning: Could not open video writer. Video will not be saved.")
            output_video = None
        else:
            print(f"Output video will be saved as: {output_filename}")
        
        print(f"\nProcessing video: {total_frames:,} frames at {fps_video:.1f} FPS")
        print("Enhanced detection with 10% confidence threshold")
        print("Professional interface with comprehensive analytics")
        print("Press 'q' to quit, 's' for screenshot")
        print("Video output will be automatically saved")
        
        cv2.namedWindow('Professional Crowd Detection System', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Professional Crowd Detection System', 1200, 800)
        
        frame_count = 0
        prev_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            process_frame = cv2.resize(frame, (self.process_width, self.process_height))
            
            try:
                # Enhanced detection
                detections, confidences = self.enhanced_detection(process_frame)
                
                # Update heatmap
                self.update_professional_heatmap(detections, confidences)
                
                # Count people in ROI
                count_in_roi = 0
                total_count = len(detections)
                
                for detection, conf in zip(detections, confidences):
                    x1, y1, x2, y2 = detection[:4]
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    
                    if self.point_in_roi(center_x, center_y):
                        count_in_roi += 1
                
                # Calculate FPS
                current_time = time.time()
                display_fps = int(1 / (current_time - prev_time)) if prev_time > 0 else 0
                prev_time = current_time
                
                # Create professional interface
                combined_frame = self.create_professional_interface(
                    process_frame, detections, confidences, count_in_roi, 
                    total_count, display_fps, frame_count
                )
                
                cv2.imshow('Professional Crowd Detection System', combined_frame)
                
                # Save frame to output video
                if output_video is not None:
                    output_video.write(combined_frame)
                
                # Progress update
                if frame_count % 100 == 0:
                    progress = (frame_count / total_frames) * 100
                    print(f"Progress: {progress:.1f}% | Frame {frame_count:,}/{total_frames:,} | People in zone: {count_in_roi}")
                
            except Exception as e:
                print(f"Error processing frame {frame_count}: {e}")
                continue
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('s'):
                cv2.imwrite(f'professional_detection_{frame_count}.jpg', combined_frame)
                print(f"Screenshot saved: professional_detection_{frame_count}.jpg")
        
        # Cleanup
        cap.release()
        if output_video is not None:
            output_video.release()
            print(f"\nOutput video saved successfully: {output_filename}")
        cv2.destroyAllWindows()
        
        print(f"\nProcessing completed!")
        print(f"Frames processed: {frame_count:,}")
        print(f"Maximum people in zone: {self.max_people_in_roi}")
        if output_video is not None:
            print(f"Professional video output: {output_filename}")
            print(f"Video dimensions: {self.combined_width}x{self.combined_height}")
            print(f"Video FPS: {fps_video:.1f}")
        
        # Generate summary report
        self.generate_summary_report(frame_count, total_frames, fps_video)
    
    def generate_summary_report(self, frames_processed, total_frames, video_fps):
        """Generate a summary report of the detection session"""
        avg_count = sum(self.detection_history) / len(self.detection_history) if self.detection_history else 0
        
        report_filename = f"crowd_detection_report_{int(time.time())}.txt"
        
        with open(report_filename, 'w') as f:
            f.write("PROFESSIONAL CROWD DETECTION SYSTEM - ANALYSIS REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            # Session Information
            f.write("SESSION INFORMATION:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Video File: {self.video_path}\n")
            f.write(f"Model Used: Enhanced YOLO (10% confidence)\n")
            f.write(f"Processing Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Video Frames: {total_frames:,}\n")
            f.write(f"Frames Processed: {frames_processed:,}\n")
            f.write(f"Completion Rate: {(frames_processed/total_frames)*100:.1f}%\n")
            f.write(f"Original Video FPS: {video_fps:.1f}\n\n")
            
            # Detection Zone Information
            f.write("DETECTION ZONE INFORMATION:\n")
            f.write("-" * 30 + "\n")
            if self.roi_rectangle:
                (x1, y1), (x2, y2) = self.roi_rectangle['points']
                zone_width = x2 - x1
                zone_height = y2 - y1
                zone_area = zone_width * zone_height
                f.write(f"Zone Dimensions: {zone_width} x {zone_height} pixels\n")
                f.write(f"Zone Area: {zone_area:,} square pixels\n")
                f.write(f"Zone Coordinates: ({x1}, {y1}) to ({x2}, {y2})\n")
                f.write(f"Estimated Real Area: ~{zone_area/10000:.1f} square meters\n\n")
            
            # Detection Statistics
            f.write("CROWD DETECTION STATISTICS:\n")
            f.write("-" * 32 + "\n")
            f.write(f"Maximum People Detected in Zone: {self.max_people_in_roi}\n")
            f.write(f"Average People in Zone: {avg_count:.1f}\n")
            f.write(f"Detection Confidence Threshold: 10%\n")
            f.write(f"Enhanced Detection Mode: Enabled\n")
            f.write(f"Test-Time Augmentation: Enabled\n\n")
            
            # Output Files
            f.write("OUTPUT FILES GENERATED:\n")
            f.write("-" * 25 + "\n")
            f.write(f"Processed Video: professional_crowd_detection_output.mp4\n")
            f.write(f"Analysis Report: {report_filename}\n")
            f.write(f"Video Dimensions: {self.combined_width}x{self.combined_height}\n")
            f.write(f"Video Features: Heatmap, Statistics, ROI Detection\n\n")
            
            # Technical Details
            f.write("TECHNICAL SPECIFICATIONS:\n")
            f.write("-" * 28 + "\n")
            f.write(f"Processing Resolution: {self.process_width}x{self.process_height}\n")
            f.write(f"Display Resolution: {self.combined_width}x{self.combined_height}\n")
            f.write(f"Heatmap Decay Rate: {self.heatmap_decay}\n")
            f.write(f"NMS Threshold: {self.nms_threshold}\n")
            f.write(f"History Buffer Size: 30 frames\n\n")
            
            # Recommendations
            f.write("ANALYSIS INSIGHTS:\n")
            f.write("-" * 18 + "\n")
            if self.max_people_in_roi > 20:
                f.write("- High crowd density detected. Consider crowd management measures.\n")
            elif self.max_people_in_roi > 10:
                f.write("- Moderate crowd density. Monitor during peak hours.\n")
            else:
                f.write("- Low crowd density detected. Normal traffic flow.\n")
            
            f.write(f"- Average occupancy suggests typical usage patterns.\n")
            f.write(f"- Enhanced 10% detection captured subtle movements.\n")
            f.write(f"- Professional heatmap shows crowd concentration areas.\n\n")
            
            f.write("Report generated by Professional Crowd Detection System v2.0\n")
        
        print(f"Detailed analysis report saved: {report_filename}")
        return report_filename

def main():
    MODEL_PATH = r'crowd_detection.pt'
    VIDEO_PATH = r'F:\crowd in retail\2.mp4'
    
    try:
        detector = EnhancedCrowdDetection(MODEL_PATH, VIDEO_PATH)
        if detector.setup_point_selection():
            detector.process_video_enhanced()
        else:
            print("Setup cancelled")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()