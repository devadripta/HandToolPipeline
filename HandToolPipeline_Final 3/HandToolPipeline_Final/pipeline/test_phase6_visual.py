import cv2

from sources.video import VideoSource   # or depth sources below
from core.depth.resolver import resolve_depth
from core.pointcloud import framepacket_to_pointcloud
from hands.detector import HandDetector
from hands.lifting import lift_hand
from hands.geometry import hand_pointcloud
from tools.extractor import ToolExtractor
from tools.tracker import ToolTracker
from hands.mano_tracker import MANOTracker

from analysis.hand_metrics import enclosed_area, grasp_aperture
from analysis.tool_metrics import ToolMotion
from analysis.interaction_metrics import hand_tool_distance, grasp_contact
from analysis.feedback import generate_feedback

from visualization.overlay import OverlayRenderer

# -------- Choose ONE source --------
src = VideoSource("data/sample.mp4")
# src = DepthVideoSource(...)
# src = LiveDepthSource(...)

detector = HandDetector()
extractor = ToolExtractor()
tracker = ToolTracker()
tool_motion = ToolMotion()
mano = MANOTracker()
overlay = OverlayRenderer(trail_len=40)

while True:
    framepkt = src.next()
    if framepkt is None:
        break

    rgb = framepkt.rgb.copy()
    intr = framepkt.intrinsics  # (fx, fy, cx, cy)

    depth = resolve_depth(framepkt)
    scene_pcd = framepacket_to_pointcloud(framepkt, depth)

    hands_2d = detector.detect(rgb)

    if len(hands_2d) == 0:
        cv2.imshow("HandPipe", rgb)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        continue

    # Use first hand for metrics; overlay supports both
    h = hands_2d[0]
    hand3d = lift_hand(h, depth, intr)
    hand3d = mano.fit(hand3d)

    tool_candidates = extractor.subtract_hands(
        scene_pcd, [hand_pointcloud(scene_pcd, hand3d)]
    )
    tool_pcd, centroid = tracker.update(tool_candidates)
    if centroid is None:
        continue

    stats = tool_motion.update(centroid)

    area = enclosed_area(hand3d)
    aperture = grasp_aperture(hand3d)
    dist = hand_tool_distance(hand3d, centroid)
    contact = grasp_contact(dist)

    feedback = generate_feedback(area, aperture, stats["speed"], contact)

    # ---- Draw overlays ----
    rgb = overlay.draw_hands(rgb, hands_2d)
    rgb = overlay.draw_tool_envelope(rgb, tool_pcd, intr)
    rgb = overlay.draw_tool_centroid(rgb, centroid, intr)
    rgb = overlay.draw_feedback(rgb, feedback)

    cv2.imshow("HandPipe", rgb)
    if cv2.waitKey(1) & 0xFF == 27:
        break

src.close()
cv2.destroyAllWindows()
