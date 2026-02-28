from sources.youtube import YouTubeSource
from core.depth.resolver import resolve_depth
from core.pointcloud import framepacket_to_pointcloud
from hands.detector import HandDetector
from hands.lifting import lift_hand
from hands.geometry import hand_pointcloud
from tools.extractor import ToolExtractor
from tools.tracker import ToolTracker

from analysis.hand_metrics import enclosed_area, finger_separation, grasp_aperture
from analysis.tool_metrics import ToolMotion
from analysis.interaction_metrics import hand_tool_distance, grasp_contact
from analysis.feedback import generate_feedback

src = YouTubeSource("data/sample.mp4")

detector = HandDetector()
extractor = ToolExtractor()
tracker = ToolTracker()
tool_motion = ToolMotion()

while True:
    try:
        frame = src.next()
    except StopIteration:
        break

    depth = resolve_depth(frame)
    scene_pcd = framepacket_to_pointcloud(frame, depth)

    hands_2d = detector.detect(frame.rgb)
    if len(hands_2d) == 0:
        continue

    h = hands_2d[0]
    hand3d = lift_hand(h, depth, frame.intrinsics)

    tool_candidates = extractor.subtract_hands(scene_pcd, [
        hand_pointcloud(scene_pcd, hand3d)
    ])

    tool_pcd, centroid = tracker.update(tool_candidates)
    if tool_pcd is None:
        continue

    tool_stats = tool_motion.update(centroid)

    area = enclosed_area(hand3d)
    aperture = grasp_aperture(hand3d)
    dist = hand_tool_distance(hand3d, centroid)
    contact = grasp_contact(dist)

    feedback = generate_feedback(
        area, aperture, tool_stats["speed"], contact
    )

    print({
        "hand_area": area,
        "aperture": aperture,
        "tool_speed": tool_stats["speed"],
        "hand_tool_dist": dist,
        "feedback": feedback
    })

src.close()
