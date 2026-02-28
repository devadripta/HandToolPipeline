from sources.youtube import YouTubeSource
from core.depth.resolver import resolve_depth
from core.pointcloud import framepacket_to_pointcloud
from hands.detector import HandDetector
from hands.lifting import lift_hand
from hands.geometry import hand_pointcloud
from tools.extractor import ToolExtractor
from tools.tracker import ToolTracker
import open3d as o3d

src = YouTubeSource("data/sample.mp4")

detector = HandDetector()
extractor = ToolExtractor(hand_margin=0.05)
tracker = ToolTracker()

trajectory = []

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

    hand_pcds = []
    for h in hands_2d:
        h3d = lift_hand(h, depth, frame.intrinsics)
        hp = hand_pointcloud(scene_pcd, h3d)
        hand_pcds.append(hp)

    tool_candidates = extractor.subtract_hands(scene_pcd, hand_pcds)
    tool_pcd, centroid = tracker.update(tool_candidates)

    if tool_pcd is None:
        continue

    trajectory.append(centroid)

    vis = []
    tool = tool_pcd.to_legacy()
    tool.paint_uniform_color([0, 1, 0])
    vis.append(tool)

    o3d.visualization.draw_geometries(vis)

src.close()

print("Tracked frames:", len(trajectory))
