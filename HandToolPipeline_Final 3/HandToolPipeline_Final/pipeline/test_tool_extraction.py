from sources.youtube import YouTubeSource
from core.depth.resolver import resolve_depth
from core.pointcloud import framepacket_to_pointcloud
from hands.detector import HandDetector
from hands.lifting import lift_hand
from hands.geometry import hand_pointcloud
from tools.extractor import ToolExtractor
import open3d as o3d

# ----------------------------
# Input source
# ----------------------------
src = YouTubeSource("data/sample.mp4")

# ----------------------------
# Modules
# ----------------------------
detector = HandDetector()
extractor = ToolExtractor(hand_margin=0.05)

# ----------------------------
# Phase 4 test loop
# ----------------------------
found = False

while True:
    try:
        frame = src.next()
    except StopIteration:
        print("End of video reached.")
        break

    # Resolve depth (sensor OR MiDaS)
    depth = resolve_depth(frame)

    # Build full scene point cloud
    scene_pcd = framepacket_to_pointcloud(frame, depth)

    # Detect hands (2D)
    hands_2d = detector.detect(frame.rgb)
    print("Detected hands (2D):", len(hands_2d))

    # Skip frames until hands appear
    if len(hands_2d) == 0:
        continue

    # Build hand point clouds
    hand_pcds = []
    for idx, h in enumerate(hands_2d):
        h3d = lift_hand(h, depth, frame.intrinsics)
        hp = hand_pointcloud(scene_pcd, h3d)
        hand_pcds.append(hp)
        print(f"Hand {idx} point count:", len(hp.point.positions))

    # Subtract hands to get tool + background
    tool_pcd = extractor.subtract_hands(scene_pcd, hand_pcds)

    print("Scene points:", len(scene_pcd.point.positions))
    print("Tool points after subtraction:", len(tool_pcd.point.positions))

    # ----------------------------
    # Visualization
    # ----------------------------
    vis = []

    # Hands in RED
    for hp in hand_pcds:
        g = hp.to_legacy()
        g.paint_uniform_color([1.0, 0.0, 0.0])
        vis.append(g)

    # Tool + background in GREEN
    tool = tool_pcd.to_legacy()
    tool.paint_uniform_color([0.0, 1.0, 0.0])
    vis.append(tool)

    o3d.visualization.draw_geometries(vis)
    break

src.close()
