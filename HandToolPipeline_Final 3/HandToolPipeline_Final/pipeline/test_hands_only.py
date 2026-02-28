
from sources.youtube import YouTubeSource
from core.depth.resolver import resolve_depth
from core.pointcloud import framepacket_to_pointcloud
from hands.detector import HandDetector
from hands.lifting import lift_hand
from hands.geometry import hand_pointcloud
import open3d as o3d

src = YouTubeSource("data/sample.mp4")
det = HandDetector()

while True:
    try:
        frame = src.next()
    except StopIteration:
        break

    depth = resolve_depth(frame)
    pcd = framepacket_to_pointcloud(frame, depth)
    hands2d = det.detect(frame.rgb)

    geoms = []
    for h in hands2d:
        h3d = lift_hand(h, depth, frame.intrinsics)
        hp = hand_pointcloud(pcd, h3d)
        geoms.append(hp.to_legacy())

    if geoms:
        o3d.visualization.draw_geometries(geoms)
        break

src.close()
