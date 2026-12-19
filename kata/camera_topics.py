"""Camera names shared by teaching recordings and the Foxglove Image panels."""

RGBD = {"d435": ("/camera/center/rgb", "/camera/center/depth/image_raw"),
        "gemini336": ("/kaina/camera/gemini336/color", "/kaina/camera/gemini336/depth")}
WRISTS = {side: f"/camera/wrist/{side}/rgb" for side in ("left", "right")}
RGB_TOPICS = {**{camera: topics[0] for camera, topics in RGBD.items()}, **WRISTS}
DP_MASK_TOPIC = "/camera/wrist/dp/segmentation"
D435_CUP_MASK_TOPIC = "/camera/center/cup_mask"
