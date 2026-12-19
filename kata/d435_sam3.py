"""Segment bowls in the D435 color image using Meta SAM3."""
import cv2
import numpy as np
from PIL import Image
import torch


class Sam3CupMask:
    prompt = "round open bowl"

    def __init__(self, bundle):
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        model = build_sam3_image_model(
            bpe_path=str(bundle / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
            checkpoint_path=str(bundle / "sam3.pt"),
            load_from_HF=False, enable_inst_interactivity=False, device="cuda",
        ).eval()
        self.processor = Sam3Processor(model, device="cuda", confidence_threshold=.25)
        self.segment(np.zeros((720, 1280, 3), dtype=np.uint8))

    @torch.inference_mode()
    def segment(self, rgb):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.processor.set_image(Image.fromarray(rgb))
            state = self.processor.set_text_prompt(prompt=self.prompt, state=state)
        mask = state["masks"][:, 0].any(dim=0).cpu().numpy()
        quality = dict(model="facebook/sam3", prompt=self.prompt,
                       boxes_px=state["boxes"].round().int().cpu().tolist(),
                       scores=state["scores"].float().cpu().tolist())
        return mask, quality

    def detect(self, frame):
        bgr = cv2.imdecode(np.frombuffer(frame["color"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (frame["height"], frame["width"]):
            raise ValueError("D435: RGB and aligned depth dimensions differ")
        return self.segment(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
