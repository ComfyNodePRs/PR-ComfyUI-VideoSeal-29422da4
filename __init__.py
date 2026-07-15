"""
ComfyUI-VideoSeal
==================
Custom nodes for Meta's VideoSeal — watermark embedding & detection
for images and video, directly inside ComfyUI.

Nodes:
  - VideoSealModelLoader   : load a pretrained model (videoseal / pixelseal / chunkyseal)
  - VideoSealEmbed         : embed a binary watermark
  - VideoSealDetect        : detect / extract a watermark
  - VideoSealMessage       : generate a custom binary message string
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

WEB_DIRECTORY = "./web"
