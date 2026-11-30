"""Frozen TurboVLA RoboTwin policy (BERT + DINOv3 + fusion + ACT decoder)."""

import types
from contextlib import nullcontext
import torch
from ..paths import BERT, DINOV3, FOUNDATION, POLICY_CONFIG, add_backbone_to_path


def _architecture_only():
    """BERT/DINOv3 are built from their configs; all tensors come from the foundation checkpoint."""
    from transformers import AutoConfig, AutoModel
    local = {str(BERT), str(DINOV3)}
    original = AutoModel.from_pretrained

    def build(path, *args, **kwargs):
        if str(path) in local:
            return AutoModel.from_config(AutoConfig.from_pretrained(path, local_files_only=True), attn_implementation='sdpa')
        return original(path, *args, **kwargs)
    AutoModel.from_pretrained = build


def _encode_postnorm(self, pixel_values):
    height, width = pixel_values.shape[-2:]
    if height % self.patch_size or width % self.patch_size:
        raise ValueError('DINO image size must be divisible by patch size')
    expected = (height//self.patch_size)*(width//self.patch_size)
    if self.config.compute_precision == 'bf16':
        pixel_values = pixel_values.to(torch.bfloat16)
    amp = (torch.autocast('cuda', dtype=torch.bfloat16)
           if self.config.compute_precision == 'bf16_autocast' and pixel_values.device.type == 'cuda' else nullcontext())
    with (torch.no_grad() if self.config.frozen else nullcontext()), amp:
        tokens = self.backbone(pixel_values=pixel_values, output_hidden_states=False, return_dict=True).last_hidden_state
    if tokens.shape[1] == expected+self.prefix_tokens:
        return tokens[:, self.prefix_tokens:, :]
    if tokens.shape[1] == expected:
        return tokens
    raise RuntimeError('Unexpected DINO token layout')


def load_policy():
    add_backbone_to_path()
    _architecture_only()
    import yaml
    from omegaconf import OmegaConf
    from starVLA.model.framework.VLM4A.TurboVLA import TurboVLAFramework
    config = yaml.safe_load(POLICY_CONFIG.read_text())
    config['framework']['dinov3'].update(model_path=str(DINOV3), local_files_only=True)
    config['framework']['text'].update(bert_path=str(BERT), model_path=str(BERT), local_files_only=True)
    policy = TurboVLAFramework(OmegaConf.create(config))
    policy.load_state_dict(torch.load(FOUNDATION, map_location='cpu', weights_only=True, mmap=True), strict=True)
    # Patch tokens after DINOv3's final LayerNorm, as used by the released 150k EMA checkpoint.
    encoder = policy.model.vision_encoder
    encoder._encode_images = types.MethodType(_encode_postnorm, encoder)
    policy.to('cuda', dtype=torch.bfloat16).requires_grad_(False).eval()
    return policy


def encode_cache(policy, pixels):
    """Cache the BF16 input of the projection's final LayerNorm (lossless w.r.t. the native forward)."""
    captured = []
    hook = policy.model.vision_projection.output_norm.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach()))
    try:
        policy.model.encode_vision(pixels)
    finally:
        hook.remove()
    return captured[0].flatten(1, 2)


def restore_cache(core, packed):
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        tokens = core.vision_projection.output_norm(packed.reshape(-1, 3, 196, 256))
        return core._position_visual_tokens(tokens).flatten(1, 2)
