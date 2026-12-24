#!/usr/bin/env python3
"""
convert_mobilei2v_unet.py — MobileI2V DiT (Mobiledit) → ONNX converter.

Downloads the hybrid_371.pth checkpoint from HuggingFace, creates the
Mobiledit model (vendored at scripts/convert/models/mobiledit.py),
loads only the DiT weights, wraps for ONNX, and exports with
export_onnx() from common/model_utils.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import traceback
from pathlib import Path

import _pickle

import onnx
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

# Add models/ to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models'))

from mobiledit import MobileditONNXWrapper, Attention, mobiledit_300m_P1_D16
from common.model_utils import (
    MODEL_CACHE_DIR,
    enable_cuda_optimizations,
    export_onnx,
    get_device,
    get_torch_dtype,
    verify_onnx,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Checkpoint download
# ---------------------------------------------------------------------------

def download_checkpoint(cache_dir: str) -> str:
    """Download hybrid_371.pth from HuggingFace, return local path."""
    logger.info("Downloading hybrid_371.pth from hustvl/MobileI2V ...")
    path = hf_hub_download(
        repo_id="hustvl/MobileI2V",
        filename="hybrid_371.pth",
        local_dir=cache_dir,
        local_dir_use_symlinks=False,
    )
    logger.info("Downloaded checkpoint to: %s", path)
    return path


# ---------------------------------------------------------------------------
# Model creation
# ---------------------------------------------------------------------------

def create_model(device: torch.device, torch_dtype: torch.dtype) -> torch.nn.Module:
    """Create Mobiledit with the published 720p image-512 configuration."""
    logger.info("Creating Mobiledit-300M with the official linear-attention configuration ...")
    model = mobiledit_300m_P1_D16(
        input_height=23,
        input_width=40,
        # The published hybrid_371.pth checkpoint uses a 2.5x GLU
        # expansion (hidden_size 1152 -> 2880); matching this is required
        # for exact checkpoint tensor shapes.
        mlp_ratio=2.5,
        attn_type="linear",
        ffn_type="glumbconv",
        qk_norm=True,
        y_norm=True,
        y_norm_scale_factor=0.01,
        use_pe=False,
    )
    model = model.to(device=device, dtype=torch_dtype)
    logger.info(
        "Model created (%.2fM params)",
        sum(p.numel() for p in model.parameters()) / 1e6,
    )
    return model


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str,
    device: torch.device,
) -> None:
    """Load DiT weights from the hybrid_371.pth checkpoint.

    The checkpoint has structure
    ``{"state_dict": {...}, "epoch": ..., "rng_state": ...}``
    and may contain extra keys (guide_image embedder, optimizer states)
    that are not part of the Mobiledit model.  Only keys present in
    ``model.state_dict()`` are loaded.

    If ``pos_embed`` shape mismatches (different spatial resolution
    during training), it is skipped so the model keeps its own
    reinitialized value.
    """
    logger.info("Loading checkpoint from %s ...", checkpoint_path)
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except _pickle.UnpicklingError:
        logger.warning(
            "weights_only=True failed — checkpoint contains non-tensor metadata. "
            "Falling back to weights_only=False. "
            "Only proceed if the checkpoint source (hustvl/MobileI2V) is trusted."
        )
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    ckpt_state = checkpoint.get("state_dict", checkpoint)
    model_state = model.state_dict()

    # Filter to only keys that exist in the model
    filtered: dict[str, torch.Tensor] = {}
    skipped_pos_embed = False
    for key, value in ckpt_state.items():
        if key not in model_state:
            logger.debug("  Skipping extra key: %s", key)
            continue
        # Handle pos_embed size mismatch (different spatial resolution)
        if key == "pos_embed" and value.shape != model_state[key].shape:
            logger.warning(
                "pos_embed shape mismatch: checkpoint %s vs model %s — skipping",
                value.shape, model_state[key].shape,
            )
            skipped_pos_embed = True
            continue
        filtered[key] = value.to(device=device)

    extra_count = len(ckpt_state) - len(filtered) - (1 if skipped_pos_embed else 0)
    logger.info(
        "Loaded %d / %d keys (skipped %d extra, %s pos_embed mismatch)",
        len(filtered),
        len(model_state),
        extra_count,
        "1" if skipped_pos_embed else "0",
    )

    # A partially initialized denoiser can still export to ONNX and appear valid,
    # but it will not represent the trained MobileI2V model. Fail closed.
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint/model architecture mismatch; refusing to export an invalid "
            f"denoiser. Missing keys ({len(missing)}): {missing[:12]}; "
            f"unexpected keys ({len(unexpected)}): {unexpected[:12]}"
        )

    logger.info("Checkpoint loaded with an exact parameter-key match.")


# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------

def export_to_onnx(
    model: torch.nn.Module,
    output_path: str,
    device: torch.device,
    torch_dtype: torch.dtype,
    verbose: bool,
) -> str:
    """Wrap the model and export to ONNX."""
    wrapper = MobileditONNXWrapper(model).to(device=device, dtype=torch_dtype)
    wrapper.eval()

    # The distilled 17-frame model operates on a [1,128,3,23,40] latent.
    # Only the first latent frame is conditioned on the input image.
    latent = torch.randn(1, 128, 3, 23, 40, device=device, dtype=torch_dtype)
    timestep = torch.tensor([1000.0], device=device, dtype=torch.float32)
    cond_mask = torch.zeros(1, 3 * 23 * 40, device=device, dtype=torch.float32)
    cond_mask[:, :23 * 40] = 1.0
    flow_score = torch.tensor([2.0], device=device, dtype=torch.float32)

    dummy_inputs = {
        'latent': latent,
        'timestep': timestep,
        'cond_mask': cond_mask,
        'flow_score': flow_score,
    }
    input_names = ['latent', 'timestep', 'cond_mask', 'flow_score']
    output_names = ['denoised_latent']

    dynamic_axes = {
        'latent': {0: 'batch'},
        'timestep': {0: 'batch'},
        'cond_mask': {0: 'batch'},
        'flow_score': {0: 'batch'},
        'denoised_latent': {0: 'batch'},
    }

    output_dir = str(Path(output_path).parent)
    model_name = Path(output_path).stem

    # Monkey-patch vanilla Attention forward to use memory-efficient
    # scaled_dot_product_attention during ONNX export tracing.  This avoids
    # OOM from materializing the full NxN attention matrix on 4 GB GPUs.
    # Restored immediately after export.
    _orig_attn_forward = Attention.forward

    def _memory_efficient_attn_forward(self, x, HW=None, T=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, C)
        q, k, v = qkv.unbind(2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = q.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        if T is None:
            T = 3
        pos_thw = self._compute_rope_positions(q, T, HW)
        q = self.rope(q, pos_thw)
        k = self.rope(k, pos_thw)
        # Memory-efficient path — no O(N²) materialization
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    Attention.forward = _memory_efficient_attn_forward

    try:
        onnx_path = export_onnx(
            model=wrapper,
            model_name=model_name,
            output_dir=output_dir,
            dummy_inputs=dummy_inputs,
            dynamic_axes=dynamic_axes,
            input_names=input_names,
            output_names=output_names,
            verbose=verbose,
        )
    finally:
        Attention.forward = _orig_attn_forward

    logger.info("ONNX exported to: %s", onnx_path)

    # Verify the exact runtime signature and conditioning tensor shapes.
    latent_verify = torch.randn(1, 128, 3, 23, 40, device='cpu', dtype=torch.float32)
    timestep_verify = torch.tensor([760.0], dtype=torch.float32, device='cpu')
    cond_mask_verify = torch.zeros(1, 3 * 23 * 40, dtype=torch.float32, device='cpu')
    cond_mask_verify[:, :23 * 40] = 1.0
    flow_score_verify = torch.tensor([2.0], dtype=torch.float32, device='cpu')

    model_input_names = [i.name for i in onnx.load(onnx_path).graph.input]
    feeds = {
        'latent': latent_verify.numpy(),
        'timestep': timestep_verify.numpy(),
        'cond_mask': cond_mask_verify.numpy(),
        'flow_score': flow_score_verify.numpy(),
    }
    if set(model_input_names) != set(feeds):
        raise RuntimeError(
            f"Exported ONNX inputs {model_input_names} do not match runtime contract {list(feeds)}"
        )
    # Structural validity alone is insufficient: require ONNX Runtime to
    # execute the graph with the exact runtime tensor contract before publishing.
    verify_onnx(
        onnx_path,
        feeds=feeds,
        expected_output_names=output_names,
    )

    return str(onnx_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert MobileI2V DiT (Mobiledit) to ONNX",
    )
    parser.add_argument(
        '--output', '-o', type=str, default='mobilei2v_unet.onnx',
        help='Output ONNX file path (default: mobilei2v_unet.onnx)',
    )
    parser.add_argument(
        '--device', type=str, default=None,
        help='Override device (cuda / cpu)',
    )
    parser.add_argument(
        '--verbose', '-v', action='store_true',
        help='Print export progress',
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(levelname)s %(message)s',
    )

    # Device selection
    if args.device:
        device = torch.device(args.device)
    else:
        device = get_device()

    torch_dtype = get_torch_dtype(device)

    if device.type == 'cuda':
        enable_cuda_optimizations(device)

    logger.info("Device: %s  |  dtype: %s", device, torch_dtype)

    # Pipeline
    checkpoint_path = download_checkpoint(str(MODEL_CACHE_DIR))
    model = create_model(device, torch_dtype)
    load_checkpoint(model, checkpoint_path, device)
    model.eval()
    export_to_onnx(model, args.output, device, torch_dtype, args.verbose)

    logger.info("=== Conversion complete ===")


# ---------------------------------------------------------------------------
# Pipeline entry point (for convert_all.py)
# ---------------------------------------------------------------------------

def convert_mobilei2v_unet(
    output_dir: Path,
    *,
    device: torch.device,
    verbose: bool = False,
) -> Path:
    """Full pipeline: download checkpoint → create model → load weights → export ONNX.

    Args:
        output_dir: Directory to write ``mobilei2v_unet.onnx`` into.
        device:     Target device (cuda or cpu).
        verbose:    Print ONNX export progress.

    Returns:
        Path to the exported ``.onnx`` file.
    """
    logger.info("=== MobileI2V UNet (Mobiledit) Conversion ===")
    torch_dtype = get_torch_dtype(device)

    if device.type == 'cuda':
        enable_cuda_optimizations(device)

    logger.info("Device: %s  |  dtype: %s", device, torch_dtype)

    checkpoint_path = download_checkpoint(str(MODEL_CACHE_DIR))
    model = create_model(device, torch_dtype)
    load_checkpoint(model, checkpoint_path, device)
    model.eval()

    output_path = str(output_dir / 'mobilei2v_unet.onnx')
    onnx_path = export_to_onnx(model, output_path, device, torch_dtype, verbose)
    return Path(onnx_path)


if __name__ == '__main__':
    main()
