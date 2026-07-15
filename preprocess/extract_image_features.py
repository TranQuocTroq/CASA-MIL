"""Image feature extraction from skull-stripped NIfTI volumes.

Loads the UniMed-CLIP ViT-L/14 visual encoder and extracts per-slice
feature vectors from skull-stripped NIfTI files.  Each valid axial slice is
pre-processed (percentile normalisation → 8-bit → RGB → CLIP transforms)
before being fed to the encoder in batches.

The resulting feature tensor of shape (S, D) — where S is the number of
valid slices and D is the encoder output dimension — is saved as a PyTorch
``.pt`` file, one per patient case.

Usage:
    python preprocess/extract_image_features.py \\
        --weights_path  /path/to/unimed_clip_vit_l14.pt \\
        --nifti_dir     /path/to/stripped_nifti/ \\
        --output_dir    /path/to/output_features/ \\
        --gpu_id        0 \\
        --batch_size    32
"""

import argparse
import gc
import glob
import os
import re

import nibabel as nib
import numpy as np
import open_clip
import torch
from PIL import Image


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_visual_encoder(weights_path: str, device: str):
    """Load the UniMed-CLIP ViT-L/14 visual encoder from a checkpoint.

    Only the visual branch is retained in memory after loading; the text
    encoder is discarded to reduce VRAM usage during feature extraction.

    Args:
        weights_path: Path to the ``unimed_clip_vit_l14*.pt`` checkpoint.
        device: Target device string (e.g. ``"cuda:0"`` or ``"cpu"``).

    Returns:
        Tuple of (visual_model, preprocess_fn) where ``visual_model`` is an
        ``nn.Module`` in eval mode and ``preprocess_fn`` is the standard CLIP
        image transform.

    Raises:
        RuntimeError: If no visual weights are found in the checkpoint.
    """
    print(f"  [loader] Loading model onto {device} ...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14-336-quickgelu", pretrained=None, device="cpu"
    )

    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)

    if any(k.startswith("module.") for k in state_dict):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

    missing, _ = model.load_state_dict(state_dict, strict=False)

    visual_keys = [k for k in state_dict if k.startswith("visual")]
    if not visual_keys:
        raise RuntimeError("No visual weights found in checkpoint.")
    print(f"  [loader] Visual keys loaded: {len(visual_keys)}")

    visual_model = model.visual.to(device).eval()

    del checkpoint, state_dict, model
    gc.collect()
    torch.cuda.empty_cache()

    return visual_model, preprocess


# ---------------------------------------------------------------------------
# NIfTI slice preprocessing
# ---------------------------------------------------------------------------

def extract_valid_slices(nifti_path: str, preprocess_fn, slice_axis: int = 2) -> list:
    """Load a NIfTI volume and return preprocessed tensors for valid slices.

    A slice is considered valid if:
    - Its intensity range exceeds 1e-6 (not a blank plane).
    - Its standard deviation after 8-bit conversion exceeds 3 (not flat).

    Each valid slice undergoes percentile-based contrast normalisation before
    conversion to an 8-bit grayscale PNG and application of the CLIP transform.

    Args:
        nifti_path: Path to the skull-stripped ``.nii.gz`` file.
        preprocess_fn: CLIP image pre-processing callable.
        slice_axis: Axis along which axial slices are extracted (default 2 = z).

    Returns:
        List of preprocessed image tensors ready for batch inference.
    """
    try:
        img_nii = nib.load(nifti_path)
        data    = img_nii.get_fdata().astype(np.float32)
    except Exception as exc:
        print(f"  [!] Failed to read {nifti_path}: {exc}")
        return []

    # Reorder axes for non-axial orientations.
    if slice_axis == 0:
        data = np.transpose(data, (2, 1, 0))
    elif slice_axis == 1:
        data = np.transpose(data, (2, 0, 1))

    n_slices      = data.shape[2]
    valid_tensors = []

    for i in range(n_slices):
        sl = data[:, :, i]

        if np.max(sl) - np.min(sl) < 1e-6:
            continue

        # Percentile-based contrast stretch (robust to outlier intensities).
        p_low, p_high = np.percentile(sl, 1), np.percentile(sl, 99)
        sl = np.clip(sl, p_low, p_high)

        sl_range = sl.max() - sl.min()
        if sl_range < 1e-6:
            continue

        sl_8bit = ((sl - sl.min()) / sl_range * 255).astype(np.uint8)

        if sl_8bit.std() < 3:
            continue

        pil_img = Image.fromarray(sl_8bit).convert("RGB")
        valid_tensors.append(preprocess_fn(pil_img))

    return valid_tensors


# ---------------------------------------------------------------------------
# Main extraction loop
# ---------------------------------------------------------------------------

def extract_features(
    weights_path: str,
    nifti_dir: str,
    output_dir: str,
    gpu_id: int = 0,
    batch_size: int = 32,
) -> None:
    """Extract and save per-case feature tensors for all NIfTI files.

    Iterates over all ``mri-*_stripped.nii*`` files in ``nifti_dir`` sorted
    by numeric case ID, skips already-processed cases, and writes one ``.pt``
    file per case to ``output_dir``.

    Args:
        weights_path: Path to the UniMed-CLIP checkpoint.
        nifti_dir: Directory containing skull-stripped NIfTI volumes.
        output_dir: Destination directory for feature tensors.
        gpu_id: CUDA device index (default 0).
        batch_size: Number of slices per forward pass (default 32).
    """
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    model, preprocess = load_visual_encoder(weights_path, device)
    os.makedirs(output_dir, exist_ok=True)

    nifti_files = sorted(
        glob.glob(os.path.join(nifti_dir, "mri-*_stripped.nii*")),
        key=lambda x: int(re.search(r"mri-(\d+)_stripped", os.path.basename(x)).group(1)),
    )
    print(f"Found {len(nifti_files)} NIfTI files. Starting extraction ...\n")

    for fpath in nifti_files:
        match = re.search(r"mri-(\d+)_stripped", os.path.basename(fpath))
        if not match:
            continue

        idx       = match.group(1)
        save_name = f"MRI_{int(idx):02d}.pt"
        save_path = os.path.join(output_dir, save_name)

        if os.path.exists(save_path):
            print(f"  [skip] {save_name} already exists.")
            continue

        tensors = extract_valid_slices(fpath, preprocess, slice_axis=2)
        n_valid = len(tensors)

        if n_valid == 0:
            print(f"  [warn] {os.path.basename(fpath)}: no valid slices.")
            continue

        feats_list = []
        # Run in full float32 precision to preserve the embedding distribution.
        with torch.no_grad():
            for i in range(0, n_valid, batch_size):
                batch = torch.stack(tensors[i : i + batch_size]).to(device)
                out   = model(batch)
                if isinstance(out, tuple):
                    out = out[0]
                feats_list.append(out.cpu())

        feats = torch.cat(feats_list, dim=0)
        torch.save(feats, save_path)
        print(f"  [done] {save_name}: {n_valid} slices -> {tuple(feats.shape)}")

    print("\nFeature extraction complete.")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Extract UniMed-CLIP image features from NIfTI volumes.")
    parser.add_argument("--weights_path", required=True, help="Path to UniMed-CLIP checkpoint (.pt)")
    parser.add_argument("--nifti_dir",    required=True, help="Directory of skull-stripped NIfTI files")
    parser.add_argument("--output_dir",   required=True, help="Output directory for feature tensors")
    parser.add_argument("--gpu_id",       type=int, default=0,  help="CUDA device index (default: 0)")
    parser.add_argument("--batch_size",   type=int, default=32, help="Slices per forward pass (default: 32)")
    args = parser.parse_args()

    extract_features(
        weights_path=args.weights_path,
        nifti_dir=args.nifti_dir,
        output_dir=args.output_dir,
        gpu_id=args.gpu_id,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
