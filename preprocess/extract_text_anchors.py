"""Text anchor extraction for CASA-MIL using UniMed-CLIP.

Reads a CSV of class-level prompts, encodes them with the UniMed-CLIP
ViT-L/14 (BERT-Large) text encoder, and saves the resulting anchor tensor.

Two representations are produced and evaluated:
- Raw      — mean-pooled, L2-normalised per-class embeddings.
- Projected — Raw embeddings with the global semantic mean subtracted and
              re-normalised, which increases inter-class discriminability.

Only the Projected tensor is saved to disk for use as text anchors during
CASA-MIL training.

Input CSV format:
    class_name,prompt
    Normal,"Normal brain MRI showing ..."
    WMH,"White matter hyperintensities ..."
    ...

Usage:
    python preprocess/extract_text_anchors.py \\
        --prompts_csv  /path/to/brain_prompts_5class.csv \\
        --weights_path /path/to/unimed_clip_vit_l14_large_text_encoder.pt \\
        --output_dir   /path/to/output/ \\
        --output_name  text_anchors.pt
"""

import argparse
import os
import sys
import subprocess

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# UniMed-CLIP environment setup
# ---------------------------------------------------------------------------

def setup_unimed_clip(unimed_dir: str) -> None:
    """Clone and install UniMed-CLIP, resolving open_clip namespace conflicts.

    Ensures the UniMed-CLIP ``src/`` directory takes priority in ``sys.path``
    so the correct ``open_clip`` version is used regardless of any system-wide
    installation.

    Args:
        unimed_dir: Local path where the UniMed-CLIP repository will be cloned.
    """
    if not os.path.exists(unimed_dir):
        print("Cloning UniMed-CLIP ...")
        subprocess.run(
            ["git", "clone", "https://github.com/mbzuai-oryx/UniMed-CLIP.git", unimed_dir],
            check=True,
        )

    subprocess.run(["pip", "uninstall", "-y", "open-clip-torch", "open_clip"], capture_output=True)
    subprocess.run(["pip", "install", "-e", unimed_dir, "-q"], check=True)
    subprocess.run(
        ["pip", "install", "huggingface_hub", "transformers", "ftfy", "regex", "timm<1.0.0", "-q"],
        check=True,
    )

    src_path = os.path.join(unimed_dir, "src")
    for mod in list(sys.modules):
        if mod == "open_clip" or mod.startswith("open_clip."):
            del sys.modules[mod]

    if src_path in sys.path:
        sys.path.remove(src_path)
    sys.path.insert(0, src_path)


def patch_torch_load() -> None:
    """Disable the ``weights_only`` restriction introduced in PyTorch 2.6.

    UniMed-CLIP checkpoints contain non-tensor objects, so ``weights_only=True``
    raises an error.  This patch forces ``weights_only=False`` globally.
    """
    if not hasattr(torch, "_patched_load_done"):
        _orig = torch.load

        def _patched(*args, **kwargs):
            kwargs["weights_only"] = False
            return _orig(*args, **kwargs)

        torch.load               = _patched
        torch._patched_load_done = True


# ---------------------------------------------------------------------------
# Anchor extraction
# ---------------------------------------------------------------------------

def extract_anchors(
    prompts_csv: str,
    weights_path: str,
    output_dir: str,
    output_name: str = "text_anchors.pt",
    unimed_dir: str = "/tmp/UniMed-CLIP",
) -> None:
    """Extract and save projected text anchors for all classes.

    Args:
        prompts_csv: Path to the prompt CSV file (columns: ``class_name``,
                     ``prompt``).
        weights_path: Path to the UniMed-CLIP BERT-Large checkpoint.
        output_dir: Directory where the anchor tensor will be saved.
        output_name: Filename for the output tensor (default
                     ``"text_anchors.pt"``).
        unimed_dir: Directory used for the UniMed-CLIP clone.
    """
    setup_unimed_clip(unimed_dir)
    patch_torch_load()

    from open_clip import create_model_and_transforms, HFTokenizer  # noqa: E402

    df      = pd.read_csv(prompts_csv)
    classes = sorted(df["class_name"].unique().tolist())
    print(f"Classes detected: {classes}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model on {device} ...")

    model, _, _ = create_model_and_transforms(
        "ViT-L-14-336-quickgelu",
        pretrained="",
        text_encoder_name="bert-large-uncased",
        device=device,
        force_quick_gelu=True,
    )
    checkpoint = torch.load(weights_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    if any(k.startswith("module.") for k in state_dict):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)
    model.to(device).eval()

    tokenizer = HFTokenizer("bert-large-uncased", context_length=256)

    # --- Pass 1: raw per-class embeddings ---
    raw_embeddings = []
    with torch.no_grad():
        for cls in classes:
            cls_prompts = df[df["class_name"] == cls]["prompt"].tolist()
            texts       = tokenizer(cls_prompts).to(device)
            text_feats  = (
                model.encode_text(texts)
                if hasattr(model, "encode_text")
                else model.text_encoder(texts)
            )
            mean_feat      = text_feats.mean(dim=0, keepdim=True)
            norm_feat      = F.normalize(mean_feat.float(), p=2, dim=-1)
            raw_embeddings.append(norm_feat)

    raw_features  = torch.cat(raw_embeddings, dim=0)       # (C, D)
    global_mean   = F.normalize(raw_features.mean(dim=0, keepdim=True), p=2, dim=-1)

    # --- Pass 2: evaluate raw vs projected, print similarity matrices ---
    final_anchors = None
    num_classes   = len(classes)

    for mode in ("Raw", "Projected"):
        if mode == "Raw":
            feats = raw_features
        else:
            projected = []
            for i in range(num_classes):
                v          = raw_features[i : i + 1]
                projection = torch.sum(v * global_mean, dim=-1, keepdim=True) * global_mean
                projected.append(F.normalize(v - projection, p=2, dim=-1))
            feats         = torch.cat(projected, dim=0)
            final_anchors = feats

        sim_matrix = (feats @ feats.T).cpu().numpy()
        off_diag   = [sim_matrix[i, j] for i in range(num_classes)
                      for j in range(num_classes) if i != j]
        mean_sim   = float(np.mean(off_diag))

        print(f"\n--- {mode} cosine similarity matrix ---")
        header = " " * 14 + "".join(f"{c:<14}" for c in classes)
        print(header)
        for i, cls in enumerate(classes):
            row = f"{cls:<14}" + "".join(f"{sim_matrix[i, j]:12.4f}  " for j in range(num_classes))
            print(row)
        print(f"Mean off-diagonal similarity: {mean_sim:.4f}")

    # --- Save projected anchors ---
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, output_name)
    torch.save(final_anchors.cpu(), out_path)
    print(f"\nSaved text anchors {list(final_anchors.shape)} -> {out_path}")

    del model
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Extract projected text anchors with UniMed-CLIP.")
    parser.add_argument("--prompts_csv",  required=True, help="Path to class prompt CSV")
    parser.add_argument("--weights_path", required=True, help="Path to UniMed-CLIP BERT-Large checkpoint")
    parser.add_argument("--output_dir",   required=True, help="Output directory for the anchor tensor")
    parser.add_argument("--output_name",  default="text_anchors.pt", help="Output filename (default: text_anchors.pt)")
    parser.add_argument("--unimed_dir",   default="/tmp/UniMed-CLIP", help="Directory for UniMed-CLIP clone")
    args = parser.parse_args()

    extract_anchors(
        prompts_csv=args.prompts_csv,
        weights_path=args.weights_path,
        output_dir=args.output_dir,
        output_name=args.output_name,
        unimed_dir=args.unimed_dir,
    )


if __name__ == "__main__":
    main()
