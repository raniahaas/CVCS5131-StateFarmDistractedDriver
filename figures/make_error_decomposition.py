"""Split F-I's final-fold predictions into image and pose evidence (Section 6 of the paper).

Usage:
    uv run python -m figures.make_error_decomposition

The classifier is linear on the concatenated image and pose features, so the logit gap between the
predicted and the true class is exactly an image term plus a pose term plus a bias term. The class
activation peak is the largest positive cell of the 7 x 7 map that Grad-CAM draws, in logit units
and without the per-map rescaling, so peaks can be compared between classes. No model is trained.

Needs the dataset index, the image and keypoint caches, ``checkpoint.pkl`` and
``final_model_F-I.pt`` (the last-fold model) from the main study. Writes
``outputs/main/table_error_decomposition.csv`` and ``table_error_decomposition_cases.csv``.

AI-generated with Claude for a one-off analysis of the saved results. The authors checked it.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from figures.common import IMG_SIZE, InferenceNet, pose_features

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "outputs" / "main"
INDEX_CSV = ROOT / "data" / "state-farm-distracted-driver-detection" / "driver_imgs_list.csv"
CONFIG = "F: Full (confusion + pose) (ImageNet)"
CASES: tuple[str, ...] = ("img_95501.jpg", "img_72287.jpg", "img_97284.jpg")  # Figure 3, cols. 1-3
BATCH = 64


@torch.no_grad()
def decompose(
    net: InferenceNet,
    images: np.ndarray,
    pose: torch.Tensor,
    target: np.ndarray,
    chosen: np.ndarray,
) -> pd.DataFrame:
    """Split each frame's predicted-versus-true logit gap into its terms.

    Args:
        net: The trained F-I model in eval mode.
        images: Frames, uint8 [N, 3, H, W].
        pose: Body-centered pose vectors [N, 19].
        target: True class of each frame [N].
        chosen: Class the notebook predicted [N]. It ran in mixed precision, so a recomputed argmax
            can differ on a few tied frames.

    Returns:
        One row per frame with the predicted class, its probability, the gap terms and the peaks.
    """
    linear = net.classifier[1]
    weight, bias = linear.weight, linear.bias
    n_vis = weight.shape[1] - 64
    parts: list[pd.DataFrame] = []
    for start in range(0, len(images), BATCH):
        fmap, f_vis = net.encode(torch.from_numpy(images[start : start + BATCH]).float() / 255)
        f_pose = net.pose_mlp(pose[start : start + BATCH])
        true = torch.from_numpy(target[start : start + BATCH]).long()
        pred = torch.from_numpy(chosen[start : start + BATCH]).long()
        probs = linear(torch.cat([f_vis, f_pose], dim=1)).softmax(1)
        prob = probs.gather(1, pred[:, None])[:, 0]
        diff = weight[pred] - weight[true]
        peaks = [
            torch.einsum("bc,bchw->bhw", weight[c, :n_vis], fmap).clamp(min=0).amax(dim=(1, 2))
            for c in (pred, true)
        ]
        columns: dict[str, torch.Tensor] = {
            "pred": pred,
            "prob": prob,
            "image": (diff[:, :n_vis] * f_vis).sum(1),
            "pose": (diff[:, n_vis:] * f_pose).sum(1),
            "bias": bias[pred] - bias[true],
            "peak_pred": peaks[0],
            "peak_true": peaks[1],
        }
        parts.append(pd.DataFrame({name: values.numpy() for name, values in columns.items()}))
    table = pd.concat(parts, ignore_index=True)
    table["gap"] = table["image"] + table["pose"] + table["bias"]
    return table


def main() -> None:
    """Decompose every final-fold frame and save the summary and the three Figure 3 cases."""
    index = pd.read_csv(INDEX_CSV)
    index = index.sort_values(["classname", "subject", "img"]).reset_index(drop=True)
    with open(MAIN / "checkpoint.pkl", "rb") as file:  # written by our own notebook
        oof = pickle.load(file)["OOF"][CONFIG]
    rows, target = np.asarray(oof["va_idx"][-1]), np.asarray(oof["y"][-1])
    frames = np.load(ROOT / "cache" / f"images_n{len(index)}_s{IMG_SIZE}.npy", mmap_mode="r")
    kp = np.load(ROOT / "cache" / f"keypoints_n{len(index)}.npz")
    pose = pose_features(
        torch.from_numpy(kp["kps"][rows]).float(), torch.from_numpy(kp["det"][rows]).float()
    )
    net = InferenceNet(use_pose=True)
    state = torch.load(MAIN / "final_model_F-I.pt", map_location="cpu", weights_only=True)
    missing, _ = net.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"F-I checkpoint is missing {missing}")
    probs = np.asarray(oof["probs"][-1])
    table = decompose(net.eval(), np.asarray(frames[rows]), pose, target, probs.argmax(1))

    table.insert(0, "img", index["img"].to_numpy()[rows])
    table.insert(1, "true", target)
    if not np.allclose(table["prob"], probs.max(1), atol=0.02):
        raise RuntimeError("recomputed confidences do not match the notebook's")
    error = table["pred"] != table["true"]
    wrong = table[error]
    summary: dict[str, float] = {
        "errors": float(len(wrong)),
        "median peak, predicted class (errors)": wrong["peak_pred"].median(),
        "median peak, true class (errors)": wrong["peak_true"].median(),
        "median peak (correct frames)": table.loc[~error, "peak_pred"].median(),
        "median image term": wrong["image"].median(),
        "median pose term": wrong["pose"].median(),
        "image favors the wrong class (share)": (wrong["image"] > 0).mean(),
        "pose favors the wrong class (share)": (wrong["pose"] > 0).mean(),
        "pose term exceeds image term (share)": (wrong["pose"] > wrong["image"]).mean(),
        "correct frames": float((~error).sum()),
    }
    series = pd.Series(summary, name="value").round(4)
    series.to_csv(MAIN / "table_error_decomposition.csv")
    cases = table.set_index("img").loc[list(CASES)]
    cases["pose share"] = cases["pose"] / cases["gap"]
    cases.round(4).to_csv(MAIN / "table_error_decomposition_cases.csv")
    print(series.to_string(), cases.round(3).to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
