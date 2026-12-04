import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset


def get_slice_data(volume: np.ndarray, segmentation: np.ndarray, axis: int, slice_idx: int):
    if axis == 0:
        volume_slice, segmentation_slice = volume[slice_idx, :, :], segmentation[slice_idx, :, :]
    elif axis == 1:
        volume_slice, segmentation_slice = volume[:, slice_idx, :], segmentation[:, slice_idx, :]
    else:
        volume_slice, segmentation_slice = volume[:, :, slice_idx], segmentation[:, :, slice_idx]
    return np.rot90(np.squeeze(volume_slice)), np.rot90(np.squeeze(segmentation_slice))


def pad_slice(volume_slice, segmentation_slice, target_dims=(256, 256)):
    height, width = volume_slice.shape
    target_height, target_width = target_dims
    top = max((target_height - height) // 2, 0)
    bottom = max(target_height - height - top, 0)
    left = max((target_width - width) // 2, 0)
    right = max(target_width - width - left, 0)
    padding = ((top, bottom), (left, right))
    volume = np.pad(volume_slice, padding, mode="constant")[:target_height, :target_width]
    segmentation = np.pad(segmentation_slice, padding, mode="constant")[:target_height, :target_width]
    return volume, segmentation


def find_patient_files(data_dir: str | Path):
    data_dir = Path(data_dir)
    volumes, segmentations = [], []
    for patient_id in range(1, 19):
        folder = data_dir / f"IBSR_{patient_id:02d}"
        volume = folder / f"IBSR_{patient_id:02d}_ana_strip.nii.gz"
        masks = sorted(folder.glob(f"IBSR_{patient_id:02d}_segTRI_*ill_ana.nii.gz"))
        if volume.exists() and masks:
            volumes.append(volume)
            segmentations.append(masks[0])
        else:
            warnings.warn(f"Missing volume or segmentation for patient {patient_id:02d}")
    return volumes, segmentations


class IBSRPatchDataset(Dataset):
    def __init__(self, volume_files, segmentation_files, training=True, patch_size=128,
                 target_dims=(256, 256), slice_start=10, slice_stride=3, num_slices_to_extract=48):
        self.patches, self.masks = [], []
        self.patch_size = patch_size
        for volume_path, segmentation_path in zip(volume_files, segmentation_files):
            try:
                volume = nib.load(str(volume_path)).get_fdata()
                segmentation = nib.load(str(segmentation_path)).get_fdata()
                for axis in range(3):
                    indices = list(range(slice_start, volume.shape[axis], slice_stride))[:num_slices_to_extract]
                    for slice_idx in indices:
                        vol_slice, seg_slice = get_slice_data(volume, segmentation, axis, slice_idx)
                        vol_slice, seg_slice = pad_slice(vol_slice, seg_slice, target_dims)
                        if (not training) and np.all(seg_slice == 0):
                            continue
                        for x in (0, patch_size):
                            for y in (0, patch_size):
                                vol_patch = vol_slice[x:x + patch_size, y:y + patch_size]
                                seg_patch = seg_slice[x:x + patch_size, y:y + patch_size]
                                if training and np.all(seg_patch == 0):
                                    continue
                                self.patches.append(vol_patch)
                                self.masks.append(seg_patch)
            except Exception as exc:
                warnings.warn(f"Skipping {volume_path}: {exc}")

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, index):
        image = torch.tensor(self.patches[index].astype(np.float32)).unsqueeze(0)
        mask = torch.tensor(self.masks[index].astype(np.int64), dtype=torch.long)
        return image, mask
