from copy import deepcopy
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from batchgenerators.dataloading.multi_threaded_augmenter import MultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

REVISION = "AegisRevisionV1_20261117_CPUThreadFix1"
STRATEGIES = {
    "B": (0.0, (0.0, 0.0, 0.0, 0.0)),
    "F": (0.25, (0.0, 0.0, 0.0, 1.0)),
    "U": (0.25, (1/3, 0.0, 1/3, 1/3)),
    "A": (0.25, (0.2, 0.0, 0.3, 0.5)),
}
def stable_blur_backend(transform):
    """Use the same convolution algorithm across groups, workers and restarts.

    The base benchmark chooses FFT/direct convolution by wall-clock timings;
    this can change floating-point rounding despite identical random seeds.
    Blur probability and sigma sampling remain unchanged in all four groups.
    """
    if isinstance(transform, GaussianBlurTransform):
        transform.benchmark = False
        transform.benchmark_use_fft.clear()
    for child in getattr(transform, "transforms", []):
        stable_blur_backend(child)
    child = getattr(transform, "transform", None)
    if child is not None:
        stable_blur_backend(child)


def seed_cpu(seed):
    seed = int(seed) % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


class AegisEndDropout(BasicTransform):
    """Strict per-sample [4,D,H,W] transform, appended after all base transforms.

    Every group consumes two NumPy draws per sample, including B, so adding
    dropout does not change subsequent samples' base-augmentation RNG positions.
    Validation does not include this transform. force_channel is audit-only.
    """
    def __init__(self, group, force_channel=None, record=False):
        super().__init__()
        if group not in STRATEGIES:
            raise ValueError(f"Unknown strategy: {group}")
        self.group = group
        self.p, self.weights = STRATEGIES[group]
        self.force_channel = force_channel
        if force_channel is not None and (force_channel not in (0, 2, 3) or self.weights[force_channel] == 0):
            raise ValueError("Forced channel must be permitted by this group's policy")
        self.record = bool(record)
        self.records = []

    def __call__(self, **data):
        image = data.get("image")
        if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[0] != 4:
            raise ValueError("AegisEndDropout expects one sample [4,D,H,W]; the loader must collate batches")
        if not image.is_floating_point():
            raise TypeError("Expected floating-point MRI tensor")
        trigger, selector = np.random.random(2)
        channel = None
        if self.force_channel is not None:
            channel = self.force_channel
        elif trigger < self.p:
            candidates = np.asarray([i for i, w in enumerate(self.weights) if w > 0], dtype=int)
            probs = np.asarray([self.weights[i] for i in candidates], dtype=float)
            probs /= probs.sum()
            channel = int(candidates[min(np.searchsorted(np.cumsum(probs), selector, side="right"), len(candidates)-1)])
        if channel is not None:
            image[channel].zero_()
        if self.record:
            self.records.append({"channel": channel, "forced": self.force_channel is not None,
                                 "exact_zero": channel is None or bool(torch.all(image[channel] == 0))})
        return data


class AegisSeededDataLoader(nnUNetDataLoader):
    """Seed each batch by logical ordinal, including Python/NumPy/CPU Torch.

    MultiThreadedAugmenter consumes workers in round-robin order. This yields
    the same logical batch seeds across worker counts and epoch-boundary restarts.
    This protocol deliberately replaces the old nondeterministic queue ordering.
    """
    def __init__(self, *args, seed_base, worker_count=1, start_batch=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.aegis_seed_base = int(seed_base)
        self.aegis_worker_count = max(1, int(worker_count))
        self.aegis_start_batch = int(start_batch)
        self.aegis_local_counter = 0

    def generate_train_batch(self):
        ordinal = self.aegis_start_batch + int(self.thread_id) + self.aegis_local_counter*self.aegis_worker_count
        seed = (self.aegis_seed_base + ordinal) % (2**32)
        # A fresh process can enter the base threadpoolctl context with a different
        # effective Torch thread count from a warmed worker. In the full-patch
        # reproducer this changes Gamma/contrast reductions at identical RNG draws.
        # Explicitly fix CPU augmentation threads, retaining exact batch replay.
        # Restore the caller's setting for the single-process diagnostic path.
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            seed_cpu(seed)
            batch = super().generate_train_batch()
            batch["aegis_cpu_threads_after_generation"] = torch.get_num_threads()
        finally:
            torch.set_num_threads(previous_threads)
        self.aegis_local_counter += 1
        batch["aegis_batch_ordinal"] = ordinal
        batch["aegis_batch_seed"] = seed
        return batch


def controlled_augmenter(loader, workers, seed_base, pin_memory=False):
    if workers == 0:
        return SingleThreadedAugmenter(loader, None)
    return MultiThreadedAugmenter(loader, None, num_processes=workers,
                                  num_cached_per_queue=2,
                                  seeds=[int(seed_base+i) % (2**32) for i in range(workers)],
                                  pin_memory=pin_memory)


class _AegisRevisionBase(nnUNetTrainer):
    GROUP = "B"

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        if configuration != "3d_fullres" or str(fold) not in ("0", "1", "2", "3", "4"):
            raise ValueError("Revision v1 requires 3d_fullres and fold 0..4")
        self.aegis_seed = 20261117 + int(fold)
        seed_cpu(self.aegis_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.aegis_seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        prepared = deepcopy(plans)
        prepared.setdefault("continue_training", False)
        super().__init__(prepared, configuration, int(fold), deepcopy(dataset_json), device)
        if self.is_ddp or self.is_cascaded or self.label_manager.has_regions:
            raise ValueError("Revision v1 supports single GPU, non-cascade, label-wise training only")
        self.num_epochs = 100
        self.num_iterations_per_epoch = 250
        self.num_val_iterations_per_epoch = 50
        self.initial_lr = 0.01
        self.weight_decay = 3e-5
        self.aegis_workers = int(os.environ.get("AEGIS_DA_WORKERS", "2"))
        if not 0 <= self.aegis_workers <= 8:
            raise ValueError("AEGIS_DA_WORKERS must be 0..8")
        manifest = {"revision": REVISION, "group": self.GROUP, "seed": self.aegis_seed,
                    "workers": self.aegis_workers, "trigger_probability": STRATEGIES[self.GROUP][0],
                    "conditional_drop_probs": STRATEGIES[self.GROUP][1], "dropout_position": "last",
                    "gaussian_blur_backend": "direct_convolution; timing-based benchmark disabled in all groups",
                    "cpu_augmentation_threads": 1,
                    "epochs": self.num_epochs, "iterations_per_epoch": self.num_iterations_per_epoch,
                    "validation_iterations": self.num_val_iterations_per_epoch,
                    "checkpoint_selection": "final_at_fixed_budget",
                    "sampling": "batch-ordinal seeds; ordered workers; epoch-boundary resume",
                    "scope": "No claim of cross-hardware bitwise identity"}
        self.aegis_manifest = manifest
        Path(self.output_folder, "aegis_revision.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    @classmethod
    def get_training_transforms(cls, patch_size, rotation_for_DA, deep_supervision_scales,
                                mirror_axes, do_dummy_2d_data_aug, use_mask_for_norm=None,
                                is_cascaded=False, foreground_labels=None, regions=None, ignore_label=None):
        if is_cascaded:
            raise ValueError("Cascade adds input channels and is outside this four-channel design")
        base = nnUNetTrainer.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d_data_aug,
            use_mask_for_norm=use_mask_for_norm, is_cascaded=is_cascaded,
            foreground_labels=foreground_labels, regions=regions, ignore_label=ignore_label)
        children = list(base.transforms) if hasattr(base, "transforms") else [base]
        for child in children:
            stable_blur_backend(child)
        return ComposeTransforms(children + [AegisEndDropout(cls.GROUP)])

    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        patch = self.configuration_manager.patch_size
        scales = self._get_deep_supervision_scales()
        rotation, dummy, initial, axes = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        shared = dict(is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels,
                      regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
                      ignore_label=self.label_manager.ignore_label)
        train_t = self.get_training_transforms(patch, rotation, scales, axes, dummy,
                    use_mask_for_norm=self.configuration_manager.use_mask_for_norm, **shared)
        val_t = self.get_validation_transforms(scales, **shared)
        train_ds, val_ds = self.get_tr_and_val_datasets()
        workers = self.aegis_workers
        val_workers = max(1, workers//2) if workers else 0
        loaders = []
        for ds, first_patch, transforms, nproc, offset, start in (
            (train_ds, initial, train_t, workers, 0, self.current_epoch*self.num_iterations_per_epoch),
            (val_ds, patch, val_t, val_workers, 1000000, self.current_epoch*self.num_val_iterations_per_epoch)):
            loader = AegisSeededDataLoader(ds, self.batch_size, first_patch, patch, self.label_manager,
                oversample_foreground_percent=self.oversample_foreground_percent,
                sampling_probabilities=None, pad_sides=None, transforms=transforms,
                probabilistic_oversampling=self.probabilistic_oversampling,
                seed_base=self.aegis_seed+offset, worker_count=max(1, nproc), start_batch=start)
            loaders.append(controlled_augmenter(loader, nproc, self.aegis_seed+offset, self.device.type == "cuda"))
        # No discarded warmup batches: first returned batch has the recorded ordinal.
        return tuple(loaders)

    def save_checkpoint(self, filename):
        super().save_checkpoint(filename)
        if self.local_rank == 0 and not self.disable_checkpointing:
            torch.save({"revision": REVISION, "group": self.GROUP, "fold": int(self.fold),
                        "next_epoch": int(self.current_epoch)+1, "rng": rng_state(),
                        "manifest": self.aegis_manifest}, str(filename)+".aegis_rng.pth")

    def load_checkpoint(self, filename_or_checkpoint):
        if not isinstance(filename_or_checkpoint, (str, Path)):
            raise TypeError("Use the checkpoint filename for revision v1 resume")
        filename = str(filename_or_checkpoint)
        sidecar = torch.load(filename+".aegis_rng.pth", map_location="cpu", weights_only=False)
        if sidecar["revision"] != REVISION or sidecar["group"] != self.GROUP or sidecar["fold"] != int(self.fold):
            raise RuntimeError("Checkpoint RNG sidecar belongs to a different experiment")
        super().load_checkpoint(filename)
        if int(self.current_epoch) != sidecar["next_epoch"]:
            raise RuntimeError("Checkpoint epoch and RNG sidecar disagree")
        restore_rng(sidecar["rng"])


class nnUNetTrainer_AegisRevV1_Baseline(_AegisRevisionBase):
    GROUP = "B"


class nnUNetTrainer_AegisRevV1_FLAIR(_AegisRevisionBase):
    GROUP = "F"


class nnUNetTrainer_AegisRevV1_Uniform(_AegisRevisionBase):
    GROUP = "U"


class nnUNetTrainer_AegisRevV1_Weighted(_AegisRevisionBase):
    GROUP = "A"


TRAINERS = {"B": nnUNetTrainer_AegisRevV1_Baseline, "F": nnUNetTrainer_AegisRevV1_FLAIR,
            "U": nnUNetTrainer_AegisRevV1_Uniform, "A": nnUNetTrainer_AegisRevV1_Weighted}
