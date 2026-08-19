import json
import os
from types import MethodType

import torch
from PIL import Image

import visionzip as visionzip_pkg
from visionzip import visionzip
from visionzip.clip_encoder import CLIPVisionTower_VisionZip
from visionzip.utils import (
    CLIP_EncoderLayer_forward,
    CLIPAttention_forward,
    parse_r,
)

from llava.model.builder import load_pretrained_model
from llava.mm_utils import (
    get_model_name_from_path,
    process_images,
)


MODEL_PATH = (
    "/home/vvip/YuChi/paper/models/"
    "llava-v1.6-vicuna-13b"
)

QUESTION_FILE = (
    "/home/vvip/YuChi/paper/LLaVA/"
    "playground/data/eval/textvqa/"
    "llava_textvqa_val_v051_ocr.jsonl"
)

IMAGE_FOLDER = (
    "/home/vvip/YuChi/paper/LLaVA/"
    "playground/data/eval/textvqa/train_images"
)


def install_frozen_compatibility_patch(model):
    """
    Reproduce the already-frozen Stage-1/Stage-2
    VisionZip + Accelerate compatibility patch.
    """

    vision_tower = model.get_vision_tower()

    vision_tower.forward = MethodType(
        CLIPVisionTower_VisionZip.forward,
        vision_tower,
    )

    clip_model = vision_tower.vision_tower

    assert hasattr(clip_model, "_info")
    assert hasattr(clip_model, "r")

    layers = clip_model.vision_model.encoder.layers

    accelerate_clip_forward = clip_model.forward

    def visionzip_clip_model_forward(
        self,
        *args,
        **kwargs,
    ):
        self._info["r"] = parse_r(
            len(self.vision_model.encoder.layers),
            self.r,
        )

        self._info["size"] = None
        self._info["source"] = None

        return accelerate_clip_forward(
            *args,
            **kwargs,
        )

    clip_model.forward = MethodType(
        visionzip_clip_model_forward,
        clip_model,
    )

    for layer in layers:
        layer._info = clip_model._info

        layer.forward = MethodType(
            CLIP_EncoderLayer_forward,
            layer,
        )

        layer.self_attn.forward = MethodType(
            CLIPAttention_forward,
            layer.self_attn,
        )

    return vision_tower


def load_first_textvqa_image():
    with open(
        QUESTION_FILE,
        "r",
        encoding="utf-8",
    ) as f:
        first_line = next(
            line
            for line in f
            if line.strip()
        )

    sample = json.loads(first_line)

    sample_id = sample["question_id"]
    image_file = sample["image"]

    image_path = os.path.join(
        IMAGE_FOLDER,
        image_file,
    )

    image = Image.open(image_path)

    return sample_id, image_file, image


def compare_tensor(name, a, b):
    exact = torch.equal(a, b)

    if a.dtype.is_floating_point:
        max_abs_diff = (
            (a.float() - b.float())
            .abs()
            .max()
            .item()
        )
    else:
        max_abs_diff = 0 if exact else None

    print(
        f"{name}: "
        f"exact={exact}, "
        f"max_abs_diff={max_abs_diff}"
    )

    return exact, max_abs_diff


def validate_provenance(trace, features):
    print()
    print("===== PROVENANCE STRUCTURE =====")

    assert trace["compressed_feature_shape"] == list(
        features.shape
    )

    assert trace["contextual_count"] == 10

    batches = trace["batches"]

    assert len(batches) == features.shape[0]

    all_structure_pass = True

    for subfigure_id, batch in enumerate(batches):

        patch_count = batch["patch_count"]

        dominant = batch[
            "dominant_patch_indices"
        ]

        groups = batch[
            "contextual_groups"
        ]

        assert batch["contextual_count"] == 10
        assert len(groups) == 10

        #
        # Frozen VisionZip:
        # public dominant = 54
        # internal dominant patch count = 53
        # CLS is handled separately.
        #
        assert len(dominant) == 53

        contextual_members = []

        for group in groups:
            members = group[
                "source_patch_indices"
            ]

            assigned = group[
                "assigned_patch_indices"
            ]

            target = group[
                "target_patch_index"
            ]

            assert len(members) > 0
            assert members[0] == target

            assert group["group_size"] == len(
                members
            )

            assert target not in assigned

            for patch_idx in members:
                assert 0 <= patch_idx < patch_count

            contextual_members.extend(
                members
            )

        expected_contextual_count = (
            patch_count - len(dominant)
        )

        group_size_sum = sum(
            group["group_size"]
            for group in groups
        )

        unique_contextual = set(
            contextual_members
        )

        dominant_set = set(dominant)

        #
        # Every non-dominant patch must occur exactly
        # once in one contextual group.
        #
        assert group_size_sum == (
            expected_contextual_count
        )

        assert len(contextual_members) == len(
            unique_contextual
        )

        assert len(unique_contextual) == (
            expected_contextual_count
        )

        assert dominant_set.isdisjoint(
            unique_contextual
        )

        #
        # Dominant patches + contextual provenance
        # must recover every original patch exactly once.
        #
        recovered = (
            dominant_set
            | unique_contextual
        )

        assert recovered == set(
            range(patch_count)
        )

        print(
            f"Subfigure {subfigure_id}: "
            f"patches={patch_count}, "
            f"dominant={len(dominant)}, "
            f"contextual_groups={len(groups)}, "
            f"sum_group_size={group_size_sum}, "
            f"partition=PASS"
        )

    print(
        "Provenance structural validation: PASS"
    )

    return all_structure_pass


def main():
    print()
    print("===== STAGE 3A-1 =====")
    print("Tensor-level baseline invariance")
    print()

    print(
        "VisionZip import:",
        visionzip_pkg.__file__,
    )

    print(
        "GPU:",
        torch.cuda.get_device_name(0),
    )

    print()

    model_name = get_model_name_from_path(
        MODEL_PATH
    )

    tokenizer, model, image_processor, context_len = (
        load_pretrained_model(
            model_path=MODEL_PATH,
            model_base=None,
            model_name=model_name,
            load_4bit=True,
        )
    )

    model.eval()

    model = visionzip(
        model,
        dominant=54,
        contextual=10,
    )

    vision_tower = (
        install_frozen_compatibility_patch(
            model
        )
    )

    sample_id, image_file, image = (
        load_first_textvqa_image()
    )

    print("TextVQA sample ID:", sample_id)
    print("Image:", image_file)
    print("Original image size:", image.size)

    processed = process_images(
        [image],
        image_processor,
        model.config,
    )[0]

    #
    # process_images for LLaVA-NeXT any-resolution
    # normally returns:
    #
    #   [num_subfigures, 3, 336, 336]
    #
    # Keep the code valid for a single crop too.
    #
    if processed.ndim == 3:
        processed = processed.unsqueeze(0)

    images = (
        processed
        .half()
        .cuda()
    )

    print(
        "Vision input shape:",
        tuple(images.shape),
    )

    print()
    print("===== FORWARD: OFF #1 =====")

    vision_tower._visionzip_provenance_enabled = (
        False
    )

    with torch.inference_mode():
        features_off_1, indices_off_1 = (
            vision_tower(images)
        )

    features_off_1 = (
        features_off_1
        .detach()
        .clone()
    )

    indices_off_1 = (
        indices_off_1
        .detach()
        .clone()
    )

    print(
        "Feature shape:",
        tuple(features_off_1.shape),
    )

    print(
        "Index shape:",
        tuple(indices_off_1.shape),
    )

    print()
    print("===== FORWARD: OFF #2 =====")

    vision_tower._visionzip_provenance_enabled = (
        False
    )

    with torch.inference_mode():
        features_off_2, indices_off_2 = (
            vision_tower(images)
        )

    features_off_2 = (
        features_off_2
        .detach()
        .clone()
    )

    indices_off_2 = (
        indices_off_2
        .detach()
        .clone()
    )

    print()
    print("===== FORWARD: ON =====")

    vision_tower._visionzip_provenance_enabled = (
        True
    )

    if hasattr(
        vision_tower,
        "_visionzip_last_provenance",
    ):
        delattr(
            vision_tower,
            "_visionzip_last_provenance",
        )

    with torch.inference_mode():
        features_on, indices_on = (
            vision_tower(images)
        )

    features_on = (
        features_on
        .detach()
        .clone()
    )

    indices_on = (
        indices_on
        .detach()
        .clone()
    )

    assert hasattr(
        vision_tower,
        "_visionzip_last_provenance",
    )

    trace = (
        vision_tower
        ._visionzip_last_provenance
    )

    print()
    print("===== BASELINE SELF-CONTROL =====")

    off_feature_exact, off_feature_diff = (
        compare_tensor(
            "OFF#1 vs OFF#2 features",
            features_off_1,
            features_off_2,
        )
    )

    off_index_exact, _ = compare_tensor(
        "OFF#1 vs OFF#2 indices",
        indices_off_1,
        indices_off_2,
    )

    print()
    print("===== INSTRUMENTATION CHECK =====")

    on_feature_exact, on_feature_diff = (
        compare_tensor(
            "OFF#2 vs ON features",
            features_off_2,
            features_on,
        )
    )

    on_index_exact, _ = compare_tensor(
        "OFF#2 vs ON indices",
        indices_off_2,
        indices_on,
    )

    validate_provenance(
        trace,
        features_on,
    )

    print()
    print("===== SUMMARY =====")

    print(
        "Baseline repeat feature exact:",
        off_feature_exact,
    )

    print(
        "Baseline repeat indices exact:",
        off_index_exact,
    )

    print(
        "Instrumentation feature exact:",
        on_feature_exact,
    )

    print(
        "Instrumentation indices exact:",
        on_index_exact,
    )

    print(
        "OFF repeat max abs diff:",
        off_feature_diff,
    )

    print(
        "OFF vs ON max abs diff:",
        on_feature_diff,
    )

    if (
        off_feature_exact
        and off_index_exact
        and on_feature_exact
        and on_index_exact
    ):
        print()
        print(
            "STAGE3A_TENSOR_INVARIANCE_PASS"
        )
    else:
        print()
        print(
            "STAGE3A_TENSOR_INVARIANCE_NEEDS_REVIEW"
        )


if __name__ == "__main__":
    main()
