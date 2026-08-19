import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def build_contextual_group_provenance(
    *,
    mask,
    target_indices,
    assign_one_hot,
    all_indices,
    hidden_states_filtered,
    contextual_tokens,
):
    """
    Stage 3 instrumentation only.

    Recover contextual merge-group provenance from tensors already
    computed by the frozen VisionZip inference path.

    No tensor produced here participates in VisionZip inference.

    Patch-index convention:
        CLIP sequence index 0 = CLS
        CLIP sequence index 1..N = image patches
        provenance patch index 0..N-1

    Group definition:
        C_j = contextual target j
              + every source patch assigned to target j

    merge_distortion:
        mean_i [1 - cosine(x_i, contextual_token_j)]

    spatial_span:
        normalized bounding-box area of all patches in C_j
    """

    #
    # Everything below is detached observation data.
    #
    mask_cpu = mask.detach().cpu()

    target_indices_cpu = (
        target_indices
        .detach()
        .cpu()
    )

    assignments_cpu = (
        assign_one_hot
        .detach()
        .cpu()
        .argmax(dim=2)
    )

    dominant_indices_cpu = (
        all_indices
        .detach()
        .cpu()
    )

    #
    # Use float32 CPU copies only for statistics.
    #
    hidden_filtered_cpu = (
        hidden_states_filtered
        .detach()
        .float()
        .cpu()
    )

    contextual_tokens_cpu = (
        contextual_tokens
        .detach()
        .float()
        .cpu()
    )

    batch_size, seq_len = mask_cpu.shape

    contextual_num = int(
        target_indices_cpu.numel()
    )

    target_positions = (
        target_indices_cpu.tolist()
    )

    target_position_set = set(
        target_positions
    )

    patch_count = seq_len - 1

    grid_size = math.isqrt(
        patch_count
    )

    if grid_size * grid_size != patch_count:
        raise ValueError(
            f"Patch count {patch_count} "
            "does not form a square grid."
        )

    provenance_batches = []

    for batch_idx in range(batch_size):

        filtered_seq_indices = (
            torch.arange(seq_len)[
                mask_cpu[batch_idx]
            ]
        )

        filtered_len = int(
            filtered_seq_indices.numel()
        )

        #
        # Same ordering as the frozen:
        #
        # tokens_to_merge =
        # metric_normalized[:, ~isin(...), :]
        #
        # This reconstructs indices only.
        #
        merge_positions = [
            pos
            for pos in range(filtered_len)
            if pos not in target_position_set
        ]

        assignments = (
            assignments_cpu[batch_idx]
        )

        if len(merge_positions) != int(
            assignments.numel()
        ):
            raise RuntimeError(
                "Source-assignment length mismatch: "
                f"{len(merge_positions)} vs "
                f"{assignments.numel()}"
            )

        groups = []

        for contextual_id, target_position in enumerate(
            target_positions
        ):

            assigned_source_positions = [
                merge_positions[source_idx]
                for source_idx
                in range(len(merge_positions))
                if int(assignments[source_idx])
                == contextual_id
            ]

            #
            # Target itself is a contributor.
            #
            member_filtered_positions = [
                target_position,
                *assigned_source_positions,
            ]

            member_clip_indices = [
                int(
                    filtered_seq_indices[pos]
                )
                for pos
                in member_filtered_positions
            ]

            #
            # CLIP sequence 1..N
            # →
            # zero-based patch ID 0..N-1.
            #
            member_patch_indices = [
                clip_idx - 1
                for clip_idx
                in member_clip_indices
            ]

            target_clip_index = (
                member_clip_indices[0]
            )

            target_patch_index = (
                member_patch_indices[0]
            )

            assigned_patch_indices = (
                member_patch_indices[1:]
            )

            #
            # -------------------------------------------------
            # Merge distortion
            # -------------------------------------------------
            #
            # x_i = original contributor feature
            #
            # contextual_tokens_cpu[...] =
            # actual contextual token returned by VisionZip.
            #
            member_features = (
                hidden_filtered_cpu[
                    batch_idx,
                    member_filtered_positions,
                    :
                ]
            )

            merged_feature = (
                contextual_tokens_cpu[
                    batch_idx,
                    contextual_id,
                    :
                ]
                .unsqueeze(0)
            )

            cosine_similarity = (
                F.cosine_similarity(
                    member_features,
                    merged_feature.expand_as(
                        member_features
                    ),
                    dim=-1,
                    eps=1e-8,
                )
            )

            merge_distortion = float(
                (
                    1.0
                    - cosine_similarity
                )
                .mean()
                .item()
            )

            if not math.isfinite(
                merge_distortion
            ):
                raise RuntimeError(
                    "Non-finite merge distortion."
                )

            #
            # -------------------------------------------------
            # Spatial coordinates
            # -------------------------------------------------
            #
            source_patch_coordinates = [
                {
                    "patch_index":
                        int(patch_idx),

                    "row":
                        int(
                            patch_idx
                            // grid_size
                        ),

                    "col":
                        int(
                            patch_idx
                            % grid_size
                        ),
                }
                for patch_idx
                in member_patch_indices
            ]

            rows = [
                item["row"]
                for item
                in source_patch_coordinates
            ]

            cols = [
                item["col"]
                for item
                in source_patch_coordinates
            ]

            row_min = min(rows)
            row_max = max(rows)

            col_min = min(cols)
            col_max = max(cols)

            bbox_height = (
                row_max
                - row_min
                + 1
            )

            bbox_width = (
                col_max
                - col_min
                + 1
            )

            bbox_area = (
                bbox_height
                * bbox_width
            )

            spatial_span = float(
                bbox_area
                / patch_count
            )

            if not (
                0.0
                < spatial_span
                <= 1.0
            ):
                raise RuntimeError(
                    "Invalid spatial span: "
                    f"{spatial_span}"
                )

            groups.append(
                {
                    "contextual_id":
                        int(contextual_id),

                    "target_filtered_position":
                        int(target_position),

                    "target_clip_index":
                        int(target_clip_index),

                    "target_patch_index":
                        int(target_patch_index),

                    "assigned_patch_indices": [
                        int(x)
                        for x
                        in assigned_patch_indices
                    ],

                    "source_patch_indices": [
                        int(x)
                        for x
                        in member_patch_indices
                    ],

                    "group_size":
                        int(
                            len(
                                member_patch_indices
                            )
                        ),

                    "merge_distortion":
                        merge_distortion,

                    "source_patch_coordinates":
                        source_patch_coordinates,

                    "spatial_bbox": {
                        "row_min":
                            int(row_min),

                        "row_max":
                            int(row_max),

                        "col_min":
                            int(col_min),

                        "col_max":
                            int(col_max),
                    },

                    "spatial_span":
                        spatial_span,
                }
            )

        dominant_clip_indices = (
            dominant_indices_cpu[
                batch_idx
            ]
            .tolist()
        )

        dominant_patch_indices = [
            int(idx - 1)
            for idx
            in dominant_clip_indices
            if idx != 0
        ]

        provenance_batches.append(
            {
                "batch_index":
                    int(batch_idx),

                "sequence_length":
                    int(seq_len),

                "patch_count":
                    int(patch_count),

                "patch_grid_size": [
                    int(grid_size),
                    int(grid_size),
                ],

                "dominant_patch_indices":
                    dominant_patch_indices,

                "contextual_count":
                    contextual_num,

                "contextual_groups":
                    groups,
            }
        )

    return provenance_batches
