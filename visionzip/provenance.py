import torch


@torch.no_grad()
def build_contextual_group_provenance(
    *,
    mask,
    target_indices,
    assign_one_hot,
    all_indices,
):
    """
    Stage 3 instrumentation only.

    Recover contextual merge-group membership from tensors that
    VisionZip has ALREADY computed.

    This function must not modify or recompute any tensor used by
    the VisionZip inference path.

    Patch-index convention:
        CLIP sequence index 0 = CLS
        CLIP sequence index 1..N = image patches
        provenance patch index 0..N-1
    """

    # Move everything needed for metadata reconstruction to CPU.
    # Do not keep GPU tensors in the provenance record.
    mask_cpu = mask.detach().cpu()
    target_indices_cpu = target_indices.detach().cpu()

    # assign_one_hot was already produced by VisionZip.
    # Its argmax only decodes the stored one-hot membership;
    # it does NOT participate in inference.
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

    batch_size, seq_len = mask_cpu.shape
    contextual_num = int(target_indices_cpu.numel())

    target_positions = target_indices_cpu.tolist()
    target_position_set = set(target_positions)

    provenance_batches = []

    for batch_idx in range(batch_size):

        #
        # mask=True corresponds exactly to tokens kept in
        # metric_filtered / hidden_states_filtered.
        #
        filtered_seq_indices = (
            torch.arange(seq_len)[mask_cpu[batch_idx]]
        )

        filtered_len = int(filtered_seq_indices.numel())

        #
        # This recreates only the INDEX ORDER used by:
        #
        # tokens_to_merge =
        #   metric_normalized[:, ~isin(... target_indices), :]
        #
        # No feature / similarity computation is repeated.
        #
        merge_positions = [
            pos
            for pos in range(filtered_len)
            if pos not in target_position_set
        ]

        assignments = assignments_cpu[batch_idx]

        groups = []

        for contextual_id, target_position in enumerate(
            target_positions
        ):
            assigned_source_positions = [
                merge_positions[source_idx]
                for source_idx in range(len(merge_positions))
                if int(assignments[source_idx]) == contextual_id
            ]

            #
            # C_j contains:
            #   1. contextual target itself
            #   2. every source patch assigned to that target
            #
            member_filtered_positions = [
                target_position,
                *assigned_source_positions,
            ]

            member_clip_indices = [
                int(filtered_seq_indices[pos])
                for pos in member_filtered_positions
            ]

            #
            # CLIP:
            #   0 = CLS
            #   1..N = patches
            #
            # Convert to zero-based patch IDs:
            #   0..N-1
            #
            member_patch_indices = [
                clip_idx - 1
                for clip_idx in member_clip_indices
            ]

            target_clip_index = member_clip_indices[0]
            target_patch_index = member_patch_indices[0]

            assigned_patch_indices = (
                member_patch_indices[1:]
            )

            groups.append(
                {
                    "contextual_id": int(contextual_id),

                    "target_filtered_position":
                        int(target_position),

                    "target_clip_index":
                        int(target_clip_index),

                    "target_patch_index":
                        int(target_patch_index),

                    "assigned_patch_indices": [
                        int(x)
                        for x in assigned_patch_indices
                    ],

                    # All original patches contributing to this
                    # contextual representation, including target.
                    "source_patch_indices": [
                        int(x)
                        for x in member_patch_indices
                    ],

                    "group_size":
                        int(len(member_patch_indices)),
                }
            )

        dominant_clip_indices = (
            dominant_indices_cpu[batch_idx]
            .tolist()
        )

        dominant_patch_indices = [
            int(idx - 1)
            for idx in dominant_clip_indices
            if idx != 0
        ]

        provenance_batches.append(
            {
                "batch_index": int(batch_idx),

                "sequence_length":
                    int(seq_len),

                "patch_count":
                    int(seq_len - 1),

                "dominant_patch_indices":
                    dominant_patch_indices,

                "contextual_count":
                    contextual_num,

                "contextual_groups":
                    groups,
            }
        )

    return provenance_batches
