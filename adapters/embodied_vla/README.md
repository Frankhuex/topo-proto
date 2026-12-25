# Embodied and VLA transfer

See the [Step 6 protocol](../../doc/thesis_materials/THESIS_PLAN.md). This is the second validation domain in the original project design.

Implemented so far, [build_temporal_batch](sequence_adapter.py) wraps a T × D feature sequence as a TokenBatch with temporal edges. [Synthetic tests](../../tests/test_core_router.py) exercise the token and segment modes. The segment mode consumes the ordered features directly.

Next, audit real demonstrations and their phase annotations. Compare motion, frozen visual and genuine VLA features in separate runs. Start with independent memory per domain. Keep the kernel unchanged. A video feature extractor and measured transfer results are still pending.
