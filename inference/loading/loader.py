# Modified from the original FlashVSR+ (2026): denoiser built on the meta device and loaded with
#   assign=True, FP32 weights for the kernels of the Tiny Decoder and the LQ projection.
from __future__ import annotations

import torch

from model_io import load_model_checkpoint
from inference.config import InferenceConfig
from inference.decoders import build_decoder
from models import (
    BlockReplacementConfig,
    FlashVSRModelConfig,
    LQProjectionConfig,
    build_model,
)

from .model_bundle import (
    ComponentFactories,
    FlowMatchInferenceScheduler,
    ModelBundle,
    ModelPaths,
    require_path,
)


def dtype_from_name(name: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def _load_context(path: str | None) -> torch.Tensor | None:
    if path is None:
        return None
    value = torch.load(require_path(path, "context"), map_location="cpu", weights_only=True)
    if not isinstance(value, torch.Tensor):
        raise TypeError("context checkpoint must contain a Tensor")
    return value.squeeze(0) if value.ndim == 3 and value.shape[0] == 1 else value


def _load_denoiser_weights(model, paths: ModelPaths, *, assign: bool) -> None:
    if paths.dit:
        load_model_checkpoint(
            model, require_path(paths.dit, "DiT"), min_coverage=0.95, assign=assign,
        )
    if paths.student:
        load_model_checkpoint(
            model, require_path(paths.student, "student"), min_coverage=0.95, assign=assign,
        )
    if paths.lq_projection:
        load_model_checkpoint(
            model.LQ_proj_in,
            require_path(paths.lq_projection, "LQ projection"),
            component_prefix="LQ_proj_in.",
            min_coverage=0.95,
            assign=assign,
        )


def _build_denoiser(config: InferenceConfig, paths: ModelPaths, factories: ComponentFactories):
    if factories.denoiser is not None:
        return factories.denoiser(config, paths.dit)
    model_config = FlashVSRModelConfig(
        attention=config.attention_config(),
        lq_projection=LQProjectionConfig(
            enabled=True,
            num_injection_layers=config.lq_projection_layers,
        ),
        replacement=BlockReplacementConfig(
            layers=config.replacement_layers,
        ),
    )
    if paths.dit or paths.student or paths.lq_projection:
        # Build on the meta device and adopt the checkpoint tensors as the
        # parameters: the random initialization of 1.7 B float32 weights on
        # the CPU took 8.4 s and was overwritten by the checkpoint anyway.
        # The weights are the same tensors, so results are bit-identical.
        with torch.device("meta"):
            model = build_model(model_config)
        _load_denoiser_weights(model, paths, assign=True)
        if not any(
            tensor.is_meta for tensor in (*model.parameters(), *model.buffers())
        ):
            return model
        # Some weights are not in the checkpoints: build with the regular
        # initialization for them.
    model = build_model(model_config)
    _load_denoiser_weights(model, paths, assign=False)
    return model


def _build_decoder_module(config: InferenceConfig, paths: ModelPaths, factories: ComponentFactories):
    if config.decoder.kind == "vae":
        checkpoint = str(require_path(paths.vae, "VAE"))
        if factories.vae is not None:
            return factories.vae(checkpoint)
        from models import build_vae

        return build_vae("wan", checkpoint)
    if factories.tiny_decoder is not None:
        module = factories.tiny_decoder(config.decoder, paths.tiny_decoder)
    else:
        from inference.decoders.tiny_model import build_tcdecoder

        module = build_tcdecoder(
            new_channels=list(config.decoder.tiny_channels),
            device="cpu",
            dtype=torch.float32 if config.decoder.kernel else dtype_from_name(config.dtype),
            new_latent_channels=config.decoder.tiny_latent_channels,
        )
        if paths.tiny_decoder:
            state = torch.load(
                require_path(paths.tiny_decoder, "Tiny decoder"),
                map_location="cpu",
                weights_only=True,
            )
            if isinstance(state, dict) and "decoder" in state:
                state = state["decoder"]
            module.load_state_dict(state, strict=False)
    return module


def build_model_bundle(
    config: InferenceConfig,
    paths: ModelPaths,
    factories: ComponentFactories | None = None,
) -> ModelBundle:
    config.validate()
    factories = factories or ComponentFactories()
    denoiser = _build_denoiser(config, paths, factories)
    decoder_module = _build_decoder_module(config, paths, factories)
    decoder = build_decoder(config.decoder, decoder_module)
    scheduler = (
        factories.scheduler(config)
        if factories.scheduler
        else FlowMatchInferenceScheduler(shift=config.sigma_shift)
    )
    dtype = dtype_from_name(config.dtype)
    device = torch.device(config.device)
    projection = getattr(denoiser, "LQ_proj_in", None)
    if config.lq_projection_kernel and projection is not None:
        projection.use_kernels(config.lq_projection_kernel, device, dtype)
    denoiser.to(device=device, dtype=dtype)
    # The decoder's kernels are made from the weights before they are rounded, too.
    decoder_module.to(device=device, dtype=torch.float32 if config.decoder.kernel else dtype)
    return ModelBundle(denoiser, decoder, scheduler, _load_context(paths.context)).eval()
