# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Config generation command (v2, Rich UI) for WinML CLI.

Generates WinMLBuildConfig for a HuggingFace model or a pre-exported ONNX file
by auto-detecting task, model class, and I/O specifications.

When -m points to an existing .onnx file, generates a simpler config with
export=None (marking it as an ONNX build that skips the export stage).

Usage:
    winml config -m microsoft/resnet-50
    winml config -m bert-base-uncased --task text-classification
    winml config -m model.onnx
    winml config --model-type bert
    winml config --model-type bert --task fill-mask
    winml config -m microsoft/resnet-50 --module ResNetConvLayer
    winml config -m bert-base-uncased -o config.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from ..session import VALID_DEVICES
from ..utils import cli as cli_utils
from ..utils.console import (
    get_console,
    print_command_header,
    print_error,
    print_io_specs_detail,
    print_io_specs_na,
    print_kv,
    print_success,
)
from ..utils.constants import RUNTIME_BACKENDS, RuntimeBackend
from ..utils.logging import configure_logging
from ..utils.model_input import ModelInputKind, classify_model_input
from ._ep_arg import EpAtSourceParamType


logger = logging.getLogger(__name__)
console = get_console()

if TYPE_CHECKING:
    from ..config import WinMLBuildConfig


def _apply_cgc_options(config: WinMLBuildConfig, cgc_options: tuple[str, ...]) -> None:
    """Merge CLI options into the config for the CGIR exporter to parse."""
    if not cgc_options:
        return
    if config.convert is None or config.convert.target != "cgir":
        raise click.UsageError(
            "--cgc-options requires CGIR conversion. Use --backend cgc when generating "
            "a config, or a build config with convert.target='cgir'."
        )
    options = {key.replace("_", "-"): value for key, value in config.convert.options.items()}
    for item in cgc_options:
        key, separator, value = item.partition("=")
        if not separator or not key.strip():
            raise click.BadParameter(
                f"Invalid option format: {item!r}. Use KEY=VALUE.",
                param_hint="--cgc-options",
            )
        options[key.strip().replace("_", "-")] = value.strip()
    config.convert.options = options


def _apply_stage_overrides(cfg: Any, *, no_quant: bool, no_compile: bool) -> None:
    """Apply --no-quant and --no-compile CLI overrides to a config."""
    if no_quant:
        cfg.quant = None
    if no_compile:
        cfg.compile = None


def _merge_export_overrides(cfg: Any, export_overrides: dict[str, Any]) -> Any:
    """Apply --export-config/--dynamic-axes/--input-specs onto a generated config.

    Returns ``cfg`` unchanged when no export overrides were supplied. Mirrors the
    ``build`` command: ``--input-specs`` patches the auto-resolved input tensors
    by name (preserving unlisted inputs and their dtype/value_range) and any
    symbolic dims re-derive dynamic axes via ``WinMLExportConfig.__post_init__``.
    """
    if not export_overrides:
        return cfg
    if cfg.export is None:
        raise click.UsageError(
            "--input-specs, --export-config, and --dynamic-axes require a "
            "HuggingFace export config; they are not supported when the "
            "generated build config has export=null."
        )
    from ..config import merge_export_overrides

    return merge_export_overrides(cfg, export_overrides)


@click.command("config")
@cli_utils.model_option(required=False, optional_message="Optional when --model-type is provided.")
@click.option(
    "-t",
    "--task",
    default=None,
    help="Override auto-detected task (e.g., image-classification, text-classification)",
)
@click.option(
    "--model-class",
    "model_class",
    default=None,
    help="Override auto-detected model class (e.g., CLIPTextModelWithProjection)",
)
@click.option(
    "--model-type",
    "model_type",
    default=None,
    help="Override auto-detected model type (e.g., bert, resnet). "
    "Can be used without -m to generate config from default HF settings. "
    "When used without --task, the first supported task is auto-selected.",
)
@click.option(
    "--module",
    default=None,
    help="Generate configs for submodules matching this class name (e.g., ResNetConvLayer). "
    "Requires a non-composite HuggingFace model.",
)
@cli_utils.build_config_option(
    help="JSON config file with overrides (WinMLBuildConfig format)",
)
@click.option(
    "--shape-config",
    "shape_config_file",
    type=click.Path(exists=True),
    default=None,
    help="JSON file with shape overrides passed to dummy input generation. "
    "Valid keys — text: sequence_length; "
    "vision: height, width, num_channels; "
    "audio: feature_size, nb_max_frames, audio_sequence_length.",
)
@cli_utils.input_specs_option()
@cli_utils.export_config_option()
@cli_utils.dynamic_axes_option(
    help_text=(
        "JSON dynamic axes mapping for HuggingFace ONNX export "
        '(e.g., {"input_ids": {"0": "batch", "1": "sequence"}}).'
    )
)
@click.option(
    "-d",
    "--device",
    "device",
    type=click.Choice(["auto", *sorted(VALID_DEVICES)], case_sensitive=False),
    default="auto",
    help="Target device (affects quant/compile config). Default: auto (no changes to config).",
)
@click.option(
    "--ep",
    "ep",
    type=EpAtSourceParamType(),
    default=None,
    help="Force specific execution provider "
    "(qnn, dml, migraphx, nv_tensorrt_rtx, vitisai, openvino, cpu). "
    "Overrides device-to-provider mapping. "
    "When used without --device, device is inferred from EP. "
    "(Source-pinning ``@<source-tag>`` is rejected: config's pipeline "
    "takes a bare EP short-name.)",
)
@cli_utils.precision_option()
@click.option(
    "--backend",
    type=click.Choice(list(RUNTIME_BACKENDS)),
    default=None,
    help="Build backend. cgc generates FP16 and CGIR conversion without compilation; "
    "ort or omission preserves the existing configuration behavior.",
)
@cli_utils.output_option("Output JSON file path (default: stdout)")
@cli_utils.cgc_options_option()
@cli_utils.overwrite_option()
@click.option(
    "--library",
    "library_name",
    default="transformers",
    help="Source library for TasksManager (default: transformers)",
)
@cli_utils.quant_option(
    help_text="Include quantization in generated config "
    "(use --no-quant to exclude, sets quant=None)"
)
@cli_utils.compile_option(
    default=True,
    help_text="Exclude compilation from generated config (sets compile=None). Default: exclude.",
)
@cli_utils.trust_remote_code_option()
@cli_utils.verbosity_options()
@cli_utils.no_color_option()
@click.pass_context
def config(
    ctx: click.Context,
    model: str | None,
    task: str | None,
    model_class: str | None,
    model_type: str | None,
    module: str | None,
    config_file: str | None,
    shape_config_file: str | None,
    input_specs: Path | None,
    export_config: Path | None,
    dynamic_axes: Path | None,
    device: str,
    ep: tuple[str, str | None] | None,
    precision: str,
    output: Path | None,
    overwrite: bool,
    library_name: str,
    verbose: int,
    quiet: bool,
    quant: bool,
    no_compile: bool,
    trust_remote_code: bool,
    backend: RuntimeBackend | None = None,
    cgc_options: tuple[str, ...] = (),
) -> None:
    r"""Generate WinMLBuildConfig for a HuggingFace model or .onnx file.

    This command auto-detects the task, model class, and I/O specifications
    from a HuggingFace model and generates a complete build configuration.
    When -m points to an existing .onnx file, generates a config with
    export=None for the ONNX build path.

    Requires at least one of -m/--model, --model-type, or --model-class.

    If device is auto or EP is None, they are inferred from the system configuration.
    If both are specified, the combination is only validated but not against the system.

    \b
    Examples:
        # Basic usage - auto-detect everything
        winml config -m microsoft/resnet-50

        # Override task
        winml config -m bert-base-uncased --task text-classification

        # Target NPU with int8 quantization
        winml config -m microsoft/resnet-50 --device npu --precision int8

        # Target GPU with fp16 (no quantization)
        winml config -m bert-base-uncased --device gpu --precision fp16

        # Model type only (uses default HF config, auto-detects task)
        winml config --model-type bert

        # Model type + task
        winml config --model-type bert --task fill-mask

        # Override with JSON config file
        winml config -m bert-base-uncased -c overrides.json

        # Vision model with shape overrides ({"height": 224, "width": 224})
        winml config --model-type resnet -t image-classification --shape-config shapes.json

        # Dynamic export controls (mirrors ``winml build`` / ``winml export``)
        winml config -m bert-base-uncased --dynamic-axes dynamic_axes.json
        winml config -m bert-base-uncased --input-specs inputs.json --export-config export.json

        # Save to file
        winml config -m bert-base-uncased -o config.json

        # Generate configs for submodules
        winml config -m microsoft/resnet-50 --module ResNetConvLayer
    """
    if backend == "cgc" and ep is not None:
        raise click.UsageError("--backend cgc cannot be combined with --ep.")

    verbose, quiet = cli_utils.resolve_verbosity(ctx, verbose, quiet)
    configure_logging(verbosity=verbose, quiet=quiet)

    hf_model = model  # rename for clarity in this function
    # Validate: at least one of -m, --model-type, or --model-class is required
    if hf_model is None and model_type is None and model_class is None:
        # Show header even for errors
        print_command_header(console, "Config generation")
        print_error(
            console,
            "Missing required input",
            hint="Provide one of: -m/--model, --model-type, or --model-class",
        )
        console.print()
        raise click.UsageError(
            "At least one of -m/--model, --model-type, or --model-class is required."
        )

    # --ep arrives pre-split as (ep, source) or None thanks to the
    # EpAtSourceParamType. config.py doesn't yet honor source pinning
    # (its pipeline takes a bare EP short-name); _reject_ep_source raises
    # at the CLI boundary if @<source> was given, else returns the bare
    # ep short name (or None when --ep was not supplied).
    from ._ep_arg import _reject_ep_source

    # Collapse the pre-split (ep, source) tuple to the bare EP short-name that
    # the config pipeline consumes (source pinning is rejected here).
    ep_name = _reject_ep_source(ep, "winml config")

    try:
        from ..config import generate_hf_build_config, generate_onnx_build_config

        # Hub-hosted ONNX (e.g. ``onnx-community/sam3-tracker-ONNX/onnx/...``)
        # is downloaded once and treated as a local .onnx file thereafter.
        hf_model = cli_utils.normalize_model_arg(hf_model)

        # Load override config from JSON file if provided
        override: dict[str, Any] | None = None
        _override_file: str | None = None
        _shape_config_file: str | None = None
        if config_file:
            config_path = Path(config_file)
            try:
                content = config_path.read_text(encoding="utf-8")
                if not content.strip():
                    raise click.UsageError(f"Config file is empty: {config_path}")
                data = json.loads(content)
                if not isinstance(data, dict):
                    raise click.UsageError(
                        f"Config file must contain a JSON object, "
                        f"got {type(data).__name__}: {config_path}"
                    )
                override = data
            except json.JSONDecodeError as e:
                raise click.UsageError(f"Invalid JSON in config file {config_path}: {e}") from e
            _override_file = config_path.name

        # Load shape_config (shape overrides) from JSON file if provided
        shape_config = None
        if shape_config_file:
            shape_config_path = Path(shape_config_file)
            try:
                content = shape_config_path.read_text(encoding="utf-8")
                if not content.strip():
                    raise click.UsageError(f"I/O config file is empty: {shape_config_path}")
                shape_config = json.loads(content)
                if not isinstance(shape_config, dict):
                    raise click.UsageError(
                        f"I/O config file must contain a JSON object, "
                        f"got {type(shape_config).__name__}: {shape_config_path}"
                    )
            except json.JSONDecodeError as e:
                raise click.UsageError(
                    f"Invalid JSON in I/O config file {shape_config_path}: {e}"
                ) from e
            _shape_config_file = shape_config_path.name

        # ONNX file detection: generate simpler config without loader/export
        _model_input = classify_model_input(hf_model) if hf_model else None
        if _model_input is not None and _model_input.kind is ModelInputKind.INVALID:
            raise click.UsageError(_model_input.error or f"Invalid model input: {hf_model}")
        _hf_is_onnx = _model_input is not None and _model_input.kind is ModelInputKind.ONNX_FILE
        if hf_model and _hf_is_onnx and module:
            raise click.UsageError(
                "--module is not supported with ONNX file input. "
                "Module discovery requires a HuggingFace model."
            )
        # Export controls (--input-specs/--export-config/--dynamic-axes) target a
        # single export graph, so they only apply to the plain single-config
        # HuggingFace path. Reject the multi-graph / no-export paths up front — on
        # raw flag presence, before loading/validating the JSON — so the error
        # names the real problem (ONNX input, --module fan-out, composite) instead
        # of a downstream "Invalid export configuration", and we skip needless I/O.
        _export_flags_given = bool(input_specs or export_config or dynamic_axes)
        if hf_model and _hf_is_onnx and _export_flags_given:
            raise click.UsageError(
                "--input-specs, --export-config, and --dynamic-axes are only "
                "supported when generating a HuggingFace export config, not "
                "pre-exported ONNX files."
            )
        if module and _export_flags_given:
            raise click.UsageError(
                "--input-specs, --export-config, and --dynamic-axes are not "
                "supported with --module, which generates one config per matched "
                "submodule. Generate the per-module configs first, then edit their "
                "export sections individually."
            )

        config_obj: WinMLBuildConfig | None = None
        output_data: dict[str, Any] | list[Any]
        # Preserve an explicit "auto" while leaving omitted options unset.
        requested_device = device if cli_utils.is_cli_provided(ctx, "device") else None
        requested_precision = precision if cli_utils.is_cli_provided(ctx, "precision") else None
        policy_overrides_config = (
            requested_device is not None or requested_precision is not None or ep_name is not None
        )
        if hf_model and _hf_is_onnx:
            # A config file alone historically disables omitted ONNX stages.
            # Keep explicit target settings sparse. Compilation already defaults off.
            if (
                override is not None
                and not policy_overrides_config
                and backend != "cgc"
                and not cli_utils.is_cli_provided(ctx, "quant")
            ):
                override.setdefault("quant", None)
            config_obj = generate_onnx_build_config(
                hf_model,
                task=task,
                device=requested_device,
                precision=requested_precision,
                ep=ep_name,
                backend=backend,
                override=override,
                policy_overrides_config=True,
            )

            # Apply --no-quant / --no-compile overrides
            _apply_stage_overrides(config_obj, no_quant=not quant, no_compile=no_compile)
            _apply_cgc_options(config_obj, cgc_options)

            output_data = config_obj.to_dict()
            _is_onnx_mode = True
            _resolved_task = None
            _resolved_model_class = None
            _export_cfg = None
            configs: list = []  # defensive — ONNX + module is rejected above
            _n_modules = 0
        else:
            _is_onnx_mode = False

            # Check composite model registry: (model_type, task) -> multi-config
            pipeline_components = _resolve_composite_model_components(
                hf_model, model_type, task, trust_remote_code=trust_remote_code
            )
            if pipeline_components:
                if module is not None:
                    raise click.UsageError(
                        "--module is not supported for composite models. "
                        "Omit --module to generate one config per component."
                    )
                # Export controls target a single export graph; a composite model
                # has one export per sub-component with distinct inputs. Reject on
                # raw flag presence — before loading/validating the JSON — so the
                # composite-specific error wins (mirroring the ONNX path) instead
                # of a downstream "Invalid export configuration". config never fans
                # these overrides out across heterogeneous components.
                if _export_flags_given:
                    raise click.UsageError(
                        "--input-specs, --export-config, and --dynamic-axes are not "
                        "supported for composite (multi-component) models, whose "
                        "sub-components each have their own export inputs. Generate "
                        "the per-component configs first, then edit their export "
                        "sections individually."
                    )
                # composite model: generate one config per sub-component
                _generate_pipeline_configs(
                    pipeline_components,
                    hf_model=hf_model,
                    model_class=model_class,
                    model_type=model_type,
                    override=override,
                    shape_config=shape_config,
                    library_name=library_name,
                    device=device,
                    precision=precision,
                    trust_remote_code=trust_remote_code,
                    ep=ep_name,
                    no_quant=not quant,
                    no_compile=no_compile,
                    backend=backend,
                    cgc_options=cgc_options,
                    policy_overrides_config=policy_overrides_config,
                    output=output,
                    overwrite=overwrite,
                    console=console,
                )
                return

            # Load export CLI overrides now that the multi-graph paths (ONNX,
            # --module, composite) have all been rejected — the single HF config
            # path below is the only one that applies them. Returned sparse so
            # unspecified fields don't clobber auto-detected values.
            export_overrides = cli_utils.load_export_overrides(
                export_config=export_config,
                input_specs=input_specs,
                dynamic_axes=dynamic_axes,
            )

            # Generate config(s). The ``module: str | None`` overload of
            # generate_hf_build_config returns WinMLBuildConfig | list[...],
            # which isinstance(result, list) narrows for the branches below.
            result = generate_hf_build_config(
                model_id=hf_model,
                task=task,
                model_class=model_class,
                model_type=model_type,
                module=module,
                override=override,
                shape_config=shape_config,
                library_name=library_name,
                device=device,
                precision=precision,
                trust_remote_code=trust_remote_code,
                ep=ep_name,
                backend=backend,
                policy_overrides_config=policy_overrides_config,
            )
            if isinstance(result, list):
                # --module + export overrides is rejected up front, so
                # export_overrides is empty here; emit the submodule configs as
                # generated without fanning any overrides across them.
                configs = list(result)
                for cfg in configs:
                    _apply_stage_overrides(cfg, no_quant=not quant, no_compile=no_compile)
                    _apply_cgc_options(cfg, cgc_options)
                output_data = [cfg.to_dict() for cfg in configs]
                _n_modules = len(configs)
                # Use first config for display metadata
                config_obj = configs[0] if configs else None
            else:
                config_obj = _merge_export_overrides(result, export_overrides)
                configs = []
                _apply_stage_overrides(config_obj, no_quant=not quant, no_compile=no_compile)
                _apply_cgc_options(config_obj, cgc_options)
                output_data = config_obj.to_dict()
                _n_modules = 0

            _resolved_task = config_obj.loader.task if config_obj else None
            _resolved_model_class = config_obj.loader.model_class if config_obj else None
            _export_cfg = config_obj.export if config_obj else None

        # ── Rich console output ──────────────────────────────────────
        subtitle = "ONNX mode" if _is_onnx_mode else ("module mode" if module else None)
        print_command_header(console, "Config generation", subtitle)

        # Model identity
        model_label = hf_model or model_type or model_class or "?"
        print_kv(console, "Model:", model_label)

        if _is_onnx_mode:
            print_kv(console, "Mode:", "Direct ONNX", note="export=None")
        else:
            # Fix #1: Model class before Task
            if module:
                print_kv(console, "Module:", module)
            elif _resolved_model_class:
                mc_note = None if model_class else "auto-detected"
                print_kv(
                    console,
                    "Model class:",
                    _resolved_model_class,
                    note=mc_note,
                )
            if _resolved_task:
                task_note = None if task else "auto-detected"
                print_kv(
                    console,
                    "Task:",
                    _resolved_task,
                    note=task_note,
                )

        # Override files
        if config_file:
            console.print(f"   [bold]Overrides:[/bold]    {_override_file}  [green]Loaded[/green]")
        if shape_config_file:
            console.print(
                f"   [bold]Shape config:[/bold] {_shape_config_file}  [green]Loaded[/green]"
            )
        if input_specs:
            console.print(
                f"   [bold]Input specs:[/bold]  {input_specs.name}  [green]Loaded[/green]"
            )
        if export_config:
            console.print(
                f"   [bold]Export config:[/bold] {export_config.name}  [green]Loaded[/green]"
            )
        if dynamic_axes:
            console.print(
                f"   [bold]Dynamic axes:[/bold] {dynamic_axes.name}  [green]Loaded[/green]"
            )

        console.print()

        # I/O specs (always full detail)
        if _is_onnx_mode:
            print_io_specs_na(console)
        elif _export_cfg is not None:
            print_io_specs_detail(console, _export_cfg)

        console.print()

        # Resolution — read directly from the config object.
        # No inference or reverse mapping — display what the config contains.
        _ref_config = config_obj if not module else (configs[0] if configs else None)
        if _ref_config is not None:
            _quant = _ref_config.quant

            console.print("   [bold]Resolution:[/bold]")

            # Device from auto_detect_device, which validates that a local EP
            # actually exposes the selected device class.
            from ..session import auto_detect_device

            _resolved_dev = auto_detect_device() if device.lower() == "auto" else device.lower()
            console.print(f"      Device:     [cyan]{_resolved_dev.upper()}[/cyan]")

            # EP — only shown when user explicitly passed --ep
            if ep_name:
                from ..utils.constants import normalize_ep_name

                _ep_full = normalize_ep_name(ep_name)
                console.print(f"      EP:         [cyan]{_ep_full}[/cyan]")

            # FP16 conversion and weight-only RTN do not use the QDQ data types.
            if _quant and _quant.mode == "fp16":
                console.print("      Quant:      [cyan]FP16[/cyan]")
            elif _quant and _quant.mode == "rtn":
                console.print(
                    "      Quant:      [cyan]RTN[/cyan]  "
                    f"[dim](weight-only {_quant.rtn_bits}-bit)[/dim]"
                )
            elif _quant:
                console.print(
                    f"      Quant:      "
                    f"[cyan]{_quant.weight_type}/{_quant.activation_type}"
                    f"[/cyan]  [dim](weight/activation)[/dim]"
                )
            else:
                console.print("      Quant:      [dim]none[/dim]")

        # Module mode: show submodule list
        if module and not _is_onnx_mode and _n_modules > 0:
            console.print()
            console.print(
                f"   [bold]Submodules:[/bold] [green]{_n_modules}[/green] matching '{module}'"
            )

        console.print()

        # ── Serialize and output ─────────────────────────────────────
        config_json = json.dumps(output_data, indent=2)

        if output:
            cli_utils.guard_output(output, overwrite)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(config_json, encoding="utf-8")
            suffix = f"  [dim]({_n_modules} submodules)[/dim]" if _n_modules else ""
            print_success(console, f"Config saved to: [bold]{output}[/bold]{suffix}")
        else:
            print_success(console, "Config written to stdout")
            # Print to stdout (not stderr where console prints)
            print(config_json)

        console.print()

    except click.UsageError:
        raise  # Let click handle its own errors
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    except Exception as e:
        if verbose:
            logger.exception("Unexpected error during config generation")
        raise click.ClickException(f"Unexpected error: {e}") from e


def _resolve_composite_model_components(
    hf_model: str | None,
    model_type: str | None,
    task: str | None,
    trust_remote_code: bool = False,
) -> dict[str, str] | None:
    """Resolve the composite ``_SUB_MODEL_CONFIG`` for a build, else None.

    Explicit --task: direct registry lookup via ``resolve_composite``.
    No --task: ``resolve_task`` detects + tags the composite (its ``.composite``
    field carries the seq2seq bridge), so no-task routing matches --task routing.
    """
    from ..loader.resolution import resolve_composite_components

    return resolve_composite_components(
        hf_model,
        task=task,
        model_type=model_type,
        trust_remote_code=trust_remote_code,
    )


def _generate_pipeline_configs(
    components: dict[str, str],
    *,
    hf_model: str | None,
    model_class: str | None,
    model_type: str | None,
    override: Any,
    shape_config: dict | None,
    library_name: str,
    device: str,
    precision: str,
    trust_remote_code: bool,
    ep: str | None,
    no_quant: bool,
    no_compile: bool,
    policy_overrides_config: bool,
    output: Path | None,
    overwrite: bool,
    console: Any,
    backend: RuntimeBackend | None = None,
    cgc_options: tuple[str, ...] = (),
) -> None:
    """Generate and save one config file per pipeline sub-component."""
    from ..config import generate_hf_build_config

    if output:
        for component_name in components:
            suffixed = output.with_stem(f"{output.stem}_{component_name}")
            if suffixed.is_dir():
                raise click.UsageError(f"Config output is a directory: {suffixed}")
            cli_utils.guard_output(suffixed, overwrite)

    for component_name, component_task in components.items():
        console.print(
            f"[dim]Generating config for component '{component_name}' "
            f"(task={component_task})...[/dim]"
        )

        cfg = generate_hf_build_config(
            model_id=hf_model,
            task=component_task,
            model_class=model_class,
            model_type=model_type,
            override=override,
            shape_config=shape_config,
            library_name=library_name,
            device=device,
            precision=precision,
            trust_remote_code=trust_remote_code,
            ep=ep,
            backend=backend,
            policy_overrides_config=policy_overrides_config,
        )
        _apply_stage_overrides(cfg, no_quant=no_quant, no_compile=no_compile)
        _apply_cgc_options(cfg, cgc_options)

        config_json = json.dumps(cfg.to_dict(), indent=2)

        if output:
            suffixed = output.with_stem(f"{output.stem}_{component_name}")
            cli_utils.guard_output(suffixed, overwrite)
            suffixed.parent.mkdir(parents=True, exist_ok=True)
            tmp = suffixed.with_suffix(".json.tmp")
            tmp.write_text(config_json, encoding="utf-8")
            tmp.replace(suffixed)
            console.print(f"[green]Config saved to:[/green] {suffixed}")
        else:
            console.print(f"[bold]--- {component_name} ({component_task}) ---[/bold]")
            print(config_json)
