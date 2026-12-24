# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Export command for winml CLI.

This module provides the export command that uses export_onnx() as the single
implementation path for HuggingFace to ONNX model conversion.

Features:
- Uses export_onnx() from winml.modelkit.export.pytorch as single implementation path
- Leverages WinMLExportConfig for unified configuration
- Supports MODEL_BUILD_CONFIGS lookup for input_tensors fallback

Usage:
    winml export --model MODEL --output PATH [--verbose] [--with-report]

Examples:
    winml export -m prajjwal1/bert-tiny -o model.onnx
    winml export -m facebook/convnext-tiny-224 -o convnext.onnx -v --with-report
    winml export -m bert-base-uncased -o bert.onnx --input-specs inputs.json
    winml export -m bert-base-uncased -o bert.onnx --export-config config.json
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import click
from rich.console import Console

from ..utils import cli as cli_utils
from ..utils.constants import EXPORT_TARGETS, ExportTarget
from ..utils.logging import configure_logging
from ..utils.model_input import ModelInputKind, classify_model_input


logger = logging.getLogger(__name__)
console = Console()


if TYPE_CHECKING:
    from ..export.cgc import CGCExporter


def _delete_onnx_with_external_data(onnx_path: Path) -> None:
    """Delete an ONNX file and its external data files."""
    import onnx
    from onnx.external_data_helper import ExternalDataInfo

    try:
        model = onnx.load(str(onnx_path), load_external_data=False)
        ext_files: set[str] = set()
        for tensor in model.graph.initializer:
            if tensor.data_location == onnx.TensorProto.EXTERNAL:
                ext_files.add(ExternalDataInfo(tensor).location)
        for name in ext_files:
            data_path = onnx_path.parent / name
            if data_path.exists():
                data_path.unlink()
    except Exception:
        logger.debug("Could not parse external data from %s", onnx_path, exc_info=True)

    if onnx_path.exists():
        onnx_path.unlink()


def _warn_partial_composite(completed: list[Path]) -> None:
    """Warn that a composite export failed mid-run, listing what was written.

    We deliberately do NOT delete anything: the targets may be pre-existing files
    the user chose to ``--overwrite``, and a component can fail before touching its
    file, so auto-deleting could destroy artifacts this run never actually wrote.
    Instead we surface the completed sub-models and let the user decide whether to
    keep or remove the partial composite.
    """
    if not completed:
        return
    console.print(
        "\n[yellow]Warning:[/yellow] composite export did not finish; "
        f"{len(completed)} sub-model(s) were written/updated by this run:"
    )
    for onnx_path in completed:
        console.print(f"  • {onnx_path}")
    console.print(
        "[yellow]The export did not complete for every sub-model.[/yellow] "
        "Review these files and remove them if you don't want to keep the "
        "partial export."
    )


@click.command()
@cli_utils.model_option(
    required=True,
    help_text="HuggingFace model name or local path (e.g., prajjwal1/bert-tiny)",
)
@cli_utils.output_option("Final output path", required=True)
@cli_utils.overwrite_option()
@click.option(
    "--target",
    type=click.Choice(list(EXPORT_TARGETS), case_sensitive=False),
    default="onnx",
    show_default=True,
    help="Export target.",
)
@cli_utils.cgc_options_option()
@click.option(
    "--batch-size",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Static batch size for generated model inputs.",
)
@click.option(
    "--with-report/--no-with-report",
    default=False,
    show_default=True,
    help="Generate full export reports (markdown, JSON, console tree)",
)
@click.option(
    "--hierarchy/--no-hierarchy",
    "hierarchy",
    default=True,
    show_default=True,
    help="Embed hierarchy_tag metadata in ONNX output",
)
@click.option(
    "--clean-onnx",
    "clean_onnx",
    is_flag=True,
    default=False,
    hidden=True,
    help="Deprecated alias for --no-hierarchy.",
)
@click.option(
    "--dynamo/--no-dynamo",
    "dynamo",
    default=False,
    show_default=True,
    help="Use PyTorch's TorchDynamo ONNX exporter. "
    "Pass --dynamo to opt in; the default TorchScript exporter is the "
    "validated path for QNN/NPU compilation today.",
)
@click.option(
    "--torch-module",
    type=str,
    default=None,
    help="Include torch.nn modules in hierarchy (comma-separated, e.g., LayerNorm,Embedding)",
)
@cli_utils.input_specs_option(
    help_text="JSON file with input specifications (auto-generates if not provided)",
)
@click.option(
    "--task",
    "-t",
    type=str,
    default=None,
    help="Override auto-detected task (e.g., image-feature-extraction, feature-extraction)",
)
@cli_utils.export_config_option()
@cli_utils.shape_config_option(
    help_text='JSON with shape overrides (e.g., {"sequence_length": 2048, "height": 640}).',
)
@cli_utils.dynamic_axes_option()
@click.option(
    "--submodel",
    type=str,
    default=None,
    help=(
        "Export a specific sub-model from a composite model "
        "(e.g., 'encoder', 'decoder'). The selected sub-model is still "
        "written to '{stem}_{name}.onnx' (e.g. '-o t5.onnx --submodel encoder' "
        "-> 't5_encoder.onnx'), not to the -o path verbatim. "
        "Omit to export all sub-models automatically."
    ),
)
@cli_utils.build_config_option()
@cli_utils.trust_remote_code_option()
@cli_utils.verbosity_options()
@cli_utils.no_color_option()
@click.pass_context
def export(
    ctx: click.Context,
    model: str,
    output: Path,
    overwrite: bool,
    target: ExportTarget,
    cgc_options: tuple[str, ...],
    batch_size: int,
    verbose: int,
    quiet: bool,
    with_report: bool,
    hierarchy: bool,
    clean_onnx: bool,
    dynamo: bool,
    torch_module: str | None,
    task: str | None,
    input_specs: Path | None,
    export_config: Path | None,
    shape_config: Path | None,
    dynamic_axes: Path | None,
    submodel: str | None,
    config_file: Path | None,
    trust_remote_code: bool,
) -> None:
    r"""Export HuggingFace model to ONNX format with HTP.

    This command converts a HuggingFace model to ONNX format using the
    Hierarchy-preserving Tags Protocol (HTP) with optional full reporting.

    The export process (8 steps):
    1. Model Preparation - Load and configure model
    2. Input Generation - Generate example inputs
    3. Hierarchy Building - Recover the module hierarchy (from a forward-execution
       trace by default, or from ONNX metadata under --dynamo)
    4. ONNX Export - Convert to ONNX format (TorchScript by default; TorchDynamo
       with --dynamo)
    5. Node Tagger Creation - Create tagger from hierarchy
    6. Node Tagging - Apply hierarchy tags to nodes
    7. Tag Injection - Embed tags in ONNX node metadata_props
    8. Metadata Generation - Generate reports (if --with-report)

    \b
    Examples:
        # Basic export
        winml export --model prajjwal1/bert-tiny --output model.onnx

        # Short form
        winml export -m prajjwal1/bert-tiny -o model.onnx

        # With verbose output and full reporting
        winml export -m facebook/convnext-tiny-224 -o convnext.onnx -v --with-report

        # Clean ONNX output (no hierarchy metadata, for optimization)
        winml export -m prajjwal1/bert-tiny -o model.onnx --clean-onnx

        # Use the TorchDynamo exporter (TorchScript is the default)
        winml export -m prajjwal1/bert-tiny -o model.onnx --dynamo

        # Include torch.nn modules in hierarchy
        winml export -m prajjwal1/bert-tiny -o model.onnx --torch-module LayerNorm,Embedding

        # Custom input specifications from JSON file
        winml export -m bert-base-uncased -o bert.onnx --input-specs inputs.json

        # Custom ONNX export configuration
        winml export -m bert-base-uncased -o bert.onnx --export-config config.json

        # Dynamic dimensions from a dedicated JSON file
        winml export -m bert-base-uncased -o bert.onnx --dynamic-axes dynamic_axes.json

        # Export all sub-models of a composite model (auto-detected)
        winml export -m google-t5/t5-small --task translation -o t5.onnx

        # Export only the encoder sub-model
        winml export -m google-t5/t5-small --task translation -o t5.onnx --submodel encoder
    """
    model_input = None
    if model:
        model_input = classify_model_input(model)
        if model_input.kind is ModelInputKind.INVALID:
            raise click.UsageError(model_input.error or f"Invalid model input: {model}")
        if model_input.kind is ModelInputKind.FOLDER:
            raise click.UsageError(
                "export requires a HuggingFace model ID, not a directory. "
                "Provide a HuggingFace model ID (e.g., prajjwal1/bert-tiny)."
            )

    # Merge top-level -v/-q with subcommand-level flags so either position works.
    verbose, quiet = cli_utils.resolve_verbosity(ctx, verbose, quiet)

    # Apply build config defaults (CLI explicit options take precedence).
    # Read raw JSON so missing keys are distinguishable from dataclass defaults.
    _build_export_dict: dict = {}
    user_script: str | None = None
    model_class: str | None = None
    if config_file is not None:
        _, raw_cfg = cli_utils.load_build_config(config_file)
        lc = raw_cfg.get("loader") or {}
        ec = raw_cfg.get("export") or {}
        _build_export_dict = ec
        if not cli_utils.is_cli_provided(ctx, "task") and "task" in lc:
            task = lc["task"]
        if "user_script" in lc:
            user_script = lc["user_script"]
        if "model_class" in lc:
            model_class = lc["model_class"]
        if lc.get("trust_remote_code"):
            trust_remote_code = True
        if (
            not cli_utils.is_cli_provided(ctx, "hierarchy")
            and not cli_utils.is_cli_provided(ctx, "clean_onnx")
            and "enable_hierarchy_tags" in ec
        ):
            hierarchy = ec["enable_hierarchy_tags"]
        if not cli_utils.is_cli_provided(ctx, "dynamo") and "dynamo" in ec:
            dynamo = ec["dynamo"]

    from ..export import (
        InputTensorSpec,
        OutputTensorSpec,
        WinMLExportConfig,
        resolve_export_compatibility,
    )
    from ..export import export_pytorch as export_onnx
    from ..loader import load_hf_model

    if clean_onnx:
        click.echo(
            "warning: --clean-onnx is deprecated; use --no-hierarchy instead.",
            err=True,
        )
        if not cli_utils.is_cli_provided(ctx, "hierarchy"):
            hierarchy = False

    # Configure logging — stderr only, shared format with the rest of the CLI.
    configure_logging(verbosity=verbose, quiet=quiet)

    # Show export info
    console.print(f"[bold blue]Model:[/bold blue] {model}")
    console.print(f"[bold blue]Output:[/bold blue] {output}")
    if with_report:
        console.print("[bold blue]Report:[/bold blue] Enabled (md, json, console)")
    if input_specs:
        console.print(f"[bold blue]Input specs:[/bold blue] {input_specs}")
    if export_config:
        console.print(f"[bold blue]Export config:[/bold blue] {export_config}")
    if dynamic_axes:
        console.print(f"[bold blue]Dynamic axes:[/bold blue] {dynamic_axes}")

    output_path = Path(output)

    # Load export configuration from JSON file if provided (task-independent).
    export_config_dict: dict = {}
    if export_config:
        export_config_dict = cli_utils.load_json_object(export_config, "--export-config")
        console.print(f"[dim]Loaded export config: {list(export_config_dict.keys())}[/dim]")

    merged_options: dict[str, object] = {}
    for settings in (_build_export_dict, export_config_dict):
        if not cli_utils.is_cli_provided(ctx, "target") and "target" in settings:
            target = settings["target"]
        if "options" in settings:
            merged_options.update(
                (key.replace("_", "-"), value) for key, value in settings["options"].items()
            )
    for item in cgc_options:
        key, separator, value = item.partition("=")
        if not separator or not key.strip():
            raise click.BadParameter(
                f"Invalid option format: {item!r}. Use KEY=VALUE.",
                param_hint="--cgc-options",
            )
        merged_options[key.strip().replace("_", "-")] = value.strip()
    cgc_options = tuple(f"{key}={value}" for key, value in merged_options.items())

    exporter = _get_exporter(target, cgc_options)

    if model_input is not None and model_input.kind is ModelInputKind.ONNX_FILE:
        if exporter is None:
            raise click.UsageError(
                "export requires a HuggingFace model ID, not an ONNX file. "
                "Use 'winml inspect -m model.onnx' to inspect an existing ONNX model."
            )
        try:
            _guard_export_output(output, exporter, overwrite)
            output.parent.mkdir(parents=True, exist_ok=True)
            exporter.export_onnx(
                model=Path(model_input.local_path or model),
                output_path=output,
            )
            return
        except click.ClickException:
            raise
        except Exception as e:
            raise click.ClickException(f"Export failed: {e}") from e

    # Load shape overrides from JSON (task-independent).
    shape_overrides = None
    if shape_config:
        shape_overrides = cli_utils.load_json_object(shape_config, "--shape-config")
        console.print(f"[dim]Shape overrides: {shape_overrides}[/dim]")

    dynamic_axes_dict = None
    if dynamic_axes:
        dynamic_axes_dict = cli_utils.load_json_object(dynamic_axes, "--dynamic-axes")
        console.print(f"[dim]Dynamic axes: {dynamic_axes_dict}[/dim]")

    effective_batch_size = batch_size
    if not cli_utils.is_cli_provided(ctx, "batch_size"):
        effective_batch_size = _build_export_dict.get("batch_size", effective_batch_size)
        effective_batch_size = export_config_dict.get("batch_size", effective_batch_size)
    if not isinstance(effective_batch_size, int) or effective_batch_size <= 0:
        raise click.ClickException(
            f"Configuration error: batch_size must be a positive integer, got "
            f"{effective_batch_size!r}"
        )

    # One-time warnings (apply to every sub-model in a composite export).
    if torch_module:
        console.print(
            "[yellow]Warning:[/yellow] --torch-module is not yet supported in export_onnx(). "
            "This option will be ignored."
        )
        logger.warning(
            "torch_module parameter (%s) is not supported by export_onnx(). "
            "TODO: Add torch_module support to export_onnx() and WinMLExportConfig.",
            torch_module,
        )

    def _run_component_export(component_task: str | None, out_path: Path) -> None:
        """Resolve I/O, build config, load, and export one (model, task) to ``out_path``."""
        from ..export import ONNXConfigNotFoundError

        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Load input/output specifications.
        #
        # We ALWAYS run Optimum auto-resolution because it provides authoritative
        # output_tensors (names that match the actual ONNX graph). --input-specs
        # then overrides input_tensors only; output_tensors stays from Optimum so
        # tasks like feature-extraction don't trip torch.onnx.export with extra
        # dataclass field names that aren't in the traced graph.
        input_tensors: list[InputTensorSpec] | None = None
        output_tensors: list[OutputTensorSpec] | None = None

        has_explicit_inputs = bool(
            input_specs
            or _build_export_dict.get("input_tensors")
            or export_config_dict.get("input_tensors")
        )
        try:
            if not (user_script and has_explicit_inputs):
                from ..export import resolve_export_config as resolve_cfg

                auto_export_cfg, _ = resolve_cfg(
                    model_id=model,
                    task=component_task,
                    batch_size=effective_batch_size,
                    shape_config=shape_overrides,
                    trust_remote_code=trust_remote_code,
                )
                if auto_export_cfg.input_tensors:
                    input_tensors = auto_export_cfg.input_tensors
                    console.print(
                        f"[dim]Auto-resolved input specs: {[t.name for t in input_tensors]}[/dim]"
                    )
                if auto_export_cfg.output_tensors:
                    output_tensors = auto_export_cfg.output_tensors
                    console.print(
                        f"[dim]Auto-resolved output specs: {[t.name for t in output_tensors]}[/dim]"
                    )
        except ONNXConfigNotFoundError as e:
            # model_type is not registered in Optimum's TasksManager (e.g. CLIP/SigLIP
            # sub-encoder variants like clip-text-model / clip-vision-model that only
            # live in MODEL_BUILD_CONFIGS, or a model_type from a newer transformers
            # release we don't know yet). Fall through: downstream MODEL_BUILD_CONFIGS
            # lookup or user-supplied --input-specs takes over.
            logger.debug("I/O tensor auto-resolution unavailable: %s", e)
        except ValueError as e:
            # Mirrors `winml config`: surface (model, task) incompatibility raised by
            # Optimum's TasksManager as a clean usage error instead of letting it fall
            # through to a misleading "Unrecognized configuration class" traceback
            # later in load_hf_model.
            raise click.UsageError(str(e)) from e
        except Exception as e:
            logger.debug("I/O tensor auto-resolution failed: %s", e)

        # --input-specs overrides individual fields on the auto-resolved input_tensors.
        # Names matched against auto-resolve get their dtype/shape patched; unknown
        # names are appended. output_tensors are left untouched.
        if input_specs:
            input_specs_dict = cli_utils.load_json_object(input_specs, "--input-specs")

            if input_tensors is None:
                input_tensors = []
            by_name = {t.name: t for t in input_tensors}
            for name, spec in input_specs_dict.items():
                shape = tuple(spec["shape"]) if spec.get("shape") else None
                dtype = spec.get("dtype")
                if name in by_name:
                    existing = by_name[name]
                    if dtype is not None:
                        existing.dtype = dtype
                    if shape is not None:
                        existing.shape = shape
                else:
                    input_tensors.append(
                        InputTensorSpec(name=name, dtype=dtype or "float32", shape=shape)
                    )
            console.print(
                f"[dim]Applied input-spec overrides: {list(input_specs_dict.keys())}[/dim]"
            )

        # Build WinMLExportConfig from loaded settings
        config_kwargs: dict = {}
        # Layer 1: build config defaults (lowest precedence)
        config_kwargs.update(_build_export_dict)
        # Layer 2: --export-config file overrides
        config_kwargs.update(export_config_dict)
        # Layer 3: explicit CLI options (highest precedence)
        if cli_utils.is_cli_provided(ctx, "hierarchy") or cli_utils.is_cli_provided(
            ctx, "clean_onnx"
        ):
            config_kwargs["enable_hierarchy_tags"] = hierarchy
        if cli_utils.is_cli_provided(ctx, "verbose"):
            config_kwargs["verbose"] = bool(verbose)
        if cli_utils.is_cli_provided(ctx, "dynamo"):
            config_kwargs["dynamo"] = dynamo
        if cli_utils.is_cli_provided(ctx, "batch_size"):
            config_kwargs["batch_size"] = batch_size
        if dynamic_axes_dict is not None:
            config_kwargs["dynamic_axes"] = dynamic_axes_dict

        # Add input/output tensors if we resolved them
        if input_tensors:
            config_kwargs["input_tensors"] = input_tensors
        if output_tensors:
            config_kwargs["output_tensors"] = output_tensors

        try:
            cfg = WinMLExportConfig.from_dict(config_kwargs)
            if not cfg.compatibility:
                cfg.compatibility = resolve_export_compatibility()
        except Exception as e:
            console.print(f"[bold red]Configuration error:[/bold red] {e}")
            logger.exception("Failed to create export config")
            raise click.ClickException(f"Configuration error: {e}") from e

        # Load model with task detection (CLI is the orchestration layer)
        pytorch_model, _, detected_task = load_hf_model(
            model,
            task=component_task,
            model_class=model_class,
            user_script=user_script,
            trust_remote_code=trust_remote_code,
            attn_implementation=cfg.compatibility.transformers_attention,
        )
        if component_task:
            console.print(f"[dim]Task (override): {detected_task}[/dim]")
        else:
            console.print(f"[dim]Detected task: {detected_task}[/dim]")

        export_stats: object
        if exporter is None:
            export_stats = export_onnx(
                model=pytorch_model,
                output_path=out_path,
                export_config=cfg,
                model_id=model,
                task=detected_task,
                verbose=bool(verbose),
                enable_reporting=with_report,
            )
        else:
            export_stats = exporter.export_pytorch(
                model=pytorch_model,
                output_path=out_path,
                export_config=cfg,
                model_id=model,
                task=detected_task,
                verbose=bool(verbose),
                enable_reporting=with_report,
            )
        logger.debug("Export stats: %s", export_stats)

        console.print(f"\n[bold green]Success![/bold green] Model exported to: {out_path}")

        # Show report file locations if enabled
        if with_report:
            base_name = out_path.stem
            report_dir = out_path.parent
            console.print("\n[bold]Generated reports:[/bold]")
            md_report = report_dir / f"{base_name}_htp_export_report.md"
            json_metadata = report_dir / f"{base_name}_htp_metadata.json"
            if md_report.exists():
                console.print(f"  Markdown: {md_report}")
            if json_metadata.exists():
                console.print(f"  JSON: {json_metadata}")

    # Detect a composite pipeline (registry-driven). A composite fans out into one
    # target artifact per sub-component, each written next to <output> with a
    # _<component> stem suffix; a plain model uses the single output path.
    # Detection suppresses only the expected "not a resolvable HF config" case
    # (OSError — e.g. the model reference isn't a hub id / has no local config);
    # intentional loud guards (empty registry, model-task incompatibility) and any
    # unexpected failure are surfaced rather than masked as "not composite".
    components = None
    try:
        if user_script is None:
            from ..loader.resolution import resolve_composite_components

            components = resolve_composite_components(
                model,
                task=task,
                trust_remote_code=trust_remote_code,
            )
    except click.ClickException:
        raise
    except ValueError as e:
        # A genuine (model, task) incompatibility, or an ambiguous composite that
        # needs an explicit --task, is surfaced as a usage error (mirroring
        # `winml config`) instead of being silently downgraded to a single export.
        raise click.UsageError(str(e)) from e
    except RuntimeError:
        # The empty-COMPOSITE_MODEL_REGISTRY guard is meant to fail loudly (a
        # registrations moved/renamed refactor mistake); never mask it as
        # "not composite".
        raise
    except OSError as e:
        # Expected "unavailable" case: the model reference can't be loaded as a HF
        # config (not a hub id / no local config.json). Fall through to the
        # single-model export path, which surfaces its own load error if the
        # reference is truly invalid.
        logger.debug("Composite detection unavailable (config not resolvable): %s", e)
    except Exception as e:
        # Anything else is unexpected: surface it loudly rather than silently
        # producing a single-model artifact for a possibly-composite model.
        raise click.ClickException(f"Composite model detection failed unexpectedly: {e}") from e

    # ── --submodel validation ──────────────────────────────────────────
    if submodel is not None:
        if components is None:
            raise click.BadParameter(
                f"'{submodel}' was specified, but '{model}' "
                f"is not a composite model (no sub-models detected).",
                param_hint="--submodel",
            )
        if submodel not in components:
            raise click.BadParameter(
                f"Unknown sub-model '{submodel}'. Available: {', '.join(components.keys())}",
                param_hint="--submodel",
            )
        components = {submodel: components[submodel]}

    try:
        console.print("\n[bold]Starting export...[/bold]")

        if components:
            # A genuine multi-component fan-out can't take --input-specs (each
            # sub-model resolves its own I/O). But when --submodel narrows the
            # export to exactly one component, --input-specs is meaningful and
            # applies to that single sub-model, so allow it there.
            if input_specs and submodel is None:
                raise click.UsageError(
                    "--input-specs is not supported when exporting multiple sub-models of a "
                    "composite model; each sub-model resolves its own I/O. Select a single "
                    "sub-model with --submodel to apply custom input specs."
                )
            console.print(
                f"[dim]Composite model: {len(components)} sub-models "
                f"(fanned out from {output_path.name} with a _<component> suffix)[/dim]"
            )
            # Fan out flat, suffixing the output stem per component to match the
            # sibling `winml config` layout and the runtime's `*_model.onnx`
            # discovery: e.g. `model.onnx` -> `model_decoder_prefill.onnx`.
            # Each component is loaded and exported independently because a
            # composite's sub-tasks map to distinct model classes/heads (e.g.
            # decoder-prefill vs. decoder-with-past), so the full model is
            # reloaded per component — this N-load cost is intentional.
            sub_outputs = {
                name: output_path.with_stem(f"{output_path.stem}_{name}") for name in components
            }
            # Guard every target up front so an overwrite collision on a later
            # component can't leave an earlier one already written.
            for sub_out in sub_outputs.values():
                _guard_export_output(sub_out, exporter, overwrite)

            # Track sub-models this invocation actually completes. On a mid-run
            # failure we do NOT delete anything (the targets may be pre-existing
            # files the user chose to --overwrite, and a component can fail before
            # touching its file). Instead we warn and list what was written so the
            # user decides whether to keep or remove the partial composite.
            completed: list[Path] = []
            try:
                for name, component_task in components.items():
                    sub_out = sub_outputs[name]
                    console.print(
                        f"\n[bold blue]Sub-model:[/bold blue] {name} (task={component_task})"
                    )
                    _run_component_export(component_task, sub_out)
                    completed.append(sub_out)
            except BaseException:
                _warn_partial_composite(completed)
                raise
        else:
            _guard_export_output(output_path, exporter, overwrite)
            _run_component_export(task, output_path)

    except (click.UsageError, click.ClickException):
        raise
    except Exception as e:
        console.print(f"\n[bold red]Export failed:[/bold red] {e}")
        debug_mode = bool((ctx.obj or {}).get("debug"))
        if debug_mode:
            logger.exception("Export failed")
        else:
            logger.error("Export failed: %s", e)
        raise click.ClickException(f"Export failed: {e}") from e


def _get_exporter(
    target: ExportTarget,
    cgc_options: tuple[str, ...],
) -> CGCExporter | None:
    """Create the optional exporter for a non-default target."""
    from ..export.cgc import CGCExporter

    if target not in EXPORT_TARGETS:
        raise click.UsageError(f"Invalid export target: {target!r}")

    exporter_types = {
        "cgir": CGCExporter,
    }
    exporter_type = exporter_types.get(target)
    if exporter_type is None:
        if cgc_options:
            raise click.UsageError("--cgc-options requires --target cgir")
        return None

    try:
        options = cli_utils.parse_options(
            cgc_options,
            exporter_type.options_type,
            param_hint="--cgc-options",
        )
        return exporter_type(options)
    except click.ClickException:
        raise
    except Exception as e:
        raise click.ClickException(f"Export failed: {e}") from e


def _guard_export_output(
    output_path: Path,
    exporter: CGCExporter | None,
    overwrite: bool,
) -> None:
    """Guard every artifact produced by the selected exporter."""
    artifacts = (output_path,) if exporter is None else exporter.output_artifacts(output_path)
    for index, artifact in enumerate(artifacts):
        cli_utils.guard_output(
            artifact,
            overwrite,
            label="Output" if index == 0 else "Output sidecar",
        )
