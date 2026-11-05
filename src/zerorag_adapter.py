"""Small process adapter for running an installed ZeroRAG checkout.

This project does not vendor ZeroRAG.  ``ZeroRagAdapter`` points at a local
ZeroRAG source directory and invokes its existing scripts with the Python
interpreter running this adapter.  The adapter deliberately keeps the
ZeroRAG command surface explicit so benchmark runs can record the exact
commands in a manifest.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


DOCUMENT_INDEXES = ("linear", "vamana", "vamana_catapults")
"""Values of ``run_simulation.py --document-index``; the graph ones need catapultpy."""


class ZeroRagAdapterError(RuntimeError):
    """Raised when a ZeroRAG command cannot be prepared or completed."""


@dataclass(frozen=True, slots=True)
class CommandResult:
    """Captured result of one ZeroRAG subprocess."""

    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True, slots=True)
class ZeroRagAdapter:
    """Invoke preprocessing and experiment entry points from ZeroRAG.

    ``zerorag_root`` should be the directory containing files such as
    ``download_mind.py`` and ``experiments/run_simulation.py``.  By default,
    commands use the interpreter running this adapter, which should be the
    existing ZeroRAG conda environment.
    """

    zerorag_root: Path
    python_executable: str = sys.executable
    environment: Mapping[str, str] | None = None
    stream_output: bool = True

    def __post_init__(self) -> None:
        root = Path(self.zerorag_root).expanduser().resolve()
        if not root.is_dir():
            raise ZeroRagAdapterError(f"ZeroRAG root does not exist: {root}")
        object.__setattr__(self, "zerorag_root", root)

    @classmethod
    def from_environment(
        cls,
        *,
        environment_variable: str = "ZERORAG_ROOT",
        python_executable: str = sys.executable,
        environment: Mapping[str, str] | None = None,
    ) -> "ZeroRagAdapter":
        """Build an adapter from ``ZERORAG_ROOT`` or raise a clear error."""

        import os

        root = os.environ.get(environment_variable)
        if not root:
            raise ZeroRagAdapterError(
                f"{environment_variable} is not set; point it at the installed "
                "ZeroRAG source directory"
            )
        return cls(
            zerorag_root=Path(root),
            python_executable=python_executable,
            environment=environment,
        )

    def _script(self, relative_path: str) -> Path:
        path = self.zerorag_root / relative_path
        if not path.is_file():
            raise ZeroRagAdapterError(f"ZeroRAG script does not exist: {path}")
        return path

    def _run(
        self,
        relative_script: str,
        arguments: Sequence[str] = (),
        *,
        extra_environment: Mapping[str, str] | None = None,
    ) -> CommandResult:
        script = self._script(relative_script)
        command = (self.python_executable, str(script), *map(str, arguments))
        process_environment = dict(os.environ)
        process_environment.update(self.environment or {})
        process_environment.update(extra_environment or {})
        if self.stream_output:
            result = self._run_streaming(command, process_environment)
        else:
            completed = subprocess.run(
                command,
                cwd=self.zerorag_root,
                env=process_environment or None,
                capture_output=True,
                text=True,
                check=False,
            )
            result = CommandResult(
                command=command,
                returncode=completed.returncode,
                stdout=completed.stdout,
                stderr=completed.stderr,
            )
        if result.returncode != 0:
            raise ZeroRagAdapterError(
                f"ZeroRAG command failed with exit code {result.returncode}: "
                f"{' '.join(command)}\n{result.stderr.strip()}"
            )
        return result

    def _run_streaming(
        self,
        command: tuple[str, ...],
        process_environment: Mapping[str, str],
    ) -> CommandResult:
        process = subprocess.Popen(
            command,
            cwd=self.zerorag_root,
            env=dict(process_environment),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []

        def forward(
            stream,
            parts: list[str],
            output,
        ) -> None:
            for line in iter(stream.readline, ""):
                parts.append(line)
                print(line, end="", file=output, flush=True)
            stream.close()

        stdout_thread = threading.Thread(
            target=forward,
            args=(process.stdout, stdout_parts, sys.stdout),
        )
        stderr_thread = threading.Thread(
            target=forward,
            args=(process.stderr, stderr_parts, sys.stderr),
        )
        stdout_thread.start()
        stderr_thread.start()
        returncode = process.wait()
        stdout_thread.join()
        stderr_thread.join()
        return CommandResult(
            command=command,
            returncode=returncode,
            stdout="".join(stdout_parts),
            stderr="".join(stderr_parts),
        )

    def run_script(
        self,
        relative_script: str,
        arguments: Sequence[str] = (),
    ) -> CommandResult:
        """Run any Python script below the ZeroRAG root."""

        return self._run(relative_script, arguments)

    def download_mind(
        self,
        *,
        output_dir: Path | None = None,
        accept_license: bool = False,
        force: bool = False,
    ) -> CommandResult:
        """Download and extract the MIND train/dev source files."""

        if not accept_license:
            raise ZeroRagAdapterError(
                "MIND license confirmation is required; pass accept_license=True"
            )
        arguments = ["--accept-license"]
        if output_dir is not None:
            arguments.extend(["--output-dir", str(output_dir)])
        if force:
            arguments.append("--force")
        return self._run("download_mind.py", arguments)

    def precompute_mind(
        self,
        *,
        data_dir: Path | None = None,
        random_seed: int = 42,
    ) -> CommandResult:
        """Build ZeroRAG-compatible MIND event and ownership artifacts."""

        arguments = ["--random-seed", str(random_seed)]
        if data_dir is not None:
            arguments.extend(["--data-dir", str(data_dir)])
        return self._run("precompute_mind.py", arguments)

    def compute_embeddings(
        self,
        *,
        dataset: str = "aol",
        metadata: Path | None = None,
        searchable_queries: Path | None = None,
        model: str = "sentence-transformers/all-mpnet-base-v2",
        output_dir: Path | None = None,
        searchable_only: bool = True,
        batch_size: int = 64,
        device: str | None = None,
        doc_dataset: str | None = None,
        all_docs: bool = False,
        limit_docs: int = 0,
        amazon_category: str | None = None,
    ) -> CommandResult:
        """Compute query/document embeddings with ZeroRAG's embedder."""

        arguments = [
            "--dataset",
            dataset,
            "--model",
            model,
            "--batch-size",
            str(batch_size),
        ]
        if metadata is not None:
            arguments.extend(["--metadata", str(metadata)])
        if searchable_queries is not None:
            arguments.extend(["--searchable-queries", str(searchable_queries)])
        if output_dir is not None:
            arguments.extend(["--output-dir", str(output_dir)])
        if searchable_only:
            arguments.append("--searchable-only")
        if device is not None:
            arguments.extend(["--device", device])
        if doc_dataset is not None:
            arguments.extend(["--doc-dataset", doc_dataset])
        if all_docs:
            arguments.append("--all-docs")
        if limit_docs:
            arguments.extend(["--limit-docs", str(limit_docs)])
        if amazon_category is not None:
            arguments.extend(["--amazon-category", amazon_category])
        return self._run("compute_embeddings.py", arguments)

    def download_amazon(
        self,
        *,
        category: str = "electronics",
        output_dir: Path | None = None,
        force: bool = False,
    ) -> CommandResult:
        """Download the Amazon Product Search benchmark and SNAP metadata."""

        arguments = ["--category", category]
        if output_dir is not None:
            arguments.extend(["--output-dir", str(output_dir)])
        if force:
            arguments.append("--force")
        return self._run("download_amazon.py", arguments)

    def precompute_amazon(
        self,
        *,
        category: str = "electronics",
        data_dir: Path | None = None,
        random_seed: int = 42,
        aggregate_peers: int | None = None,
    ) -> CommandResult:
        """Build ZeroRAG-compatible Amazon event and ownership artifacts.

        ``aggregate_peers`` deterministically pools reviewer peers into a
        smaller aggregate topology and writes it below the source data dir.
        """

        arguments = ["--category", category, "--random-seed", str(random_seed)]
        if data_dir is not None:
            arguments.extend(["--data-dir", str(data_dir)])
        if aggregate_peers is not None:
            arguments.extend(["--aggregate-peers", str(aggregate_peers)])
        return self._run("precompute_amazon.py", arguments)

    def pubmedqa_full_retrieval(
        self,
        *,
        hf_root: Path,
        output_dir: Path,
        stage: str = "all",
        device: str = "auto",
    ) -> CommandResult:
        """Embed the full PubMedQA corpus and score exact nearest-doc retrieval.

        ``hf_root`` holds one ``save_to_disk`` directory per PubMedQA config.
        The ``evaluate`` stage gives the centralized retrieval reference.
        """

        arguments = [
            "--stage", stage,
            "--data-root", str(hf_root),
            "--output-dir", str(output_dir),
            "--device", device,
            "--retrieval-device", device,
        ]
        return self._run("scripts/pubmedqa_embed_full_retrieval.py", arguments)

    def precompute_pubmedqa_original_all_mesh(
        self,
        *,
        hf_root: Path,
        source_full_dir: Path,
        output_dir: Path,
        peers: int = 50_000,
        queries_per_peer: int = 30,
        alpha: float = 0.00007,
        random_seed: int = 42,
    ) -> CommandResult:
        """Assign PubMedQA documents to peers by MeSH topic, original questions only.

        This is the variant without GPT rephrasings, so it needs no API key.
        """

        arguments = [
            "--hf-root", str(hf_root),
            "--source-full-dir", str(source_full_dir),
            "--output-dir", str(output_dir),
            "--peers", str(peers),
            "--queries-per-peer", str(queries_per_peer),
            "--alpha", str(alpha),
            "--random-seed", str(random_seed),
        ]
        return self._run("precompute_pubmedqa_original_all_mesh.py", arguments)

    def compute_mind_embeddings(
        self,
        *,
        model: str = "sentence-transformers/all-mpnet-base-v2",
        output_dir: Path | None = None,
        searchable_only: bool = True,
        batch_size: int = 64,
        device: str | None = None,
        limit_docs: int = 0,
    ) -> CommandResult:
        """Compute MIND query/document embeddings with ZeroRAG's embedder."""

        return self.compute_embeddings(
            dataset="mind",
            model=model,
            output_dir=output_dir,
            searchable_only=searchable_only,
            batch_size=batch_size,
            device=device,
            limit_docs=limit_docs,
        )

    def precompute_synthetic(
        self,
        *,
        output_dir: Path,
        topics: int | None = None,
        docs_per_topic: int | None = None,
        users: int | None = None,
        queries_per_user: int | None = None,
        embedding_dim: int | None = None,
        dirichlet_alpha: float | None = None,
        sigma: float | None = None,
        sigma_sweep: Sequence[float] | None = None,
        skip_sigma_sweep: bool = False,
        calibration_query_count: int | None = None,
        random_seed: int | None = None,
        min_target_count: int | None = None,
        relevant_top_k: int | None = None,
    ) -> CommandResult:
        """Generate a synthetic embedding-space dataset with its manifest.

        No text or embedding model is involved, so this is the cheapest way to
        produce simulator-ready artifacts.  Unset options keep the script's
        defaults.

        ``sigma_sweep`` lists the candidate sigmas the calibration sweep tries.
        The script's default candidates suit 768-dim embeddings; smaller
        ``embedding_dim`` needs larger sigmas for topics to overlap.

        ``relevant_top_k`` sets how many exact nearest docs (owned by another
        peer) are written per query as recall ground truth; 0 disables it.
        """

        if skip_sigma_sweep and sigma is None:
            raise ZeroRagAdapterError("sigma is required when skip_sigma_sweep is set")
        arguments = ["--output-dir", str(output_dir)]
        options = {
            "--topics": topics,
            "--docs-per-topic": docs_per_topic,
            "--users": users,
            "--queries-per-user": queries_per_user,
            "--embedding-dim": embedding_dim,
            "--dirichlet-alpha": dirichlet_alpha,
            "--sigma": sigma,
            "--calibration-query-count": calibration_query_count,
            "--random-seed": random_seed,
            "--min-target-count": min_target_count,
            "--relevant-top-k": relevant_top_k,
        }
        for flag, value in options.items():
            if value is not None:
                arguments.extend([flag, str(value)])
        if sigma_sweep is not None:
            arguments.extend(["--sigma-sweep", ",".join(str(value) for value in sigma_sweep)])
        if skip_sigma_sweep:
            arguments.append("--skip-sigma-sweep")
        return self._run("precompute_synthetic.py", arguments)

    def run_simulation(
        self,
        arguments: Sequence[str] = (),
        *,
        document_index: str | None = None,
    ) -> CommandResult:
        """Run ZeroRAG's main simulation entry point.

        ``document_index`` selects how peers search their owned documents (one
        of ``DOCUMENT_INDEXES``); unset keeps the script's default (``linear``).
        """

        return self._run(
            "experiments/run_simulation.py",
            _with_document_index(arguments, document_index),
        )

    def run_lsh_simulation(self, arguments: Sequence[str] = ()) -> CommandResult:
        """Run the LSH simulation entry point."""

        return self._run("experiments/run_lsh_simulation.py", arguments)

    def run_semantica_simulation(
        self,
        arguments: Sequence[str] = (),
    ) -> CommandResult:
        """Run the Semantica simulation entry point."""

        return self._run("experiments/run_semantica_simulation.py", arguments)

    def plot_results(self, arguments: Sequence[str] = ()) -> CommandResult:
        """Run ZeroRAG's existing result plotting entry point."""

        return self._run("experiments/plot_results.py", arguments)

    def source_fingerprint(self) -> str:
        """Return a deterministic hash of tracked source-like files.

        The installed directory has no Git commit to record.  This fingerprint
        gives a benchmark manifest a stable identifier for the source snapshot.
        """

        digest = hashlib.sha256()
        ignored_parts = {".git", "__pycache__"}
        files = sorted(
            path
            for path in self.zerorag_root.rglob("*")
            if path.is_file()
            and not any(
                part in ignored_parts
                for part in path.relative_to(self.zerorag_root).parts
            )
            and path.suffix in {".py", ".toml", ".txt", ".json"}
        )
        for path in files:
            relative = path.relative_to(self.zerorag_root).as_posix()
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
        return digest.hexdigest()

    def manifest_metadata(self) -> dict[str, object]:
        """Return source metadata suitable for a benchmark run manifest."""

        return {
            "source": "local-installed-content",
            "root": str(self.zerorag_root),
            "python_executable": self.python_executable,
            "source_sha256": self.source_fingerprint(),
        }

    def write_manifest_metadata(self, output_path: Path) -> None:
        """Write adapter metadata without running any ZeroRAG command."""

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(self.manifest_metadata(), indent=2) + "\n",
            encoding="utf-8",
        )

    def download_aol(
            self,
            *,
            record_id: str | None = None,
            output_dir: Path,
            include_letor: bool = False,
    )-> CommandResult:
        """Download AOL data from Zenodo using ZeroRAG's download_data.py."""

        arguments = []
        if record_id is not None:
            arguments.extend(["--record-id", str(record_id)])
        
        arguments.extend(["--output-dir", str(output_dir)])
        
        if include_letor:
            arguments.append("--include-letor")
        return self._run("download_data.py", arguments)

    def precompute_aol(
            self,
            *,
            data_dir: Path,
            json_summary_path: Path | None = None,
    ) -> CommandResult:
        """Build ZeroRAG-compatible AOL event and ownership artifacts."""

        input_path = data_dir / "metadata.csv"
        output_path = data_dir / "chronological_searchable_queries.csv.gz"
        arguments = ["--input", str(input_path), "--output", str(output_path)]
        if json_summary_path is not None:
            arguments.extend(["--summary-json", str(json_summary_path)])

        return self._run("precompute_searchable.py", arguments)

    def run_aol_simulation(
            self,
            arguments: Sequence[str] = (),
            *,
            document_index: str | None = None,
    ) -> CommandResult:
        """Run the AOL simulation entry point."""

        return self.run_simulation(arguments, document_index=document_index)


def _with_document_index(
    arguments: Sequence[str],
    document_index: str | None,
) -> list[str]:
    if document_index is None:
        return list(arguments)
    if document_index not in DOCUMENT_INDEXES:
        raise ZeroRagAdapterError(
            f"Unknown document_index {document_index!r}; "
            f"expected one of {', '.join(DOCUMENT_INDEXES)}"
        )
    if "--document-index" in arguments:
        raise ZeroRagAdapterError(
            "Pass document_index or --document-index in arguments, not both"
        )
    return [*arguments, "--document-index", document_index]