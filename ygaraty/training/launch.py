"""Launch a browser-contributed, full-replica DiLoCo training session."""

import argparse
import asyncio
import contextlib
from pathlib import Path
import webbrowser

from .datasets import SOURCES, load_dataset
from .session import TrainingConfig, TrainingSession


@contextlib.contextmanager
def exclusive_run(directory):
    """Prevent two CLI coordinators from publishing to one run (Linux/macOS)."""
    import fcntl

    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (directory / ".coordinator.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(
                "Another coordinator owns this run directory"
            ) from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


async def serve(session, host, port, share, open_browser):
    import uvicorn
    from ygaraty.backends.webgpu.sharing import PublicTunnel
    from .server import create_app

    server = uvicorn.Server(
        uvicorn.Config(
            create_app(session), host=host, port=port, access_log=False
        )
    )
    serving = asyncio.create_task(server.serve())
    tunnel = None
    watchers = []
    try:
        while not server.started:
            if serving.done():
                await serving
                raise RuntimeError("Training server failed to start")
            await asyncio.sleep(0.05)
        url = f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}"
        if share:
            tunnel = PublicTunnel(host, port, session.directory / ".tunnel")
            url = await tunnel.start()
            watchers.append(asyncio.create_task(tunnel.watch()))
        url += "/#" + session.join_token
        print(
            f"\nShare this contributor link (you can open it yourself):\n{url}\n"
            f"Waiting for {session.config.num_workers} contributors. "
            f"Each stores a full model replica.\nCheckpoint: {session.path}\n",
            flush=True,
        )
        if open_browser:
            webbrowser.open(url)
        done, _ = await asyncio.wait(
            [serving, *watchers], return_when=asyncio.FIRST_COMPLETED
        )
        for task in done:
            await task
    finally:
        server.should_exit = True
        for task in watchers:
            task.cancel()
        await asyncio.gather(*watchers, return_exceptions=True)
        if tunnel:
            await tunnel.close()
        with contextlib.suppress(asyncio.CancelledError):
            await serving


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recipe",
        type=str,
        default=None,
        help="Path to a recipe file (.json, .toml, or .py[:symbol]) describing the model & optimizer",
    )
    parser.add_argument(
        "--dataset", choices=tuple(SOURCES), default=None
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to .npz file with named arrays matching recipe inputs (when --recipe is set)",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="Directory of .py/.md text files for token-stream recipes",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use deterministic synthetic batches matching recipe inputs",
    )
    parser.add_argument(
        "--num-workers", type=int, required=True
    )
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-steps", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--channels", type=int, nargs=3, default=[8, 16, 16])
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--outer-learning-rate", type=float, default=0.7)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--optimizer", choices=("adam", "muon"), default="adam")
    parser.add_argument("--muon-learning-rate", type=float, default=0.02)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--muon-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--eval-examples", type=int, default=256)
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument("--round-timeout", type=float, default=600)
    parser.add_argument("--lease-seconds", type=float, default=45)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--precision",
        choices=("webgpu", "float64"),
        default="webgpu",
        help="float64 is JavaScript CPU validation, not a GPU benchmark",
    )
    parser.add_argument("--run-dir", type=Path, default=Path("training-run"))
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / ".cache/ygaraty/datasets",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument(
        "--share",
        action="store_true",
        help="Generate a public HTTPS link using cloudflared",
    )
    parser.add_argument("--open-browser", action="store_true")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if not 1 <= args.port <= 65535:
            raise ValueError("Port must be between 1 and 65535")
        cfg_kwargs = {
            name: getattr(args, name)
            for name in TrainingConfig.__dataclass_fields__
            if hasattr(args, name)
        }
        recipe_bundle = None
        if args.recipe:
            from ygaraty.training.lan_diloco_transformer import (
                load_recipe_training_data,
            )
            from ygaraty.training.recipe_loader import load_recipe_file
            from ygaraty.training.session import GenericDatasetAdapter

            loaded = load_recipe_file(args.recipe)
            recipe_bundle = loaded.to_diloco_bundle()
            cfg_kwargs["recipe_path"] = str(loaded.source)
            cfg_kwargs["batch_size"] = int(recipe_bundle.batch_size)
            opt = recipe_bundle.optimizer_spec or {}
            if "lr" in opt or "learning_rate" in opt:
                cfg_kwargs["learning_rate"] = float(
                    opt.get("lr", opt.get("learning_rate"))
                )
            if "kind" in opt or "optimizer" in opt:
                cfg_kwargs["optimizer"] = str(
                    opt.get("kind", opt.get("optimizer"))
                )
        config = TrainingConfig(**cfg_kwargs)
        if args.share:
            from ygaraty.backends.webgpu.sharing import PublicTunnel

            PublicTunnel(args.host, args.port, args.run_dir).command()
        # Fail on missing optional dependencies before downloading datasets.
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401

        if recipe_bundle is not None:
            resolved = load_recipe_training_data(
                recipe_bundle,
                data_path=args.data,
                dataset_name=args.dataset,
                data_dir=args.data_dir,
                corpus_root=args.corpus,
                synthetic=args.synthetic,
                seed=config.seed,
            )
            print(
                f"Loaded recipe {recipe_bundle.name!r} (data={resolved['source']})…",
                flush=True,
            )
            dataset = GenericDatasetAdapter(
                recipe_bundle, resolved, seed=config.seed
            )
        else:
            dataset_name = args.dataset or "fashion-mnist"
            print(f"Loading verified {dataset_name} data…", flush=True)
            dataset = load_dataset(dataset_name, args.data_dir)
        with exclusive_run(args.run_dir):
            session = TrainingSession(
                config,
                dataset,
                args.run_dir,
                resume=args.resume,
                recipe_bundle=recipe_bundle,
            )
            asyncio.run(
                serve(
                    session,
                    args.host,
                    args.port,
                    args.share,
                    args.open_browser,
                )
            )
    except (ValueError, OSError, ImportError) as error:
        parser.exit(2, f"Training: {error}\n")
    except KeyboardInterrupt:
        pass
    return 0
