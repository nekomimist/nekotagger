"""Command entry point for the optional Qt desktop editor."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from nekotagger import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nekotagger-gui", description="Open the desktop editor")
    parser.add_argument("folder", nargs="?", type=Path, help="image folder or .nekotagger project")
    parser.add_argument("-r", "--recursive", action="store_true")
    parser.add_argument("-o", "--output-dir", type=Path)
    parser.add_argument("--review-url", metavar="BASE_URL")
    parser.add_argument("--review-model", metavar="MODEL")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)
    review_url = args.review_url.strip() if args.review_url is not None else None
    review_model = args.review_model.strip() if args.review_model is not None else None
    if bool(review_url) != bool(review_model):
        parser.error("--review-url and --review-model must be supplied together")
    try:
        from PySide6.QtWidgets import QApplication
    except ModuleNotFoundError as error:
        if error.name != "PySide6":
            raise
        print("GUI dependencies are missing. Run: uv sync --extra gui", file=sys.stderr)
        return 1

    from nekotagger.gui_settings import inference_store, load_inference_settings
    from nekotagger.gui_window import MainWindow

    app = QApplication([parser.prog])
    app.setApplicationName("nekotagger")
    store = inference_store()
    settings = load_inference_settings(store)
    if review_url is not None or review_model is not None:
        settings = replace(settings, review_url=review_url or "", review_model=review_model or "")
    window = MainWindow(
        settings=settings,
        settings_store=store,
        output_root=args.output_dir,
        recursive=args.recursive,
    )
    window.show()
    if args.folder is not None:
        if args.folder.suffix.lower() == ".nekotagger" and not args.folder.is_dir():
            window.open_project(args.folder)
        else:
            window.open_folder(args.folder)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
