"""Run with python -m App.app from the repository root."""

import argparse
import logging
from App.config.settings import AppConfig


def main():
    parser = argparse.ArgumentParser(description="Video trajectory monitoring")
    parser.add_argument(
        "--config", help="JSON settings; paths resolve relative to this file"
    )
    parser.add_argument(
        "--headless",
        metavar="SOURCE",
        help="Process and export without a graphical interface",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    config = AppConfig.load(args.config) if args.config else AppConfig()
    if args.headless:
        from App.core.controller import AppController

        controller = AppController(config)
        controller.start(args.headless)
        try:
            controller.join()
        except KeyboardInterrupt:
            controller.stop()
            controller.join(timeout=2)
        if controller.error:
            raise SystemExit(1)
        print(controller.session_path)
    else:
        from App.ui.dashboard import DashboardApp

        DashboardApp(config).run()


if __name__ == "__main__":
    main()
