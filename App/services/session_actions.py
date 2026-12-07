"""Session actions emit events; their worker never touches widgets."""

from queue import Queue, Empty
from threading import Thread
from App.services.diagnostics import safe_message
from App.services.export_service import export_plots


class ExportJob:
    def __init__(self, exporter=export_plots):
        self.exporter = exporter
        self.events = Queue()
        self.busy = False
        self.thread = None

    def start(self, controller, path):
        if self.busy or path is None:
            return False
        self.busy = True
        self.events.put(("progress", "Finalizing session…", 10))
        if controller is not None and not controller.finished.is_set():
            controller.stop()

        def work():
            try:
                if controller is not None:
                    controller.join()
                self.events.put(("progress", "Generating plots…", 35))
                self.exporter(path)
                self.events.put(("success", f"Session exported to {path}", path))
            except Exception as error:
                self.events.put(("error", safe_message(error), path))
            finally:
                self.events.put(("finished", "", None))

        self.thread = Thread(target=work, name="session-export", daemon=True)
        self.thread.start()
        return True

    def poll(self):
        events = []
        while True:
            try:
                event = self.events.get_nowait()
            except Empty:
                break
            if event[0] == "finished":
                self.busy = False
            events.append(event)
        return events
