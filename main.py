import os
import sys
import threading
import tkinter as tk
from tkinter import messagebox

from mouse_control import MouseControlConfig, VirtualMouseController


def _mediapipe_package_root() -> str:
    import mediapipe  # local import so packaging still works

    return os.path.dirname(mediapipe.__file__)


def build_pyinstaller_command() -> str:
    mp_root = _mediapipe_package_root()

    add_data_args: list[str] = []
    for folder_name in ("modules", "graphs", "tasks"):
        src = os.path.join(mp_root, folder_name)
        if os.path.isdir(src):
            add_data_args.append(f'--add-data "{src};mediapipe/{folder_name}"')

    add_data = " ".join(add_data_args)

    return (
        "py -3 -m PyInstaller "
        "--noconsole --onefile "
        "--name VirtualMouse "
        f"{add_data} "
        "main.py"
    )


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Virtual Mouse Controller")
        self.root.resizable(False, False)

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._status_var = tk.StringVar(value="Stopped")

        frm = tk.Frame(root, padx=12, pady=12)
        frm.pack(fill="both", expand=True)

        tk.Label(frm, text="AI Virtual Mouse", font=("Segoe UI", 14, "bold")).pack(anchor="w")
        tk.Label(frm, text="Hand movement -> cursor\nPinch (thumb+index) -> left click\nPress 'q' in camera window to stop", justify="left").pack(
            anchor="w", pady=(6, 10)
        )

        tk.Label(frm, textvariable=self._status_var, font=("Segoe UI", 10)).pack(anchor="w", pady=(0, 10))

        btns = tk.Frame(frm)
        btns.pack(fill="x")

        self._btn_start = tk.Button(btns, text="Start", width=12, command=self.start)
        self._btn_start.pack(side="left")

        self._btn_stop = tk.Button(btns, text="Stop", width=12, command=self.stop, state="disabled")
        self._btn_stop.pack(side="left", padx=(8, 0))

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return

        self._stop_event.clear()

        cfg = MouseControlConfig()

        def worker() -> None:
            try:
                VirtualMouseController(stop_event=self._stop_event, config=cfg).run()
            except Exception as e:
                err_text = str(e)
                self.root.after(0, lambda m=err_text: messagebox.showerror("Virtual Mouse", m))
            finally:
                self.root.after(0, self._on_worker_stopped)

        self._thread = threading.Thread(target=worker, daemon=True)
        self._thread.start()

        self._status_var.set("Running")
        self._btn_start.configure(state="disabled")
        self._btn_stop.configure(state="normal")

    def stop(self) -> None:
        self._stop_event.set()

    def _on_worker_stopped(self) -> None:
        self._status_var.set("Stopped")
        self._btn_start.configure(state="normal")
        self._btn_stop.configure(state="disabled")

    def on_close(self) -> None:
        self.stop()
        self.root.after(200, self.root.destroy)


def main() -> int:
    if "--print-build-cmd" in sys.argv:
        print(build_pyinstaller_command())
        return 0

    root = tk.Tk()
    app = App(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
