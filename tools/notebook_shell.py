
from IPython.core.interactiveshell import InteractiveShell


class NotebookShell(InteractiveShell):
    def enable_gui(self, gui=None):
        if gui not in (None, "inline"):
            raise ValueError("Yalnız defter içindeki grafikler desteklenir.")
