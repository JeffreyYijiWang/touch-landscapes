"""Scrollable tab content for small windows and Windows display scaling."""
import tkinter as tk
from tkinter import ttk


class ScrollPage(ttk.Frame):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.viewport = tk.Canvas(self, highlightthickness=0, background="#edf1f6", width=600, height=300)
        self.viewport.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(self, orient="vertical", command=self.viewport.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(self, orient="horizontal", command=self.viewport.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.viewport.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.content = ttk.Frame(self.viewport, padding=12)
        self.window_item = self.viewport.create_window(0, 0, window=self.content, anchor="nw")
        self.content.bind("<Configure>", self.resize)
        self.viewport.bind("<Configure>", self.resize)
        self.viewport.bind("<MouseWheel>", lambda e: self.viewport.yview_scroll(-int(e.delta/120), "units"))

    def resize(self, event=None):
        width = max(self.viewport.winfo_width(), self.content.winfo_reqwidth())
        height = max(self.viewport.winfo_height(), self.content.winfo_reqheight())
        self.viewport.itemconfigure(self.window_item, width=width, height=height)
        self.viewport.configure(scrollregion=(0, 0, width, height))
