import atexit
import ctypes as c
from ctypes import wintypes as w
import os
import queue
import sys
import tempfile
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

if getattr(sys, "frozen", False):
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path(sys._MEIPASS) / "browsers")
if sys.stdout is None:
    _devnull = open(os.devnull, "w", encoding="utf-8")
    atexit.register(_devnull.close)
    sys.stdout = sys.stderr = _devnull

SUBCLASSPROC = c.WINFUNCTYPE(
    c.c_ssize_t, w.HWND, w.UINT, w.WPARAM, w.LPARAM, c.c_size_t, c.c_size_t
)


def convert(src, folder, mode, page=None):
    from vectorize_ultra import vectorize_ultra

    target = folder or src.parent
    with tempfile.NamedTemporaryFile(dir=target, suffix=".svg", delete=False) as f:
        tmp = Path(f.name)
    try:
        vectorize_ultra(str(src), str(tmp), force_mode=mode, page=page)
        for i in range(1, 100000):
            dest = target / (src.stem + "_ultra" + (f" ({i})" if i > 1 else "") + ".svg")
            try:
                return tmp.rename(dest)
            except FileExistsError:
                continue
        raise FileExistsError("同名檔案過多")
    finally:
        tmp.unlink(missing_ok=True)


def enable_drop(root, add):
    shell, com = c.windll.shell32, c.windll.comctl32
    query = shell.DragQueryFileW
    query.argtypes = [w.HANDLE, w.UINT, c.c_wchar_p, w.UINT]
    query.restype = w.UINT
    shell.DragFinish.argtypes = [w.HANDLE]
    shell.DragFinish.restype = None
    shell.DragAcceptFiles.argtypes = [w.HWND, w.BOOL]
    shell.DragAcceptFiles.restype = None
    com.DefSubclassProc.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
    com.DefSubclassProc.restype = c.c_ssize_t
    com.SetWindowSubclass.argtypes = [w.HWND, SUBCLASSPROC, c.c_size_t, c.c_size_t]
    com.SetWindowSubclass.restype = w.BOOL
    com.RemoveWindowSubclass.argtypes = [w.HWND, SUBCLASSPROC, c.c_size_t]
    com.RemoveWindowSubclass.restype = w.BOOL

    drops = queue.SimpleQueue()

    @SUBCLASSPROC
    def proc(hwnd, msg, wp, lp, ident, data):
        if msg == 0x233:
            try:
                paths = []
                for i in range(query(wp, 0xFFFFFFFF, None, 0)):
                    buf = c.create_unicode_buffer(query(wp, i, None, 0) + 1)
                    query(wp, i, buf, len(buf))
                    paths.append(buf.value)
                drops.put(paths)
            finally:
                shell.DragFinish(wp)
            return 0
        return com.DefSubclassProc(hwnd, msg, wp, lp)

    root.update_idletasks()
    handle = int(root.tk.call("wm", "frame", root._w), 0)

    def drain():
        while not drops.empty():
            add(drops.get())
        root.after(120, drain)

    drain()
    root.drop_proc = proc
    if not com.SetWindowSubclass(handle, proc, 1, 0):
        raise c.WinError()
    shell.DragAcceptFiles(handle, True)

    removed = False

    def cleanup():
        nonlocal removed
        if not removed:
            removed = True
            com.RemoveWindowSubclass(handle, proc, 1)

    return cleanup


def main():
    user32 = c.windll.user32
    user32.SetProcessDPIAware.argtypes = []
    user32.SetProcessDPIAware.restype = w.BOOL
    user32.SetProcessDPIAware()

    root = tk.Tk()
    root.title("Ultra • 圖片轉 SVG")
    root.geometry("850x520")
    root.minsize(650, 390)
    box = ttk.Frame(root, padding=18)
    box.pack(fill="both", expand=True)
    ttk.Label(box, text="Ultra  /  圖片轉 SVG", font=("Microsoft JhengHei UI", 17, "bold")).pack(anchor="w")
    bar = ttk.Frame(box)
    bar.pack(fill="x", pady=12)
    rows = ttk.Treeview(box, columns=("file", "state"), show="headings", selectmode="extended")
    rows.heading("file", text="來源圖片")
    rows.heading("state", text="狀態 / 輸出檔名")
    rows.column("file", width=440)
    rows.column("state", width=320)

    events = queue.Queue()
    files = {}
    busy = False
    folder = None
    cancel_evt = threading.Event()
    modes = {"自動辨識": None, "插畫": "cel", "照片": "photo"}
    status = tk.StringVar(value="將多張圖片拖到視窗，或按「加入圖片」多選")

    def add(paths):
        for p in map(Path, paths):
            if p.is_file() and p not in files.values():
                files[rows.insert("", "end", values=(str(p), "待處理"))] = p
        if paths:
            status.set(f"清單共 {len(files)} 張，可繼續拖入圖片")

    def choose():
        add(filedialog.askopenfilenames(filetypes=[("圖片", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.gif"), ("所有檔案", "*.*")]))

    def remove(ids):
        if not busy:
            for i in tuple(ids):
                rows.delete(i)
                del files[i]

    def output():
        nonlocal folder
        path = filedialog.askdirectory()
        if path:
            folder = Path(path)
            location.set(path)

    def run(jobs, directory, mode):
        from vectorize_ultra import playwright_session

        with playwright_session() as page:
            for n, (i, p) in enumerate(jobs, 1):
                if cancel_evt.is_set():
                    events.put((i, "已取消"))
                    continue
                events.put((i, f"轉換中  {n}/{len(jobs)}"))
                try:
                    result = "完成  " + convert(p, directory, mode, page=page).name
                except Exception as e:
                    result = "失敗  " + (str(e) or type(e).__name__)
                events.put((i, result))
        events.put((None, "cancelled" if cancel_evt.is_set() else "done"))

    def poll():
        nonlocal busy
        while not events.empty():
            i, s = events.get()
            if i is None:
                busy = False
                for widget in controls:
                    widget.state(["!disabled"])
                cancel_btn.state(["disabled"])
                states = [rows.set(k, "state") for k in files]
                counts = tuple(sum(st.startswith(t) for st in states) for t in ("完成", "失敗", "待處理"))
                prefix = "已取消批次。" if s == "cancelled" else ""
                status.set(prefix + "完成 %d 張，失敗 %d 張，待處理 %d 張。雙擊列可查看詳細資訊。" % counts)
                return
            if i in files:
                rows.set(i, "state", s)
                rows.see(i)
                if s.startswith("轉換中"):
                    status.set(s + "  " + files[i].name)
        root.after(100, poll)

    def start():
        nonlocal busy
        jobs = [(i, p) for i, p in files.items() if not rows.set(i, "state").startswith("完成")]
        if not jobs:
            status.set("請加入圖片。已完成的圖片可移除後重新加入。")
            return
        busy = True
        cancel_evt.clear()
        for widget in controls:
            widget.state(["disabled"])
        cancel_btn.state(["!disabled"])
        threading.Thread(target=run, args=(jobs, folder, modes[mode.get()]), daemon=True).start()
        poll()

    def cancel_batch():
        if busy:
            cancel_evt.set()
            cancel_btn.state(["disabled"])
            status.set("正在取消，待目前圖片完成後停止…")

    def button(parent, label, cmd):
        b = ttk.Button(parent, text=label, command=cmd)
        b.pack(side="left", padx=(0, 6))
        return b

    button(bar, "加入圖片…", choose)
    controls = [button(bar, "移除選取", lambda: remove(rows.selection())), button(bar, "清空", lambda: remove(files))]
    mode = ttk.Combobox(bar, values=list(modes), state="readonly", width=10)
    mode.current(0)
    mode.pack(side="right")
    controls.append(mode)

    bottom = ttk.Frame(box)
    bottom.pack(side="bottom", fill="x", pady=10)
    location = tk.StringVar(value="各圖片原始資料夾")
    controls.extend([button(bottom, "輸出資料夾…", output), button(bottom, "開始轉換", start)])
    cancel_btn = button(bottom, "取消", cancel_batch)
    cancel_btn.state(["disabled"])
    ttk.Label(bottom, textvariable=location).pack(side="left")
    ttk.Label(box, textvariable=status).pack(side="bottom", anchor="w", pady=8)

    scroll = ttk.Scrollbar(box, command=rows.yview)
    rows.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    rows.pack(fill="both", expand=True)
    rows.bind("<Double-1>", lambda e: rows.focus() and messagebox.showinfo("詳細資訊", str(files[rows.focus()]) + "\n" + rows.set(rows.focus(), "state")))

    cleanup_drop = enable_drop(root, add)

    def on_close():
        if busy:
            if not messagebox.askyesno("Ultra", "目前仍有圖片轉換中，確定要取消並關閉視窗嗎？"):
                return
            cancel_evt.set()
        cleanup_drop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    add(sys.argv[1:])
    root.mainloop()


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    main()
