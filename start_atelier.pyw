"""Double-click on Windows to open the local studio (requires Python with Tk)."""
import traceback

if __name__ == '__main__':
    try:
        from atelier_fourier.gui import main
        main()
    except Exception:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk(); root.withdraw()
        messagebox.showerror('傅里叶画室', '无法启动。如果缺少依赖，请在工程目录执行 python -m pip install .\n\n' + traceback.format_exc(limit=4))
        root.destroy()
