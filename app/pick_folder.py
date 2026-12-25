"""Ask for a dataset folder: a folder-picker window, else a typed path. Remembers it."""
import os

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def ask_folder(given, saved_name: str, what: str) -> str:
    saved = os.path.join(DATA, saved_name)
    if given and os.path.isdir(given.strip('"')):
        path = given.strip('"')
    else:
        last = ""
        try:
            last = open(saved, encoding="utf-8").read().strip()
        except OSError:
            pass
        path = ""
        if last and os.path.isdir(last):
            if input(f"Use this {what} folder?\n  {last}\nPress Enter for yes, or type n: ").strip().lower() != "n":
                path = last
        if not path:
            print(f"A window opens: choose your {what} folder...")
            try:
                import tkinter
                from tkinter import filedialog
                root = tkinter.Tk()
                root.withdraw()
                root.attributes("-topmost", True)
                path = filedialog.askdirectory(title=f"Choose your {what} folder") or ""
                root.destroy()
            except Exception:  # noqa: BLE001
                path = ""
        if not path:
            path = input(f"Paste the full path of your {what} folder and press Enter:\n> ").strip().strip('"')
    if not os.path.isdir(path):
        raise SystemExit(f"Folder not found: {path}")
    os.makedirs(DATA, exist_ok=True)
    with open(saved, "w", encoding="utf-8") as f:
        f.write(path)
    print("Using:", path)
    return path


def ask_dataset_folder(given):
    return ask_folder(given, "asl_citizen_folder.txt", "Microsoft Citizen dataset")
