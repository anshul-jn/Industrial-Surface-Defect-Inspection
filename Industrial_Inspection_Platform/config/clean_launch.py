import json
import os

NB_PATH = r"F:\Sem_5\Deep learning Project\Industrial_Inspection_Platform\notebooks\06_Gradio_Inspection_Dashboard.ipynb"
APP_PATH = r"F:\Sem_5\Deep learning Project\Industrial_Inspection_Platform\app.py"

with open(NB_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Cell 3
c3 = "".join(nb["cells"][3]["source"])
c3 = c3.replace(
    'with gr.Blocks(title="Industrial Surface Quality Intelligence Platform", css=custom_css, theme=theme) as demo:',
    'with gr.Blocks(title="Industrial Surface Quality Intelligence Platform") as demo:'
)
nb["cells"][3]["source"] = [l + "\n" for l in c3.split("\n")[:-1]] + [c3.split("\n")[-1]]

# Cell 4
c4 = """# 4. Launch Gradio Dashboard Interface
import os
import tempfile
import gradio as gr

# Automatically close any existing Gradio server in this session to free the port
try:
    gr.close_all()
except Exception:
    pass

# Configure security whitelist for file access (Gradio 6 allowed_paths)
allowed_paths = [
    PLATFORM_ROOT,
    os.path.join(PLATFORM_ROOT, "outputs"),
    os.path.join(PLATFORM_ROOT, "outputs", "exported_reports"),
    os.path.join(PLATFORM_ROOT, "outputs", "batch_results"),
    os.path.join(PLATFORM_ROOT, "outputs", "inspections"),
    os.path.join(PLATFORM_ROOT, "assets", "sample_images"),
    tempfile.gettempdir()
]

def launch_app():
    # Launch Gradio Block Application with automatic fallback if port is busy
    try:
        demo.launch(
            server_name="127.0.0.1",
            server_port=7860,
            share=False,
            debug=True,
            show_error=True,
            theme=theme,
            css=custom_css,
            allowed_paths=allowed_paths
        )
    except OSError:
        print("[INFO] Port 7860 is currently occupied. Launching on automatic available port...")
        demo.launch(
            server_name="127.0.0.1",
            share=False,
            debug=True,
            show_error=True,
            theme=theme,
            css=custom_css,
            allowed_paths=allowed_paths
        )

if __name__ == "__main__":
    launch_app()
"""
nb["cells"][4]["source"] = [l + "\n" for l in c4.split("\n")[:-1]] + [c4.split("\n")[-1]]

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Updated 06_Gradio_Inspection_Dashboard.ipynb cleanly.")

c1 = "".join(nb["cells"][1]["source"])
c2 = "".join(nb["cells"][2]["source"])

with open(APP_PATH, "w", encoding="utf-8") as f:
    f.write(c1 + "\n\n" + c2 + "\n\n" + c3 + "\n\n" + c4)

print("Updated app.py cleanly.")
