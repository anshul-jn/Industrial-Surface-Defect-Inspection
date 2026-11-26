import os
import win32com.client

pptx_path = os.path.abspath(r"F:\Sem_5\Deep learning Project\Final_Presentation_Concise\Industrial_Surface_Defect_Inspection_Concise_Final.pptx")
out_dir = os.path.abspath(r"F:\Sem_5\Deep learning Project\Final_Presentation_Concise\slide_renders")
os.makedirs(out_dir, exist_ok=True)

ppt_app = win32com.client.Dispatch("PowerPoint.Application")
# ppt_app.Visible = 1
pres = ppt_app.Presentations.Open(pptx_path, WithWindow=False)

print(f"Total slides in presentation: {pres.Slides.Count}")
for i in range(1, pres.Slides.Count + 1):
    slide = pres.Slides(i)
    out_file = os.path.join(out_dir, f"slide_{i}.png")
    # Export slide to 1920x1080 PNG
    slide.Export(out_file, "PNG", 1920, 1080)
    print(f"Exported Slide {i} -> {out_file}")

pres.Close()
ppt_app.Quit()
print("All slides successfully rendered to PNG!")
