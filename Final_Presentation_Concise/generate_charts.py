import os
import matplotlib.pyplot as plt
import numpy as np

out_dir = r"F:\Sem_5\Deep learning Project\Final_Presentation_Concise"
os.makedirs(out_dir, exist_ok=True)

# -------------------------------------------------------------
# Chart 1: Slide 5 - Model Comparison Horizontal Bar Chart
# -------------------------------------------------------------
plt.figure(figsize=(8.5, 4.8), dpi=300)
plt.rcParams['font.sans-serif'] = 'Calibri'
plt.rcParams['axes.edgecolor'] = '#E2E8F0'
plt.rcParams['axes.linewidth'] = 1.0

models = [
    "Baseline CNN (3-Stage)",
    "Innovation CNN (Mish + Cosine)",
    "ResNet-50 (Fine-Tuned)",
    "Custom Deep CNN (4-Stage)",
    "ResNet-18 (Deep Residual)"
]
accuracies = [93.33, 96.67, 97.22, 98.33, 99.44]
colors = ['#94A3B8', '#94A3B8', '#64748B', '#0EA5E9', '#0F766E']

y_pos = np.arange(len(models))
bars = plt.barh(y_pos, accuracies, color=colors, height=0.55, edgecolor='none')

plt.xlim(85, 103)
plt.xlabel("Held-Out Test Accuracy (%)", fontsize=14, fontweight='bold', color='#1E3A5F', labelpad=10)
plt.yticks(y_pos, models, fontsize=13, fontweight='bold', color='#334155')
plt.title("Model Classification Accuracy Comparison (NEU-DET)", fontsize=16, fontweight='bold', color='#1E3A5F', pad=15)

# Add exact value labels on bars
for bar in bars:
    w = bar.get_width()
    is_best = (w >= 99.0)
    label_txt = f"{w:.2f}% (Best)" if is_best else f"{w:.2f}%"
    plt.text(w + 0.5, bar.get_y() + bar.get_height()/2.0, label_txt,
             ha='left', va='center', fontsize=12, fontweight='bold',
             color='#0F766E' if is_best else '#334155')

plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)
plt.gca().spines['left'].set_color('#CBD5E1')
plt.gca().spines['bottom'].set_color('#CBD5E1')
plt.grid(axis='x', linestyle='--', alpha=0.35, color='#94A3B8')
plt.tight_layout()

chart5_path = os.path.join(out_dir, "slide5_accuracy_chart.png")
plt.savefig(chart5_path, dpi=300, facecolor='white', bbox_inches='tight')
plt.close()
print("Saved Slide 5 chart to:", chart5_path)

# -------------------------------------------------------------
# Chart 2: Slide 2 - Dataset Split Donut Chart
# -------------------------------------------------------------
plt.figure(figsize=(4.2, 3.8), dpi=300)
plt.rcParams['font.sans-serif'] = 'Calibri'

labels = ['Train Set\n(80%)', 'Val Set\n(10%)', 'Test Set\n(10%)']
sizes = [1440, 180, 180]
colors = ['#0F766E', '#0EA5E9', '#94A3B8']
explode = (0.02, 0.05, 0.05)

wedges, texts, autotexts = plt.pie(
    sizes, labels=labels, autopct='%1.0f%%', pctdistance=0.75,
    colors=colors, explode=explode, startangle=140,
    textprops={'fontsize': 11, 'color': '#1E3A5F', 'fontweight': 'bold'},
    wedgeprops=dict(width=0.45, edgecolor='white', linewidth=2)
)

for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(11)
    autotext.set_fontweight('bold')

plt.title("Leakage-Safe Partition (1,800)", fontsize=13, fontweight='bold', color='#1E3A5F', pad=10)
plt.tight_layout()

chart2_path = os.path.join(out_dir, "slide2_dataset_split.png")
plt.savefig(chart2_path, dpi=300, facecolor='white', bbox_inches='tight')
plt.close()
print("Saved Slide 2 split chart to:", chart2_path)
