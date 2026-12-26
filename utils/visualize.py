from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

def save_confusion_matrix(y_true, y_pred, class_names, output_path="confusion_matrix.png"):
    output_path = Path(output_path)
    display = ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=class_names,
        xticks_rotation=90,
        cmap="Blues",
        colorbar=False,
    )
    display.figure_.set_size_inches(14, 12)
    display.figure_.tight_layout()
    display.figure_.savefig(output_path, dpi=160)
    plt.close(display.figure_)
    print(f"Đã lưu confusion matrix: {output_path}")
