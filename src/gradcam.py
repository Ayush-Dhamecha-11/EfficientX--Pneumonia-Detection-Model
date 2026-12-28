import torch
import numpy as np
import matplotlib.pyplot as plt

import config
from model import build_model
from dataset import build_datasets, get_transforms


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor):
        self.model.zero_grad()
        output = self.model(input_tensor)
        output.backward(torch.ones_like(output))

        pooled_grads = self.gradients.mean(dim=[0, 2, 3])
        activations = self.activations[0]
        for i in range(activations.shape[0]):
            activations[i, :, :] *= pooled_grads[i]

        heatmap = activations.mean(dim=0).cpu().numpy()
        heatmap = np.maximum(heatmap, 0)
        heatmap /= (heatmap.max() + 1e-8)
        return heatmap, torch.sigmoid(output).item()


def denormalize(tensor):
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * std + mean
    return np.clip(img, 0, 1)


def generate_gradcam_grid(n_samples=6, path="../outputs/gradcam_examples.png"):
    model = build_model(freeze_backbone=False).to(config.DEVICE)
    model.load_state_dict(torch.load(f"../{config.MODEL_PATH}", map_location=config.DEVICE))
    model.eval()

    target_layer = model.features[-1]
    cam = GradCAM(model, target_layer)

    _, _, test_ds = build_datasets()
    indices = np.random.choice(len(test_ds), n_samples, replace=False)

    fig, axes = plt.subplots(2, n_samples, figsize=(3 * n_samples, 6))
    for i, idx in enumerate(indices):
        image, label = test_ds[idx]
        input_tensor = image.unsqueeze(0).to(config.DEVICE)
        heatmap, prob = cam.generate(input_tensor)

        img_np = denormalize(image)
        axes[0, i].imshow(img_np)
        axes[0, i].set_title(f"True: {config.CLASSES[label]}")
        axes[0, i].axis("off")

        axes[1, i].imshow(img_np)
        axes[1, i].imshow(heatmap, cmap="jet", alpha=0.45, extent=(0, img_np.shape[1], img_np.shape[0], 0))
        axes[1, i].set_title(f"Pred: {config.CLASSES[int(prob > 0.5)]} ({prob:.2f})")
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Grad-CAM grid saved to ../{path}")


if __name__ == "__main__":
    generate_gradcam_grid()
