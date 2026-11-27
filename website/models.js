'use strict';
const architectures = {
  cnn: {name: 'Custom CNN', tag: 'Random initialization', description: 'A convolutional neural network trained from scratch on the skin lesion images, providing a baseline for the transfer learning comparison.'},
  resnet18: {name: 'ResNet18', tag: 'ImageNet pretrained', description: 'An ImageNet-pretrained residual network with all layers fine-tuned on the skin lesion images. The comparison asks whether transferred visual features improve on learning from scratch.'}
};
for (const button of document.querySelectorAll('[data-model]')) {
  button.addEventListener('click', () => {
    const model = architectures[button.dataset.model];
    if (!model) return;
    for (const candidate of document.querySelectorAll('[data-model]')) candidate.setAttribute('aria-pressed', String(candidate === button));
    document.getElementById('model-name').textContent = model.name;
    document.getElementById('model-tag').textContent = model.tag;
    document.getElementById('model-description').textContent = model.description;
  });
}
