'use strict';

const architectures = {
  cnn: {
    name: 'Custom CNN',
    tag: 'From scratch',
    description: 'Trained on lesion images only. A clean baseline for transfer learning.'
  },
  resnet18: {
    name: 'ResNet18',
    tag: 'ImageNet pretrained',
    description: 'All layers fine-tuned on lesions. Asks whether transferred features beat learning from scratch.'
  }
};

for (const button of document.querySelectorAll('[data-model]')) {
  button.addEventListener('click', () => {
    const model = architectures[button.dataset.model];
    if (!model) return;
    for (const candidate of document.querySelectorAll('[data-model]')) {
      candidate.setAttribute('aria-pressed', String(candidate === button));
    }
    document.getElementById('model-name').textContent = model.name;
    document.getElementById('model-tag').textContent = model.tag;
    document.getElementById('model-description').textContent = model.description;
  });
}
