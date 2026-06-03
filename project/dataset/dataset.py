import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


class SphereDataset:
    def __init__(self, root_dir, split: str = 'train', dataset_name: str = 'Food101'):
      image_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
      ])
      if dataset_name == 'flowers102':
        self._dataset = datasets.Flowers102(root_dir, split=split, \
          transform=image_transform, download=True)
      elif dataset_name == 'Food101':
        self._dataset = datasets.Food101(root_dir, split=split, \
          transform=image_transform, download=True)

    def get_dataloader(self, batch_size, shuffle=False, num_workers=2):
      return DataLoader(self._dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)

    @staticmethod
    def transform_image(img):
        transform = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        return transform(img)