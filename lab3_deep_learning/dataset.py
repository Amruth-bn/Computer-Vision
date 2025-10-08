import numpy as np
from mnist import MNIST  # pip install python-mnist
import logging
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict


def build_dataset_and_loader(batch_size: int, partition: str, logger: logging.Logger, data_dir="./data/"):
    assert partition in ('training', 'testing'), f"{partition} is an invalid partition"
    dataset = MNISTDataset(partition, data_dir, logger)
    dataloader = DataLoader(dataset, batch_size, shuffle=partition == 'training', num_workers=2,
                            collate_fn=dataset.collate_fnc)
    return dataset, dataloader


class MNISTDataset(Dataset):
    imsize = 28

    def __init__(self, partition: str, mnist_dir: str, logger: logging.Logger):
        assert partition in ('training', 'testing'), f"{partition} is an invalid partition"
        mnist = MNIST(mnist_dir)
        raw_dataset_parser = getattr(mnist, f"load_{partition}")
        self.images, self.labels = raw_dataset_parser()
        self.nimages = len(self.images)
        logger.info(f"Loaded {self.nimages} images for {partition}")

    def __len__(self):
        return self.nimages

    def __getitem__(self, index: int) -> Dict:
        """
        Return a single data point (a pair of image & label) at the position `index` in the dataset.

        :param index: Index of the data point to be accessed
        :return: {
            'image': np.ndarray, shape (28 * 28), NOTE: images loaded from raw_dataset are flattened into a 1-D array
            'label': int
        }
        """
        img = np.array(self.images[index], dtype=np.float32) / 255.0  # Normalize pixel values to [0,1]
        label = self.labels[index]
        
        return {'image': img, 'label': label}

    @staticmethod
    def collate_fnc(data_batch: List[Dict]) -> Dict:
        """
        Recipe for batching individual data_dict into a mini-batch.

        :param data_batch: A List of N dicts, each dict is:
            {
                'image': np.ndarray, shape (28 * 28),
                'label': int
            }
        :return: A single dict:
            {
                'image': np.ndarray, shape (N, 28 * 28),
                'label': np.ndarray, shape (N,)
            }
        """
        images = np.stack([sample['image'] for sample in data_batch], axis=0)
        labels = np.array([sample['label'] for sample in data_batch], dtype=np.int64)

        return {'image': images, 'label': labels}
        
print("Dataset script finished execution successfully!")
