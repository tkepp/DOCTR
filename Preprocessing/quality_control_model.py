# %%
import argparse

import pandas as pd
from sklearn.model_selection import train_test_split
import torch.nn as nn
import SimpleITK as sitk
import numpy as np
from PIL import Image
import torch
import torch.nn
import tqdm
import concurrent.futures
import os
import datetime
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import numpy as np
    
class ImageQSModel(torch.nn.Module):
    def __init__(self, avg_pool_size=(1,46), ksize=(100,1), image_size=(200, 276), num_kernels_conv=8, num_classes=4):
        super().__init__()
        H,W = image_size
        self.avg_pool = nn.AvgPool2d((avg_pool_size), stride=(1, avg_pool_size[1]//2), padding=(0,0))
        self.conv = nn.Conv2d(1, num_kernels_conv, kernel_size=ksize, stride=(2,1), padding=(0,0))
        self.relu = nn.ReLU()
        output_size_avg_pool = (H//avg_pool_size[0], (W-avg_pool_size[1])//(avg_pool_size[1]//2)+1)
        
        self.linear = nn.Linear(num_kernels_conv * ((H-ksize[0])//2+1)*output_size_avg_pool[1], num_classes)
    
    def forward(self, x):
        x = self.avg_pool(x)
        x = self.conv(x)
        x = self.relu(x)
        x = x.view(x.shape[0], -1)
        x = self.linear(x)
        return x


def load_image(img_path):
    img = sitk.ReadImage(str(img_path))
    ar = sitk.GetArrayFromImage(img)
    ar = ar[ar.shape[0]//2-5:ar.shape[0]//2+5].mean(axis=0)
    #profile = np.mean(ar[:,100:-100],axis=-1)
    #enface_img = np.array(Image.open(enface_path))
    return Image.fromarray(ar)


def load_images_mp(img_paths, max_workers=8):
    images = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(tqdm.tqdm(executor.map(load_image, img_paths), total=len(img_paths)))
    return results

def load_images(img_paths):
    images = []
    for img_path in tqdm.tqdm(img_paths, total=len(img_paths)):
        try:
            images.append(np.array(load_image(img_path)))
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
    return np.stack(images, axis=0)

def map_quality_to_classes(qs_values):
    keys = ['y', 'c', 'v', 'n']
    qs_values = qs_values.apply(lambda x: keys.index(x))
    return qs_values.values

class QSDataset(torch.utils.data.Dataset):
    def __init__(self, df, max_workers=1) -> None:
        img_paths = df['path']
        enface_path = df['enface_path']
        self.quality_classes = map_quality_to_classes(df['is_ok'])
        if max_workers > 1:
            self.images = load_images_mp(img_paths, max_workers=max_workers)
        else:
            self.images = load_images(img_paths)
        #self.images = [Image.fromarray(np.random.rand(200, 276)*255).convert('L') for _ in range(len(img_paths))]
        print(f"Loaded {len(self.images)} images.")
        self.pipeline = augment_pipeline('simple')
    def __len__(self):
        return len(self.quality_classes)
    
    def __getitem__(self, idx):
        return self.pipeline(self.images[idx]), self.quality_classes[idx]
    
class ToTensorNoRescale:
    def __call__(self, img):
        # If the image is in PIL format, convert it to a NumPy array
        if isinstance(img, Image.Image):
            img = np.array(img)[None]
        # Convert the NumPy array to a PyTorch tensor and permute the dimensions
        img = torch.from_numpy(img).float()
        if img.ndim == 2:
            img = img.unsqueeze(0)  # Add a channel dimension if it's missing
        return img


class RandomHorizontalFlip:
    """Flips the last (horizontal) axis of a tensor with probability p (same as torchvision's RandomHorizontalFlip)."""
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if torch.rand(1).item() < self.p:
            return torch.flip(img, dims=[-1])
        return img


class Compose:
    """Applies the transforms one after the other."""
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img):
        for t in self.transforms:
            img = t(img)
        return img


def augment_pipeline(name):
    if name=='simple':
        # just flip
        return Compose([ToTensorNoRescale(), RandomHorizontalFlip()])


def exponential_moving_average(data, alpha):
        """
        Calculate the Exponential Moving Average (EMA) of a given data series.

        Parameters:
        data (list or array-like): The data series to calculate the EMA for.
        alpha (float): The smoothing factor, must be between 0 and 1. Often calculated as 2 / (N + 1) where N is the number of periods.

        Returns:
        list: The EMA of the data series.
        """
        if not 0 < alpha <= 1:
            raise ValueError("Alpha must be between 0 and 1")

        ema = []
        ema.append(data[0])  # The first EMA value is the same as the first data point
        
        for price in data[1:]:
            ema_value = alpha * price + (1 - alpha) * ema[-1]
            ema.append(ema_value)
        return ema


def inference(df, model, args):
    # Apply model to all other data:
    def make_key(row):
        return f"{row['sub_id']:03d}-{row['session']}-0{row['series']}-0{row['eye']}"
    df['subject-session-series-eye'] = df.apply(make_key, axis=1)
    df_inference = pd.read_csv('csv-files/all_files.csv', index_col=0)
    #df_inference = df_inference[df_inference['split'] == 'inference']
    print(df_inference['series'])
    df_inference['subject-session-series-eye'] = df_inference.apply(make_key, axis=1)
    print(df['subject-session-series-eye'].head())
    print(df_inference['subject-session-series-eye'].head())
    print("Before dropping, df_inference has shape:", df_inference.shape)
    df_inference['split'] = 'inference'
    # set train split for df rows  
    df_inference.loc[df_inference['subject-session-series-eye'].isin(df['subject-session-series-eye']), 'split'] = 'train'
    df_inference['score'] = -1
    df_inference.set_index('subject-session-series-eye', inplace=True)
    for ssse in df['subject-session-series-eye']:
        df_inference.loc[ssse, 'score'] = df.loc[df['subject-session-series-eye'] == ssse, 'gt_quality_class'].values[0]
    df_inference.reset_index(inplace=True)

    df_test_split = df_inference[~df_inference['subject-session-series-eye'].isin(df['subject-session-series-eye'])]
    print("After dropping, df_inference has shape:", df_test_split.shape)
    score = []
    for idx, row in df_test_split.iterrows():
        subject = row['sub_id']
        session = row['session']
        series = row['series']
        eye = row['eye']
        try:
            path = os.path.join(args.input_dir, f'HomeOCT/{subject:03d}/{eye}/{session}_0{series}.nii.gz')
            # load data
            img = load_image(path)
        except (FileNotFoundError, RuntimeError) as e:
            print(f"Error loading image for subject/eye/session_series {subject}/{eye}/{session}_{series}: {e}")
            continue
        img = ToTensorNoRescale()(img).unsqueeze(0) / 255.0
        with torch.no_grad():
            pred = model(img)
            score.append(pred.argmax(dim=1).item())
        df_inference.loc[idx, 'score'] = pred.argmax(dim=1).item()
    df_inference.to_csv("qs_score_inference.csv", index=False)
    return df_inference, df

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a quality model for OCT images.')
    parser.add_argument('input_dir', type=str, help='Input directory containing the data.')
    parser.add_argument('--num_epochs', type=int, default=200, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')
    args = parser.parse_args()
    num_epochs = args.num_epochs
    batch_size = args.batch_size
    
    output_folder = 'qs_model_results-' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    os.makedirs(output_folder, exist_ok=True)
    # save args to txt file in output folder
    with open(os.path.join(output_folder, 'args.txt'), 'w') as f:
        f.write(str(args))
    df = pd.read_csv('csv-files/quality.csv')
    df['path'] = df['path'].apply(lambda x: x.replace('DATA_ROOT', args.input_dir))
    weights = torch.tensor([1, 1, 1, 10.], dtype=torch.float32)
    model = ImageQSModel()
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # %%
    dataset = QSDataset(df)
    train_ds, val_ds = torch.utils.data.random_split(dataset, [int(len(dataset)*0.8), len(dataset)-int(len(dataset)*0.8)])
    dl_train = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    #item = next(iter(dl_train))
    dl_val = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=True)

    best_val_loss = np.inf
    val_loss_per_epoch = []
    train_loss_per_epoch = []
    # Training loop
    for epoch in range(num_epochs):
        model.train()
        loss_epoch = 0
        for i, (x, y) in enumerate(dl_train):
            optimizer.zero_grad()
            x = x.float() / 255.0
            y_pred = model(x)
            loss = criterion(y_pred, y)
            loss.backward()
            optimizer.step()
            if i % 10 == 0:
                print(f'Epoch {epoch}, iter {i}, loss: {loss.item()}')
            loss_epoch += loss.item()
        loss_epoch /= len(dl_train)
        train_loss_per_epoch.append(loss_epoch)
        
                
        model.eval()
        with torch.no_grad():
            epoch_val_loss = 0
            preds, ys = [], []
            for i, (x, y) in enumerate(dl_val):
                x = x.float() / 255.0
                y_pred = model(x)
                preds.append(y_pred)
                ys.append(y)
                loss = criterion(y_pred, y)
                print(f'Epoch {epoch}, val iter {i}, loss: {loss.item()}')
                epoch_val_loss += loss.item()
            epoch_val_loss /= len(dl_val)
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                torch.save(model.state_dict(), os.path.join(output_folder, 'quality_model_best.pth')) 
                # Calc confusion matrix based on preds and ys
                preds = torch.cat(preds, dim=0)
                ys = torch.cat(ys, dim=0)
                cm = confusion_matrix(ys.numpy(), preds.argmax(dim=1).numpy(), labels=[0, 1, 2, 3])
                # save confusion matrix as csv
                pd.DataFrame(cm).to_csv(os.path.join(output_folder, 'confusion_matrix_model_best.csv'), index=False)

            epoch_val_loss /= len(dl_val)
            val_loss_per_epoch.append(epoch_val_loss)
    # save model
    torch.save(model.state_dict(), os.path.join(output_folder, 'quality_model.pth'))
    # plot losses

    plt.plot(exponential_moving_average(train_loss_per_epoch, 0.1), label='train_loss')
    plt.plot(exponential_moving_average(val_loss_per_epoch, 0.1), label='val_loss')
    plt.ylim(0, 1.5)
    plt.legend()
    plt.savefig(os.path.join(output_folder, 'losses.png'))
    # save losses
    pd.DataFrame({'train_loss': train_loss_per_epoch, 'val_loss': val_loss_per_epoch}).to_csv(os.path.join(output_folder, 'losses.csv'), index=False)
    
    # df_all: all volumes of all_files.csv; labelled volumes keep their manual class, the others get the predicted class
    df_all, df = inference(df, model, args)
    df_all.to_csv(os.path.join(output_folder, 'quality_scores_all.csv'), index=False)
    # per acquisition series (sub_id, session, eye): among the volumes of class 0 (clean), the one with the highest
    # Visotec quality value (column 'quality' of all_files.csv)
    df_all['quality'] = (df_all['score'] == 0).astype(float) * (df_all['quality'])
    df_all = df_all.sort_values('quality', ascending=False).groupby(['sub_id', 'session', 'eye']).head(1)
    df_all = df_all.sort_values(['sub_id', 'eye', 'session']).reset_index(drop=True)
    df_all.to_csv(os.path.join(output_folder, 'quality_scores_top3.csv'), index=False)
    print('Results in file: ', os.path.join(output_folder, 'quality_scores_top3.csv'))