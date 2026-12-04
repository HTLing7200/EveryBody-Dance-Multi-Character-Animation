import json
import random
import os

import torch
import torchvision.transforms as transforms
from decord import VideoReader
from PIL import Image
from torch.utils.data import Dataset
from transformers import CLIPImageProcessor
import time

import numpy as np


class HumanPoseDataset(Dataset):
    def __init__(
        self,
        img_size,
        img_scale=(1.0, 1.0),
        img_ratio=(0.9, 1.0),
        drop_ratio=0.1,
        guids: list = ["src_mask", "tgt_mask", "dwpose"],
        data_meta_paths=["data/alphapose_meta.json"],
        data_meta_paths_specific = [],
        sample_margin=30,
        switch_prob = 1.0
    ):
        super().__init__()

        self.img_size = img_size
        self.img_scale = img_scale
        self.img_ratio = img_ratio
        self.drop_ratio = drop_ratio
        self.guids = guids
        self.data_meta_paths = data_meta_paths
        self.sample_margin = sample_margin
        self.switch_prob = switch_prob
        print(f"self.switch_prob:{self.switch_prob}")

        # -----
        # vid_meta format:
        # [{'video_path': , 'kps_path': , 'mask':},
        #  {'video_path': , 'kps_path': , 'mask':}]
        # -----
        vid_meta = []
        for data_meta_path in data_meta_paths:
            vid_meta.extend(json.load(open(data_meta_path, "r")))
        self.vid_meta = vid_meta

        vid_meta_specific = []
        for data_meta_path in data_meta_paths_specific:
            vid_meta_specific.extend(json.load(open(data_meta_path, "r")))
        self.vid_meta_specific = vid_meta_specific
        
        self.clip_image_processor = CLIPImageProcessor()

        self.transform1 = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    self.img_size,
                    scale=self.img_scale,
                    ratio=self.img_ratio,
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )
        self.transform2 = transforms.Compose(
            [
                transforms.CenterCrop(self.img_size),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

        self.cond_transform1 = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    self.img_size,
                    scale=self.img_scale,
                    ratio=self.img_ratio,
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                transforms.ToTensor(),
            ]
        )
        self.cond_transform2 = transforms.Compose(
            [
                transforms.CenterCrop(self.img_size,),
                transforms.ToTensor(),
            ]
        )
        self.transform = self.transform1
        self.cond_transform = self.cond_transform1
    
    def get_separate_mask(self,ref_idx,tgt_idx,separate_mask_path, template_shape_tensor, state):
        def binarize(pil):
            pil_array = np.array(pil)
            # 判断像素是否为非纯黑色（任一通道不为0）
            non_black_mask = (pil_array != [0, 0, 0]).any(axis=-1)
            # 将非纯黑像素设为白色
            pil_array[non_black_mask] = [255, 255, 255]
            # 转换回PIL图像
            binary_pil = Image.fromarray(pil_array)
            return binary_pil
        
        MAX_ID_CNT = 4
        ref_mask_list = []
        tgt_mask_list = []
        valid = []
        for id in range(MAX_ID_CNT):
            tgt_path = os.path.join(separate_mask_path, f"{tgt_idx:04d}_{id}.png")
            ref_path = os.path.join(separate_mask_path, f"{ref_idx:04d}_{id}.png")
            try:
                ref_pil = binarize(Image.open(ref_path).convert("RGB"))
                ref_pil = self.augmentation(ref_pil, self.transform, state)

                tgt_pil = binarize(Image.open(tgt_path).convert("RGB"))
                tgt_pil = self.augmentation(tgt_pil, self.transform, state)

                ref_mask_list.append(ref_pil)
                tgt_mask_list.append(tgt_pil)
                valid.append(True)
            except Exception as e:
                ref_mask_list.append(torch.torch.zeros_like(template_shape_tensor))
                tgt_mask_list.append(torch.torch.zeros_like(template_shape_tensor))
                valid.append(False)
        ref_mask_list = torch.stack(ref_mask_list,dim=0)
        tgt_mask_list = torch.stack(tgt_mask_list,dim=0)
        valid = torch.tensor(valid)
        return {
            "ref_mask_list":ref_mask_list,
            "tgt_mask_list":tgt_mask_list,
            "valid":valid,
        }


    def augmentation(self, image, transform, state=None):
        if state is not None:
            torch.set_rng_state(state)
        # 如果是列表，分别对每个图像应用转换
        if isinstance(image, list):
            return [transform(img) for img in image]
        return transform(image)


    
    def get_item_regular(self, index):
        #  print("now use regular")
         while True:
            try:
                video_meta = self.vid_meta[index]
                video_path = video_meta["video_path"]
                alpha_path = video_meta["alphapose_path"]
                separate_mask_path = video_meta["separate_mask_path"]
                video_reader = VideoReader(video_path)
                video_length = min(len(video_reader)-10, 9999999)
                margin = min(self.sample_margin, video_length)

                # 随机采样帧
                ref_img_idx = random.randint(0, video_length - 1)
                if ref_img_idx + margin < video_length:
                    tgt_img_idx = random.randint(ref_img_idx + margin, video_length - 1)
                elif ref_img_idx - margin > 0:
                    tgt_img_idx = random.randint(0, ref_img_idx - margin)
                else:
                    tgt_img_idx = random.randint(0, video_length - 1)

                # 读取图像数据
                ref_img = video_reader[ref_img_idx]
                ref_img_pil = Image.fromarray(ref_img.asnumpy())
                tgt_img = video_reader[tgt_img_idx]
                tgt_img_pil = Image.fromarray(tgt_img.asnumpy())

                # 读取姿态数据
                ref_alphapose_path = os.path.join(alpha_path, f"{ref_img_idx:04d}.png")
                tgt_alphapose_path = os.path.join(alpha_path, f"{tgt_img_idx:04d}.png")
                ref_alphapose_pil = Image.open(ref_alphapose_path).convert("RGB")
                tgt_alphapose_pil = Image.open(tgt_alphapose_path).convert("RGB")

                # 数据增强
                state = torch.get_rng_state()
                tgt_img = self.augmentation(tgt_img_pil, self.transform, state)
                ref_img_vae = self.augmentation(ref_img_pil, self.transform, state)
                
                # CLIP 特征提取
                clip_image = self.clip_image_processor(
                    images=ref_img_pil, return_tensors="pt"
                ).pixel_values[0]
                
                # 姿态数据增强
                ref_alphapose_img = self.augmentation(ref_alphapose_pil, self.cond_transform, state)
                tgt_alphapose_img = self.augmentation(tgt_alphapose_pil, self.cond_transform, state)

                separate_mask_path = video_meta["separate_mask_path"]
                mask_pair = self.get_separate_mask(ref_img_idx,tgt_img_idx,separate_mask_path, ref_img_vae, state)
                # 构建样本
                
                sample = dict(
                    img=tgt_img,
                    ref_img=ref_img_vae,
                    clip_images=clip_image,
                    ref_alphapose=ref_alphapose_img,
                    tgt_alphapose=tgt_alphapose_img,
                    mask_pair = mask_pair,
                    ref_path = [ref_alphapose_path],
                    tgt_path = [tgt_alphapose_path]
                )
                return sample

            except Exception as e:
                print(f"Error processing sample (index={index}): {str(e)}")
                # 自动重试当前样本，考虑加入随机延迟防止死循环
                time.sleep(0.1)
                continue
            
    def get_switch_specific(self,index):
        # print("now use specific")
        while True:
            try:
                now = 351
                video_meta = self.vid_meta_specific[index]
                video_path = video_meta["video_path"]
                alpha_path = video_meta["alphapose_path"]

                video_reader = VideoReader(video_path)
                keys = ["0-1","1-0"]
                random.shuffle(keys)
                ref_key, tgt_key = keys  # 随机决定参考和目标来源
                video_length = min(len(video_reader)-10, 9999999)
                # 随机选择索引
                ref_img_idx = random.choice(video_meta[ref_key])
                tgt_img_idx = random.choice(video_meta[tgt_key])
                # print(ref_img_idx,tgt_img_idx,"295")
                # 读取图像数据
                ref_img = video_reader[ref_img_idx]
                ref_img_pil = Image.fromarray(ref_img.asnumpy())
                tgt_img = video_reader[tgt_img_idx]
                tgt_img_pil = Image.fromarray(tgt_img.asnumpy())
                now = 370
                # 读取姿态数据
                ref_alphapose_path = os.path.join(alpha_path, f"{ref_img_idx:04d}.png")
                tgt_alphapose_path = os.path.join(alpha_path, f"{tgt_img_idx:04d}.png")
                ref_alphapose_pil = Image.open(ref_alphapose_path).convert("RGB")
                tgt_alphapose_pil = Image.open(tgt_alphapose_path).convert("RGB")
                now = 375
                # 数据增强
                state = torch.get_rng_state()
                tgt_img = self.augmentation(tgt_img_pil, self.transform, state)
                ref_img_vae = self.augmentation(ref_img_pil, self.transform, state)
                now = 382
                # CLIP 特征提取
                clip_image = self.clip_image_processor(
                    images=ref_img_pil, return_tensors="pt"
                ).pixel_values[0]
                
                # 姿态数据增强
                ref_alphapose_img = self.augmentation(ref_alphapose_pil, self.cond_transform, state)
                tgt_alphapose_img = self.augmentation(tgt_alphapose_pil, self.cond_transform, state)
                now = 391
                separate_mask_path = video_meta["separate_mask_path"]
                mask_pair = self.get_separate_mask(ref_img_idx,tgt_img_idx,separate_mask_path, ref_img_vae, state)
                # 构建样本
                now = 395
                sample = dict(
                    img=tgt_img,
                    ref_img=ref_img_vae,
                    clip_images=clip_image,
                    ref_alphapose=ref_alphapose_img,
                    tgt_alphapose=tgt_alphapose_img,
                    mask_pair = mask_pair,
                    ref_path = [ref_alphapose_path],
                    tgt_path = [tgt_alphapose_path]
                )
                return sample

            except Exception as e:
                print(f"Error processing sample (index={index}): {str(e)}")
                print(ref_key, tgt_key, ref_img_idx, tgt_img_idx)
                # 自动重试当前样本，考虑加入随机延迟防止死循环
                time.sleep(0.1)
                continue


    def __getitem__(self, index):
        if random.random() < 0.5:
            self.transform = self.transform1
            self.cond_transform = self.cond_transform1
        else:
            self.transform = self.transform2
            self.cond_transform = self.cond_transform2

        if random.random() < self.switch_prob:
        # 使用特定数据集，索引取模以避免溢出
            specific_index = index % len(self.vid_meta_specific)
            return self.get_switch_specific(specific_index)
        else:
            # 使用常规数据集，索引取模以避免溢出
            regular_index = index % len(self.vid_meta)
            return self.get_item_regular(regular_index)
       
    def __len__(self):
        return max(len(self.vid_meta), len(self.vid_meta_specific))*2
