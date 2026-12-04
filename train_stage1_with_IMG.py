import argparse
import copy
import logging
import math
import os
import os.path as osp
import random
import warnings
from datetime import datetime
from pathlib import Path

import diffusers
import mlflow
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.utils.tensorboard import SummaryWriter
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs
from diffusers import AutoencoderKL, DDIMScheduler
from diffusers.optimization import get_scheduler
from diffusers.utils import check_min_version
from diffusers.utils.import_utils import is_xformers_available
from omegaconf import OmegaConf
from PIL import Image
from tqdm.auto import tqdm
from transformers import CLIPVisionModelWithProjection
from src.dataset.alpha_image_switch_specific_dwpose import HumanPoseDataset
from src.models.mutual_self_attention_one_reference import ReferenceAttentionControl
from src.models.pose_guider import PoseGuider
from src.models.unet_2d_condition import UNet2DConditionModel
from src.models.unet_3d import UNet3DConditionModel
from src.pipelines.pipeline_pose2img_multi_reference import Pose2ImagePipeline
from src.utils.util import delete_additional_ckpt, import_filename, seed_everything
warnings.filterwarnings("ignore")

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.10.0.dev0")

logger = get_logger(__name__, log_level="INFO")
decouple = False
class Net(nn.Module):
    def __init__(
        self,
        reference_unet: UNet2DConditionModel,
        denoising_unet: UNet3DConditionModel,
        pose_guider: PoseGuider,
        ref_guider: PoseGuider,
        reference_control_writer,
        reference_control_reader,
    ):
        super().__init__()
        self.reference_unet = reference_unet
        self.denoising_unet = denoising_unet
        self.pose_guider = pose_guider
        self.ref_guider = ref_guider
        
        self.reference_control_writer = reference_control_writer
        self.reference_control_reader = reference_control_reader
        
    def forward(
        self,
        noisy_latents,
        timesteps,
        ref_image_latents,
        clip_image_embeds,
        ref_pose_img,
        tgt_pose_img,
        uncond_fwd: bool = False,
        **kwargs
    ):
        
        if ref_pose_img is not None:
            ref_pose_cond_tensor = ref_pose_img.to(device="cuda")
            ref_pose_fea = self.pose_guider(ref_pose_cond_tensor).squeeze(dim=2)
        if tgt_pose_img is not None:
            tgt_pose_cond_tensor = tgt_pose_img.to(device="cuda")
            tgt_pose_fea = self.pose_guider(tgt_pose_cond_tensor)
    
        
        if not uncond_fwd:
            ref_timesteps = torch.zeros_like(timesteps)
            self.reference_unet(
                ref_image_latents,
                ref_timesteps,
                encoder_hidden_states=clip_image_embeds,
                extra_fea=ref_pose_fea if kwargs["use_ref_skl"] else None,
                return_dict=False,
            )
            self.reference_control_reader.update(self.reference_control_writer)
        model_pred = self.denoising_unet(
            noisy_latents,
            timesteps,
            pose_cond_fea=tgt_pose_fea, 
            encoder_hidden_states=clip_image_embeds,
            **kwargs
        ).sample

        return model_pred


def compute_snr(noise_scheduler, timesteps):
    """
    Computes SNR as per
    https://github.com/TiankaiHang/Min-SNR-Diffusion-Training/blob/521b624bd70c67cee4bdf49225915f5945a872e3/guided_diffusion/gaussian_diffusion.py#L847-L849
    """
    alphas_cumprod = noise_scheduler.alphas_cumprod
    sqrt_alphas_cumprod = alphas_cumprod**0.5
    sqrt_one_minus_alphas_cumprod = (1.0 - alphas_cumprod) ** 0.5

    # Expand the tensors.
    # Adapted from https://github.com/TiankaiHang/Min-SNR-Diffusion-Training/blob/521b624bd70c67cee4bdf49225915f5945a872e3/guided_diffusion/gaussian_diffusion.py#L1026
    sqrt_alphas_cumprod = sqrt_alphas_cumprod.to(device=timesteps.device)[
        timesteps
    ].float()
    while len(sqrt_alphas_cumprod.shape) < len(timesteps.shape):
        sqrt_alphas_cumprod = sqrt_alphas_cumprod[..., None]
    alpha = sqrt_alphas_cumprod.expand(timesteps.shape)

    sqrt_one_minus_alphas_cumprod = sqrt_one_minus_alphas_cumprod.to(
        device=timesteps.device
    )[timesteps].float()
    while len(sqrt_one_minus_alphas_cumprod.shape) < len(timesteps.shape):
        sqrt_one_minus_alphas_cumprod = sqrt_one_minus_alphas_cumprod[..., None]
    sigma = sqrt_one_minus_alphas_cumprod.expand(timesteps.shape)

    # Compute SNR.
    snr = (alpha / sigma) ** 2
    return snr


def log_validation(
    vae,
    image_enc,
    net,
    scheduler,
    accelerator,
    width,
    height,
    decouple = False,
):
    logger.info("Running validation... ")

    ori_net = accelerator.unwrap_model(net)
    reference_unet = copy.deepcopy(ori_net.reference_unet)
    denoising_unet = copy.deepcopy(ori_net.denoising_unet)
    pose_guider = copy.deepcopy(ori_net.pose_guider)
    ref_guider = copy.deepcopy(ori_net.pose_guider)

    generator = torch.Generator().manual_seed(42)
    # cast unet dtype
    vae = vae.to(dtype=torch.float32)
    image_enc = image_enc.to(dtype=torch.float32)

    pipe = Pose2ImagePipeline(
        vae=vae,
        image_encoder=image_enc,
        reference_unet=reference_unet,
        reference_id_unet = None,
        denoising_unet=denoising_unet,
        pose_guider=pose_guider,
        ref_pose_guider=ref_guider,
        scheduler=scheduler
    )
    pipe = pipe.to(accelerator.device)

    # duo ref images and pose images
    ref_paths = [
        "data/validation/DanceEval_000",
        "data/validation/DanceEval_001",
        "data/validation/DanceEval_002",
        "data/validation/DanceEval_003",
        "data/validation/DanceEval_004",
        "data/validation/DanceEval_007",

    ]
    ref_image_idx = [
    [1,1,1,1],
    [1,1,1,1],
    [1,1,1,1],
    [1,1,1,1],
    [1,1,1,1],
    [1,1,1,1]
    ]

    tgt_image_idx = [
        [11,26,66,74],
        [20,75,83,135],
        [19,54,116,10],
        [15,103,223,84],
        [9,60,131,208],
        [42,73,102,143],
    ]

    pil_images = []

    def get_sorted_files(directory):
        """获取目录下按数字升序排序的文件列表"""
        return sorted(
            [f for f in os.listdir(directory) if f.endswith('.png') or f.endswith('.jpg')],
            key=lambda x: int(x.split('.')[0])
        )


    for path_idx, ref_base in enumerate(ref_paths):
        # 获取当前路径对应的索引列表
        ref_indices = ref_image_idx[path_idx]
        tgt_indices = tgt_image_idx[path_idx]
        
        # 跳过空索引列表
        if not ref_indices or not tgt_indices:
            continue
        
        # 构建完整路径
        split_dir = os.path.join(ref_base,"content", "images")
        alphapose_dir = os.path.join(ref_base,"content", "smooth_dwpose_body")
        dir_name = os.path.basename(os.path.normpath(ref_base))
        # 获取排序后的文件列表
        try:
            split_files = get_sorted_files(split_dir)
            alphapose_files = get_sorted_files(alphapose_dir)
        except FileNotFoundError as e:
            print(f"Directory not found: {e}")
            continue
        
        # 遍历索引对
        for ref_idx, tgt_idx in zip(ref_indices, tgt_indices):
            # 转换为0-based索引（假设输入是1-based）
            ref_idx_0 = ref_idx - 1
            tgt_idx_0 = tgt_idx - 1
            

            ref_image = Image.open(os.path.join(split_dir, split_files[ref_idx_0])).convert("RGB")
            
            # 读取参考alphapose图像
            ref_alphapose = Image.open(os.path.join(alphapose_dir, alphapose_files[ref_idx_0])).convert("RGB")
            
            # 读取目标alphapose图像（使用相同目录结构）
            tgt_alphapose = Image.open(os.path.join(alphapose_dir, alphapose_files[tgt_idx_0])).convert("RGB")
            


            image = pipe(
                ref_image = ref_image,
                # added
                ref_alphapose_img = ref_alphapose,
                tgt_alphapose_img = tgt_alphapose,
                width = width,
                height = height,
                num_inference_steps = 20,
                guidance_scale = 3.5,
                generator=generator,
                decouple = decouple
            ).images
            image = image[0, :, 0].permute(1, 2, 0).cpu().numpy()  # (3, 512, 512)
            res_image_pil = Image.fromarray((image * 255).astype(np.uint8))
            # Save ref_image, src_image and the generated_image
            w, h = res_image_pil.size
            canvas = Image.new("RGB", (w * 4, h), "white")
            ref_image_pil = ref_image.resize((w, h))
            ref_alphapose_pil = ref_alphapose.resize((w, h))
            tgt_alphapose_pil = tgt_alphapose.resize((w, h))
            canvas.paste(ref_image_pil, (0, 0))        # 参考图像
            canvas.paste(ref_alphapose_pil, (w, 0))     # 目标掩码
            canvas.paste(tgt_alphapose_pil, (w * 2, 0))   # 姿态图像
            canvas.paste(res_image_pil, (w * 3, 0))    # 生成图像

            pil_images.append({"name": f"{dir_name}_{str(ref_idx_0)}_{str(tgt_idx_0)}", "img": canvas})

    vae = vae.to(dtype=torch.float16)
    image_enc = image_enc.to(dtype=torch.float16)

    del pipe
    del reference_unet
    del denoising_unet
    del pose_guider
    del ref_guider
    torch.cuda.empty_cache()

    return pil_images


def main(cfg):
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.solver.gradient_accumulation_steps,
        mixed_precision=cfg.solver.mixed_precision,
        log_with="mlflow",
        project_dir="./mlruns",
        kwargs_handlers=[kwargs],
    )

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if cfg.seed is not None:
        seed_everything(cfg.seed)

    exp_name = f"layer_{cfg.exp_setting.valid_depth}_weight_{cfg.exp_setting.edge_score_weight}_switch_{cfg.data.specific_prob}".replace(" ", "_")
    save_dir = f"{cfg.output_dir}/{exp_name}"
    

    if accelerator.is_main_process and not os.path.exists(save_dir):
        os.makedirs(save_dir)
        config_path = os.path.join(save_dir, "config.yaml")  # 
        OmegaConf.save(config=cfg, f=config_path)  # 

    if cfg.weight_dtype == "fp16":
        weight_dtype = torch.float16
    elif cfg.weight_dtype == "fp32":
        weight_dtype = torch.float32
    else:
        raise ValueError(
            f"Do not support weight dtype: {cfg.weight_dtype} during training"
        )

    sched_kwargs = OmegaConf.to_container(cfg.noise_scheduler_kwargs)
    if cfg.enable_zero_snr:
        sched_kwargs.update(
            rescale_betas_zero_snr=True,
            timestep_spacing="trailing",
            prediction_type="v_prediction",
        )
    val_noise_scheduler = DDIMScheduler(**sched_kwargs)
    sched_kwargs.update({"beta_schedule": "scaled_linear"})
    train_noise_scheduler = DDIMScheduler(**sched_kwargs)
    vae = AutoencoderKL.from_pretrained(cfg.vae_model_path).to(
        "cuda", dtype=weight_dtype
    )

    reference_unet = UNet2DConditionModel.from_pretrained(
        cfg.base_model_path,
        subfolder="unet",
    ).to(device="cuda")
    denoising_unet = UNet3DConditionModel.from_pretrained_2d(
        cfg.base_model_path,
        "",
        subfolder="unet",
        unet_additional_kwargs={
            "use_motion_module": False,
            "unet_use_temporal_attention": False,
        },
    ).to(device="cuda")

    image_enc = CLIPVisionModelWithProjection.from_pretrained(
        cfg.image_encoder_path,
    ).to(dtype=weight_dtype, device="cuda")

    if cfg.pose_guider_pretrain:
        pose_guider = PoseGuider(
            conditioning_embedding_channels=320, block_out_channels=(16, 32, 96, 256)
        ).to(device="cuda")
        # load pretrained controlnet-openpose params for pose_guider
        controlnet_openpose_state_dict = torch.load(cfg.controlnet_openpose_path)
        state_dict_to_load = {}
        for k in controlnet_openpose_state_dict.keys():
            if k.startswith("controlnet_cond_embedding.") and k.find("conv_out") < 0:
                new_k = k.replace("controlnet_cond_embedding.", "")
                state_dict_to_load[new_k] = controlnet_openpose_state_dict[k]
        miss, _ = pose_guider.load_state_dict(state_dict_to_load, strict=False)
        logger.info(f"Missing key for pose guider: {len(miss)}")
    else:
        pose_guider = PoseGuider(
            conditioning_embedding_channels=320,
        ).to(device="cuda")  

    if cfg.ref_guider_pretrain:
        ref_guider = PoseGuider(
            conditioning_embedding_channels=320, block_out_channels=(16, 32, 96, 256)
        ).to(device="cuda")
        # load pretrained controlnet-openpose params for pose_guider
        controlnet_openpose_state_dict = torch.load(cfg.controlnet_openpose_path)
        state_dict_to_load = {}
        for k in controlnet_openpose_state_dict.keys():
            if k.startswith("controlnet_cond_embedding.") and k.find("conv_out") < 0:
                new_k = k.replace("controlnet_cond_embedding.", "")
                state_dict_to_load[new_k] = controlnet_openpose_state_dict[k]
        miss, _ = ref_guider.load_state_dict(state_dict_to_load, strict=False)
        logger.info(f"Missing key for pose guider: {len(miss)}")
    else:
        ref_guider = PoseGuider(
            conditioning_embedding_channels=320,
        ).to(device="cuda") 

    


    reference_control_writer = ReferenceAttentionControl(
        reference_unet,
        do_classifier_free_guidance=False,
        mode="write",
        fusion_blocks="full",
    )

    reference_control_reader = ReferenceAttentionControl(
        denoising_unet,
        do_classifier_free_guidance=False,
        mode="read",
        fusion_blocks="full",
        decouple= decouple,
        valid_depth = cfg.exp_setting.valid_depth
    )

    if cfg.use_pretrain_model:
        if cfg.exp_setting.use_our_weight:
            param_group = cfg.our_weights
        else:
            param_group = cfg.default_weights
        denoising_unet.load_state_dict(
            torch.load(
                param_group.denoising_unet_path,
                map_location="cpu",
            ),
            strict=False,
        )

        reference_unet.load_state_dict(
            torch.load(
                param_group.reference_unet_path,
                map_location="cpu",
            ),
            strict=False,
        )


        pose_guider.load_state_dict(
            torch.load(
                param_group.pose_guider_path,
                map_location="cpu",
            ),
            strict=False,
        )

        ref_guider.load_state_dict(
            torch.load(
                param_group.pose_guider_path,
                map_location="cpu",
            ),
            strict=False,
        )
        


    # Freeze
    vae.requires_grad_(False)
    image_enc.requires_grad_(False)
    denoising_unet.requires_grad_(True)
    reference_unet.requires_grad_(True)
    #  Some top layer parames of reference_unet don't need grad
    for name, param in reference_unet.named_parameters():
        if "up_blocks.3" in name:
            param.requires_grad_(False)
        else:
            param.requires_grad_(True)
            
    pose_guider.requires_grad_(True)
    ref_guider.requires_grad_(False)


    net = Net(
        reference_unet,
        denoising_unet,
        pose_guider,
        pose_guider,
        reference_control_writer,
        reference_control_reader,
    )

    if cfg.solver.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            reference_unet.enable_xformers_memory_efficient_attention()
            denoising_unet.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError(
                "xformers is not available. Make sure it is installed correctly"
            )

    if cfg.solver.gradient_checkpointing:
        reference_unet.enable_gradient_checkpointing()
        denoising_unet.enable_gradient_checkpointing()

    if cfg.solver.scale_lr:
        learning_rate = (
            cfg.solver.learning_rate
            * cfg.solver.gradient_accumulation_steps
            * cfg.data.train_bs
            * accelerator.num_processes
        )
    else:
        learning_rate = cfg.solver.learning_rate


    optimizer_cls = torch.optim.AdamW

    trainable_params = list(filter(lambda p: p.requires_grad, net.parameters()))
    optimizer = optimizer_cls(
        trainable_params,
        lr=learning_rate,
        betas=(cfg.solver.adam_beta1, cfg.solver.adam_beta2),
        weight_decay=cfg.solver.adam_weight_decay,
        eps=cfg.solver.adam_epsilon,
    )

    # Scheduler
    lr_scheduler = get_scheduler(
        cfg.solver.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=cfg.solver.lr_warmup_steps
        * cfg.solver.gradient_accumulation_steps,
        num_training_steps=cfg.solver.max_train_steps
        * cfg.solver.gradient_accumulation_steps,
    )

    train_dataset = HumanPoseDataset(
        img_size=(cfg.data.train_width, cfg.data.train_height),
        img_scale=(0.9, 1.0),
        data_meta_paths=cfg.data.meta_paths,
        sample_margin=cfg.data.sample_margin,
        switch_prob = cfg.data.specific_prob,
        data_meta_paths_specific = cfg.data.meta_paths_pecific
    )
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=cfg.data.train_bs, shuffle=True, num_workers=10,drop_last=True
    )

    # Prepare everything with our `accelerator`.
    (
        net,
        optimizer,
        train_dataloader,
        lr_scheduler,
    ) = accelerator.prepare(
        net,
        optimizer,
        train_dataloader,
        lr_scheduler,
    )

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / cfg.solver.gradient_accumulation_steps
    )
    # Afterwards we recalculate our number of training epochs
    num_train_epochs = math.ceil(
        cfg.solver.max_train_steps / num_update_steps_per_epoch
    )

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        run_time = datetime.now().strftime("%Y%m%d-%H%M")
        accelerator.init_trackers(
            cfg.exp_name,
            init_kwargs={"mlflow": {"run_name": run_time}},
        )
        mlflow.log_dict(OmegaConf.to_container(cfg), "config.yaml")

    # Train!
    total_batch_size = (
        cfg.data.train_bs
        * accelerator.num_processes
        * cfg.solver.gradient_accumulation_steps
    )

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {cfg.data.train_bs}")
    logger.info(
        f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}"
    )
    logger.info(
        f"  Gradient Accumulation steps = {cfg.solver.gradient_accumulation_steps}"
    )
    logger.info(f"  Total optimization steps = {cfg.solver.max_train_steps}")
    global_step = 0
    first_epoch = 0

    # Only show the progress bar once on each machine.
    progress_bar = tqdm(
        range(global_step, cfg.solver.max_train_steps),
        disable=not accelerator.is_local_main_process,
    )
    progress_bar.set_description("Steps")
    
    # add
    # 定义验证输出目录
    validation_output_dir = Path(save_dir) / "validation_outputs"
    validation_output_dir.mkdir(parents=True, exist_ok=True)

    log_dir = Path(save_dir) / "loss_log_outputs"
    log_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=log_dir)

    for epoch in range(first_epoch, num_train_epochs):
        train_loss = 0.0
        train_avg_edge_weights_score = 0.0
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(net):
                # Convert videos to latent space
                pixel_values = batch["img"].to(weight_dtype)
                mask_pair = batch["mask_pair"]
                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample()
                    latents = latents.unsqueeze(2)  # (b, c, 1, h, w)
                    latents = latents * 0.18215
                    ori_shape = mask_pair["ref_mask_list"].shape
                    mask_pair["ref_mask_list"] = vae.encode(mask_pair["ref_mask_list"].reshape(-1,ori_shape[-3],ori_shape[-2],ori_shape[-1]).to(latents.dtype)).latent_dist.sample()  * 0.18215
                    mask_pair["tgt_mask_list"] = vae.encode(mask_pair["tgt_mask_list"].reshape(-1,ori_shape[-3],ori_shape[-2],ori_shape[-1]).to(latents.dtype)).latent_dist.sample()  * 0.18215
                    new_shape = [ori_shape[0],ori_shape[1],latents.shape[1],int(ori_shape[3]/8),int(ori_shape[4]/8)]
                    mask_pair["ref_mask_list"] = mask_pair["ref_mask_list"].reshape(new_shape)
                    mask_pair["tgt_mask_list"] = mask_pair["tgt_mask_list"].reshape(new_shape)
                mask_pair
                noise = torch.randn_like(latents)
                if cfg.noise_offset > 0.0:
                    noise += cfg.noise_offset * torch.randn(
                        (noise.shape[0], noise.shape[1], 1, 1, 1),
                        device=noise.device,
                    )

                bsz = latents.shape[0]
                # Sample a random timestep for each video
                timesteps = torch.randint(
                    0,
                    train_noise_scheduler.num_train_timesteps,
                    (bsz,),
                    device=latents.device,
                )

                timesteps = timesteps.long()

                ref_alphapose = batch["ref_alphapose"].unsqueeze(2)  # (b, c, 1, h, w)
                tgt_alphapose = batch["tgt_alphapose"].unsqueeze(2)  # (b, c, 1, h, w)
                
                uncond_fwd = random.random() < cfg.uncond_ratio
                clip_image_list = []
                ref_image_list = []
                for batch_idx, (ref_img, clip_img) in enumerate(
                    zip(
                        batch["ref_img"],
                        batch["clip_images"],
                    )
                ):
                    if uncond_fwd:
                        clip_image_list.append(torch.zeros_like(clip_img))
                    else:
                        clip_image_list.append(clip_img)
                    ref_image_list.append(ref_img)

                with torch.no_grad():
                    ref_img = torch.stack(ref_image_list, dim=0).to(
                        dtype=vae.dtype, device=vae.device
                    )
                    ref_image_latents = vae.encode(
                        ref_img
                    ).latent_dist.sample()  # (bs, d, 64, 64)
                    ref_image_latents = ref_image_latents * 0.18215

                    clip_img = torch.stack(clip_image_list, dim=0).to(
                        dtype=image_enc.dtype, device=image_enc.device
                    )
                    clip_image_embeds = image_enc(
                        clip_img.to("cuda", dtype=weight_dtype)
                    ).image_embeds
                    image_prompt_embeds = clip_image_embeds.unsqueeze(1)  # (bs, 1, d)

                # add noise
                if cfg.exp_setting.use_pure_noise:
                    noisy_latents = noise
                    timesteps = torch.ones_like(timesteps,device = timesteps.device)*999
                    timesteps = timesteps.long()
                else:
                    noisy_latents = train_noise_scheduler.add_noise(
                        latents, noise, timesteps
                    )
                # Get the target for loss depending on the prediction type
                if train_noise_scheduler.prediction_type == "epsilon":
                    target = noise
                elif train_noise_scheduler.prediction_type == "v_prediction":
                    target = train_noise_scheduler.get_velocity(
                        latents, noise, timesteps
                    )
                else:
                    raise ValueError(
                        f"Unknown prediction type {train_noise_scheduler.prediction_type}"
                    )
                
                model_pred = net(
                    noisy_latents,
                    timesteps,
                    ref_image_latents,
                    image_prompt_embeds,
                    ref_alphapose,
                    tgt_alphapose,
                    uncond_fwd,
                    ############# new params ###############
                    mask_pair = mask_pair,
                    use_ref_skl = cfg.exp_setting.use_ref_skl,
                    save_dir = f"{cfg.output_dir}/{exp_name}/matching/use_our_weight_{cfg.exp_setting.use_our_weight}_use_ref_skl_{cfg.exp_setting.use_ref_skl}_use_pure_noise_{cfg.exp_setting.use_pure_noise}",
                    do_q_k_vis = cfg.exp_setting.do_q_k_vis,
                    do_bipartite_vis = cfg.exp_setting.do_bipartite_vis
                )

                

                if cfg.snr_gamma == 0:
                    loss = F.mse_loss(
                        model_pred.float(), target.float(), reduction="mean"
                    )
                else:
                    snr = compute_snr(train_noise_scheduler, timesteps)
                    if train_noise_scheduler.config.prediction_type == "v_prediction":
                        # Velocity objective requires that we add one to SNR values before we divide by them.
                        snr = snr + 1
                    mse_loss_weights = (
                        torch.stack(
                            [snr, cfg.snr_gamma * torch.ones_like(timesteps)], dim=1
                        ).min(dim=1)[0]
                        / snr
                    )
                    loss = F.mse_loss(
                        model_pred.float(), target.float(), reduction="none"
                    )
                    loss = (
                        loss.mean(dim=list(range(1, len(loss.shape))))
                        * mse_loss_weights
                    )
                    loss = loss.mean()

                
                edge_weights = reference_control_reader.global_buffer["matching_score"]
                edge_weights_all_layer = []
                for _,v in edge_weights.items():
                    edge_weights_all_layer.append(v)
                if len(edge_weights_all_layer)>0:
                    edge_weights_score = -torch.stack(edge_weights_all_layer).mean()
                else:
                    edge_weights_score = torch.tensor(0.0,device = loss.device)
                loss = loss + cfg.exp_setting.edge_score_weight *edge_weights_score



                # Gather the losses across all processes for logging (if we use distributed training).
                avg_loss = accelerator.gather(loss.repeat(cfg.data.train_bs)).mean()
                train_loss += avg_loss.item() / cfg.solver.gradient_accumulation_steps

                avg_edge_weights_score= accelerator.gather(edge_weights_score.repeat(cfg.data.train_bs)).mean()
                train_avg_edge_weights_score += avg_edge_weights_score.item() / cfg.solver.gradient_accumulation_steps

                # Backpropagate
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        trainable_params,
                        cfg.solver.max_grad_norm,
                    )
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                reference_control_reader.clear()
                reference_control_writer.clear()
                progress_bar.update(1)
                global_step += 1
                accelerator.log({"train_loss": train_loss}, step=global_step)
                accelerator.log({"edge_score": train_avg_edge_weights_score}, step=global_step)
                train_loss = 0.0
                train_avg_edge_weights_score = 0.0
                
                if global_step % cfg.checkpointing_steps == 0:
                    if accelerator.is_main_process:
                        save_path = os.path.join(save_dir, f"checkpoint-{global_step}")
                        delete_additional_ckpt(save_dir, 20)
                        accelerator.save_state(save_path)

                if (global_step % cfg.val.validation_steps == 0):
                    if accelerator.is_main_process:
                        sample_dicts = log_validation(
                            vae=vae,
                            image_enc=image_enc,
                            net=net,
                            scheduler=val_noise_scheduler,
                            accelerator=accelerator,
                            width=cfg.data.train_width,
                            height=cfg.data.train_height,
                            decouple=decouple
                        )

                        for sample_id, sample_dict in enumerate(sample_dicts):
                            sample_name = sample_dict["name"]
                            img = sample_dict["img"]
                            # add
                            out_file = validation_output_dir / f"{global_step:06d}-{sample_name}.jpg"
                            img.save(out_file)
                            mlflow.log_artifact(out_file)

            logs = {
                "step_loss": loss.detach().item(),
                "lr": lr_scheduler.get_last_lr()[0],
            }
            progress_bar.set_postfix(**logs)
            if -avg_edge_weights_score > 0:
                writer.add_scalar('Loss/train', logs['step_loss'], global_step=global_step)
                writer.add_scalar('Loss/edge_weights_score', -avg_edge_weights_score, global_step=global_step)
            else:
                writer.add_scalar('Loss/train_uc', logs['step_loss'], global_step=global_step)
            

            if global_step >= cfg.solver.max_train_steps:
                break

        # save model after each epoch
            if (
                global_step + 1
            ) % cfg.save_model_step == 0 and accelerator.is_main_process:
                unwrap_net = accelerator.unwrap_model(net)
                save_checkpoint(
                    unwrap_net.reference_unet,
                    save_dir,
                    "reference_unet",
                    global_step,
                    total_limit=None,
                )
                save_checkpoint(
                    unwrap_net.denoising_unet,
                    save_dir,
                    "denoising_unet",
                    global_step,
                    total_limit=None,
                )
                save_checkpoint(
                    unwrap_net.pose_guider,
                    save_dir,
                    "pose_guider",
                    global_step,
                    total_limit=None,
                )
                save_checkpoint(
                    unwrap_net.ref_guider,
                    save_dir,
                    "ref_guider",
                    global_step,
                    total_limit=None,
                )

    # Create the pipeline using the trained modules and save it.
    accelerator.wait_for_everyone()
    accelerator.end_training()


def save_checkpoint(model, save_dir, prefix, ckpt_num, total_limit=None):
    save_path = osp.join(save_dir, f"{prefix}-{ckpt_num}.pth")

    if total_limit is not None:
        checkpoints = os.listdir(save_dir)
        checkpoints = [d for d in checkpoints if d.startswith(prefix)]
        checkpoints = sorted(
            checkpoints, key=lambda x: int(x.split("-")[1].split(".")[0])
        )

        if len(checkpoints) >= total_limit:
            num_to_remove = len(checkpoints) - total_limit + 1
            removing_checkpoints = checkpoints[0:num_to_remove]
            logger.info(
                f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
            )
            logger.info(f"removing checkpoints: {', '.join(removing_checkpoints)}")

            for removing_checkpoint in removing_checkpoints:
                removing_checkpoint = os.path.join(save_dir, removing_checkpoint)
                os.remove(removing_checkpoint)

    state_dict = model.state_dict()
    torch.save(state_dict, save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    default_config = Path(__file__).resolve().parent / "configs" / "stage1_with_IMG.yaml"
    parser.add_argument("--config", type=str, default=str(default_config))
    parser.add_argument('--layer', nargs='+', type=int, default=None)
    parser.add_argument("--weight", type=float, default=None)
    parser.add_argument("--switch", type=float, default=None)
    args = parser.parse_args()

    if args.config[-5:] == ".yaml":
        config = OmegaConf.load(args.config)
    elif args.config[-3:] == ".py":
        config = import_filename(args.config).cfg
    else:
        raise ValueError("Do not support this format config file")
    if args.layer is not None:
        config.exp_setting.valid_depth = args.layer
    if args.weight is not None:
        config.exp_setting.edge_score_weight = args.weight
    if args.switch is not None:
        config.data.specific_prob = args.switch
    main(config)
