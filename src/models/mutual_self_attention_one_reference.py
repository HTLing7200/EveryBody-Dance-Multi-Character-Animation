# Adapted from https://github.com/magic-research/magic-animate/blob/main/magicanimate/models/mutual_self_attention.py
import os
from typing import Any, Dict, Optional

import cv2
import torch
from einops import rearrange

from src.models.attention import TemporalBasicTransformerBlock

import numpy as np
from skimage.transform import resize

from .attention import BasicTransformerBlock
# from src.utils.util import visualize_tensor
import numpy as np
from PIL import Image
import time

import torch.nn.functional as F

def torch_dfs(model: torch.nn.Module):
    result = [model]
    for child in model.children():
        result += torch_dfs(child)
    return result

def visualize_tensor(q, save_path,file_name="",names=None):
    """
    使用JET配色可视化并保存形状为[4, 9216, 320]的张量
    
    参数:
    q: torch.Tensor - 输入张量，形状为[4, 9216, 320]
    save_path: str  - 保存根目录路径
    """
    # 确定空间尺寸
    h = w = int(np.sqrt(q.shape[1]))
    assert h * w == q.shape[1], "Invalid spatial dimensions"
    
    # 创建子目录
    modes = ['max', 'mean', 'sum']
    for mode in modes:
        os.makedirs(os.path.join(save_path, mode), exist_ok=True)
    
    # 重塑张量并处理每个样本
    q_reshaped = q.view(q.size(0), h, w, q.size(-1))  # [4, h, w, c]
    
    for batch_idx in range(q.size(0)):
        sample = q_reshaped[batch_idx].detach()  # [h, w, c]
        
        # 计算三种规约
        mean_map = sample.mean(dim=-1).cpu().numpy()
        max_map = sample.max(dim=-1)[0].cpu().numpy()
        sum_map = sample.sum(dim=-1).cpu().numpy()
        
        # 处理每个规约模式
        for mode, data in zip(modes, [mean_map, max_map, sum_map]):
            # 归一化到[0, 1]
            data_min, data_max = data.min(), data.max()
            if data_max - data_min > 1e-6:
                normalized = (data - data_min) / (data_max - data_min)
            else:
                normalized = np.zeros_like(data)
            
            # 转换为8位图像并应用JET配色
            normalized_uint8 = (normalized * 255).astype(np.uint8)
            colored = cv2.applyColorMap(normalized_uint8, cv2.COLORMAP_JET)
            
            # 保存图像
            if file_name == "":
                file_name_ = f'batch_{batch_idx}.png'
            else:
                file_name_ = file_name
            if names is not None:
                file_name_ = f"{names[batch_idx]}.png"
            save_dir_tmp = os.path.join(save_path, mode)
            # os.makedirs(save_dir_tmp, exist_ok=True)
            cv2.imwrite(
                os.path.join(save_dir_tmp, file_name_),
                colored
            )


def attn_map_visualize(attn_map, save_dir="", file_name= "",split = True,mask = None):
    """
    可视化注意力图，输入形状为 [batch, h*w, 2*h*w]，支持多批次和双注意力分支的可视化
    
    Args:
        attn_map: 输入的注意力图（支持Tensor或Numpy数组）
        save_dir: 图像保存路径（默认为当前路径）
    """
    def save_res(heatmap,save_dir,file_name,aggr_policy):
        heatmap = aggregated.reshape(h, w)
                
        # 归一化处理（防止除零）
        normalized = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8) * 255
        normalized = normalized.astype(np.uint8)
        
        # 生成彩色热力图（JET颜色映射）
        colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
        
        save_dir_tmp = os.path.join(save_dir,aggr_policy)
        os.makedirs(save_dir_tmp, exist_ok=True)
        cv2.imwrite(
            os.path.join(save_dir_tmp,file_name), 
            colored
            )
        
    os.makedirs(save_dir, exist_ok=True)
    
    # 转换数据格式
    if isinstance(attn_map, torch.Tensor):
        attn_map = attn_map.detach().cpu().numpy()
    
    batch_size, hw, two_hw = attn_map.shape
    if split:
        assert two_hw == 2 * hw, "第三维度应为2*h*w"
    h = int(np.sqrt(hw))
    w = h
    
    aggr_policys = ["max","mean","sum"]
    # aggr_policys = ["max"]
    if mask!=None:
        batch_size_mask = mask.shape[0]
        assert batch_size_mask == batch_size
    for batch_idx in range(batch_size):
        # 分离双分支注意力（如空间注意力与通道注意力）
        if split:
            part1 = attn_map[batch_idx, :, :hw]    # 形状 (h*w, h*w)
            part2 = attn_map[batch_idx, :, hw:]    # 形状 (h*w, h*w)
            parts = [part1, part2]
        else:
            part = attn_map[batch_idx, :, :]
            parts = [part]
        
        # 可视化策略（每个分支采用不同策略）
        for part_id, part in enumerate(parts):
            # 聚合策略：取每个空间位置的最大响应
            if mask!=None:
                m = mask[batch_idx]
            else:
                m = np.ones_like(part[0])
            for aggr_policy in aggr_policys:
                if aggr_policy == "max":
                    aggregated = part.max(axis=0)  # 沿查询维度聚合
                elif aggr_policy == "mean":
                    aggregated = part.mean(axis=0)  # 沿查询维度聚合
                elif aggr_policy == "sum":
                    aggregated = part.sum(axis=0)  # 沿查询维度聚合

                # mask_aggregated = np.zeros_like(aggregated)
                # for point_idx in range(aggregated.shape[0]):
                #     mask_aggregated[point_idx] = m[point_idx]* aggregated[point_idx]
                # for point_idx in range(aggregated.shape[0]):
                #     mask_aggregated[point_idx] = m[point_idx]* aggregated[point_idx]


                # 转换为二维热力图
                heatmap = aggregated.reshape(h, w)
                if file_name=="":
                    filename = f"batch{batch_idx}_part{part_id}.png"
                else:
                    filename = f"{file_name}_part{part_id}.png"
                save_res(heatmap,save_dir,filename,aggr_policy)
                return heatmap.sum()
                # heatmap_mask = mask_aggregated.reshape(h, w)
                # if file_name=="":
                #     filename = f"batch{batch_idx}_part{part_id}_mask.png"
                # else:
                #     filename = f"{file_name}_part{part_id}_mask.png"
                # save_res(heatmap_mask,save_dir,filename,aggr_policy)
                # 保存结果
                


                # # 转换为二维热力图
                # heatmap = aggregated.reshape(h, w)
                
                # # 归一化处理（防止除零）
                # normalized = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8) * 255
                # normalized = normalized.astype(np.uint8)
                
                # # 生成彩色热力图（JET颜色映射）
                # colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
                
                # # 保存结果
                # if file_name=="":
                #     filename = f"batch{batch_idx}_part{part_id}.png"
                # else:
                #     filename = f"{file_name}_part{part_id}.png"
                # save_dir_tmp = os.path.join(save_dir,aggr_policy)
                # os.makedirs(save_dir_tmp, exist_ok=True)
                # cv2.imwrite(
                #     os.path.join(save_dir_tmp,filename), 
                #     colored
                #     )
                


                



class ReferenceAttentionControl:
    def __init__(
        self,
        unet,
        mode="write",
        do_classifier_free_guidance=False,
        attention_auto_machine_weight=float("inf"),
        gn_auto_machine_weight=1.0,
        style_fidelity=1.0,
        reference_attn=True,
        reference_adain=False,
        fusion_blocks="midup",
        decouple = False,
        batch_size=1,
        **kwargs,
    ) -> None:
        # 10. Modify self attention and group norm
        self.unet = unet
        assert mode in ["read", "write"]
        assert fusion_blocks in ["midup", "full"]
        self.reference_attn = reference_attn
        self.reference_adain = reference_adain
        self.fusion_blocks = fusion_blocks
        self.decouple = decouple
        self.mode = mode
        if self.mode == "read":
            if "valid_depth" in kwargs.keys():
                valid_depth = kwargs["valid_depth"]
            else:
                valid_depth = []
            self.global_buffer = {
                "occupied_modules":[],
                # "valid_depth":[1,2,15,16]
                "valid_depth":valid_depth,
                "matching_score":{}
            }
        self.register_reference_hooks(
            mode,
            do_classifier_free_guidance,
            attention_auto_machine_weight,
            gn_auto_machine_weight,
            style_fidelity,
            reference_attn,
            reference_adain,
            fusion_blocks,
            batch_size=batch_size,
        )


    def register_reference_hooks(
        self,
        mode,
        do_classifier_free_guidance,
        attention_auto_machine_weight,
        gn_auto_machine_weight,
        style_fidelity,
        reference_attn,
        reference_adain,
        dtype=torch.float16,
        batch_size=1,
        num_images_per_prompt=1,
        device=torch.device("cpu"),
        fusion_blocks="midup",
    ):
        MODE = mode
        do_classifier_free_guidance = do_classifier_free_guidance
        attention_auto_machine_weight = attention_auto_machine_weight
        gn_auto_machine_weight = gn_auto_machine_weight
        style_fidelity = style_fidelity
        reference_attn = reference_attn
        reference_adain = reference_adain
        fusion_blocks = fusion_blocks
        num_images_per_prompt = num_images_per_prompt
        dtype = dtype
        if do_classifier_free_guidance:
            uc_mask = (
                torch.Tensor(
                    [1] * batch_size * num_images_per_prompt * 16
                    + [0] * batch_size * num_images_per_prompt * 16
                )
                .to(device)
                .bool()
            )
        else:
            uc_mask = (
                torch.Tensor([0] * batch_size * num_images_per_prompt * 2)
                .to(device)
                .bool()
            )

        def hacked_basic_transformer_inner_forward(
            self,
            hidden_states: torch.FloatTensor,
            attention_mask: Optional[torch.FloatTensor] = None,
            encoder_hidden_states: Optional[torch.FloatTensor] = None,
            encoder_attention_mask: Optional[torch.FloatTensor] = None,
            timestep: Optional[torch.LongTensor] = None,
            cross_attention_kwargs: Dict[str, Any] = None,
            class_labels: Optional[torch.LongTensor] = None,
            video_length=None,
            self_attention_additional_feats=None,
            mode=None,
            **kwargs
        ):
            
            def downsample_mask_tensor(mask_tensor, h, w, h1, w1):
                """
                下采样布尔型 mask 张量
                :param mask_tensor: 输入张量 [b, max_cnt, hw], dtype=torch.bool
                :param h: 原高度
                :param w: 原宽度
                :param h1: 目标高度
                :param w1: 目标宽度
                :return: 下采样后的张量 [b, max_cnt, h1w1], dtype=torch.bool
                """
                # 转换为浮点型（插值需要）
                mask_float = mask_tensor.float()
                
                # 合并批次和 max_cnt 维度 -> [b*max_cnt, hw]
                b, max_cnt, _ = mask_float.shape
                merged = mask_float.view(-1, h * w)
                
                # 重塑为 4D 张量 [b*max_cnt, 1, h, w]
                spatial = merged.view(-1, 1, h, w)
                
                # 下采样到 [h1, w1]
                downsampled = F.interpolate(
                    spatial, 
                    size=(h1, w1), 
                    mode='nearest',     # 最近邻插值保留硬边界
                )
                
                # 展平并恢复原始形状 [b, max_cnt, h1w1]
                h1w1 = h1 * w1
                result = downsampled.view(b, max_cnt, h1w1)
                
                # 阈值化为布尔型
                return result > 0.5
            
            def get_bipartite_edge_weight_fast(attn_module, query, key, mask_pairs, save_dir="", do_vis=False,names=None):
                start_time = time.perf_counter()  # 开始计时（高精度）
    
    
                b, h1w1, c1 = query.shape
                # flatten masks: [b, max_cnt, h*w]
                tgt_masks = mask_pairs["tgt_mask_list"]  # [b, max_cnt, c, h, w]
                ref_masks = mask_pairs["ref_mask_list"]  # same dims
                valid = mask_pairs["valid"]            # [b, max_cnt]
                max_cnt = tgt_masks.size(1)

                # helper: convert masks to binary flattened [b, max_cnt, hw]
                def bin_flat(masks):
                    # masks: [b, max_cnt, c, h, w] -> avg over channel
                    ch_avg = masks.mean(dim=2)  # [b, max_cnt, h, w]
                    spatial_mean = ch_avg.view(b, max_cnt, -1).mean(dim=2, keepdim=True)
                    bin_mask = (ch_avg.view(b, max_cnt, -1) > spatial_mean).float()  # [b, max_cnt, hw]
                    return bin_mask

                tgt_bin = bin_flat(tgt_masks)  # [b, max_cnt, hw]
                ref_bin = bin_flat(ref_masks)  # [b, max_cnt, hw]

                ########## Multi-Scale Matching ##########
                hw = tgt_bin.shape[-1]
                if hw!=h1w1:
                    h = w = int(hw**0.5)
                    h1 = w1 = int(h1w1**0.5)
                    tgt_bin = downsample_mask_tensor(tgt_bin, h, w, h1, w1)
                    ref_bin = downsample_mask_tensor(ref_bin, h, w, h1, w1)
                ########## Multi-Scale Matching ##########

                # compute "whole" ref mask per batch via logical OR over valid masks
                ref_whole = (ref_bin.bool() & valid.unsqueeze(-1)).any(dim=1).float()  # [b, hw]
                tgt_whole = (tgt_bin.bool() & valid.unsqueeze(-1)).any(dim=1).float()
                # prepare list of all valid combinations indices
                # we flatten batch and cnt dims to feed attn in one go
                idx_batch, idx_cnt = torch.nonzero(valid, as_tuple=True)
                N = idx_batch.numel()
                if N == 0:
                    return torch.empty(0, device=query.device)

                # gather corresponding masks
                tgt_sel = tgt_bin[idx_batch, idx_cnt]     # [N, hw]
                ref_sel = ref_bin[idx_batch, idx_cnt]     # [N, hw]
                ref_whole_sel = ref_whole[idx_batch]      # [N, hw]
                # gather corresponding queries and keys
                # query: [b, hw, c1] -> [N, hw, c1]
                q_sel = query[idx_batch]                  # [N, hw, c1]
                k_sel = key[idx_batch]                    # [N, hw, c1]

                # mask query: broadcast tgt_sel [N, hw, 1]
                masked_q = q_sel * tgt_sel.unsqueeze(-1)
                masked_k = k_sel * ref_sel.unsqueeze(-1)
                masked_k_all = k_sel* ref_whole_sel.unsqueeze(-1)
                # compute attention scores once for all N
                attn_scores = attn_module.get_attention_scores(masked_q, k_sel)  # [N, hw, hw]

                # compute weighted sums
                # elementwise multiply attn_scores by mask for each head (colwise)
                # sum over all entries: sum(attn_scores * ref_sel)
                masked_sum = (attn_scores * ref_sel.unsqueeze(1)).sum(dim=(1,2))
                total_sum = (attn_scores * ref_whole_sel.unsqueeze(1)).sum(dim=(1,2)) + 1e-8
                edge_weights = masked_sum / total_sum

                # optional visualization per valid pair
                if do_vis:
                    for idx in range(N):
                        batch, cnt = idx_batch[idx].item(), idx_cnt[idx].item()
                        attn = attn_scores[idx].unsqueeze(0)  # [1, hw, hw]
                        m_ref = ref_sel[idx]
                        m_whole = ref_whole_sel[idx]
                        # adapt existing visualization calls
                        name = None if names is None else names[batch]
                        _ = attn_map_visualize(attn_map=attn, save_dir=save_dir,
                                            file_name=f"batch{batch}_identity{cnt}_{name}", split=False)
                        masked = attn * m_ref.unsqueeze(0).unsqueeze(0)
                        _ = attn_map_visualize(attn_map=masked, save_dir=save_dir,
                                            file_name=f"mask_batch{batch}_identity{cnt}_{name}", split=False)
                        whole_masked = attn * m_whole.unsqueeze(0).unsqueeze(0)
                        _ = attn_map_visualize(attn_map=whole_masked, save_dir=save_dir,
                                            file_name=f"mask_whole_batch{batch}_identity{cnt}_{name}", split=False)
                        visualize_tensor(masked_q[idx].unsqueeze(0), save_dir+"/mask_q",
                                        file_name=f"batch{batch}_identity{cnt}.png")
                        visualize_tensor(masked_k[idx].unsqueeze(0), save_dir+"/mask_k",
                                        file_name=f"batch{batch}_identity{cnt}_{name}.png")
                        visualize_tensor(masked_k_all[idx].unsqueeze(0), save_dir+"/mask_k_all",
                                        file_name=f"batch{batch}_identity{cnt}_{name}.png")
                end_time = time.perf_counter()  # 结束计时
                # print(f"函数运行耗时（快速版）: {end_time - start_time:.4f} 秒")
                return torch.mean(edge_weights)
            
            def get_bipartite_edge_weight(attn_module, query, key, mask_pairs,save_dir="",do_vis = False):
                def get_mask_binary(mask):
                    channel_avg = torch.mean(mask, dim=0)  # [h, w]   
                    # 计算空间位置的平均值
                    spatial_avg = torch.mean(channel_avg)
                    # 生成二值化mask
                    binary_mask = (channel_avg > spatial_avg).float()  # [h, w]
                    # 将二维mask展平为1D
                    flat_mask = binary_mask.view(-1)  # [hw]
                    return flat_mask
                

                start_time = time.perf_counter()  # 开始计时（高精度）


                #计算方法：有效区域响应分数 / 总响应分数
                b, hw, c1 = query.shape
                h = w = int(hw**0.5)
                max_cnt = mask_pairs["tgt_mask_list"].shape[1]
                
                tgt_masks = mask_pairs["tgt_mask_list"]  # [b, max_cnt, c, h, w]
                ref_masks = mask_pairs["ref_mask_list"]
                valid = mask_pairs["valid"]              # [b, max_cnt]
                

                # 预处理mask的二值化过程
                edge_weights = []
                for batch in range(b):
                    flat_mask_ref_whole = torch.zeros_like(ref_masks[batch,0, 0].view(-1), dtype=torch.bool)
                    for cnt in range(max_cnt):
                        if valid[batch, cnt]:
                            # 获取二值化的当前掩码
                            current_mask = get_mask_binary(ref_masks[batch, cnt]).bool()
                            # 使用逻辑或合并到并集中
                            flat_mask_ref_whole |= current_mask
                    flat_mask_ref_whole = flat_mask_ref_whole.float()
                    for cnt in range(max_cnt):
                        flat_mask_tgt = get_mask_binary(tgt_masks[batch, cnt]) # [hw]
                        flat_mask_ref = get_mask_binary(ref_masks[batch, cnt]) # [hw]
                        
                        # 应用mask到query
                        masked_q = torch.zeros_like(query[batch])  # [hw, c1]
                        for i in range(hw):
                            masked_q[i] = query[batch, i] * flat_mask_tgt[i]

                        # 计算注意力分数
                        if valid[batch, cnt]:
                            # 获取当前mask对应的注意力分数
                            attn_scores = attn_module.get_attention_scores(
                                masked_q.unsqueeze(0),  # 添加batch维度
                                key[batch].unsqueeze(0)  # 保持与query相同的batch维度
                            )[0]  # [hw, hw]
                            masked_attn_scores = torch.zeros_like(attn_scores)
                            masked_attn_scores_all_node = torch.zeros_like(attn_scores)


                            for i in range(hw):
                                masked_attn_scores[:,i] = flat_mask_ref[i] * attn_scores[:,i]
                            for i in range(hw):
                                masked_attn_scores_all_node[:,i] = flat_mask_ref_whole[i] * attn_scores[:,i]
                            if save_dir == "":
                                save_dir = "outputs/matching"
                            if do_vis:
                                atten_score_whole = attn_map_visualize(attn_map=attn_scores.unsqueeze(dim=0),
                                                save_dir=save_dir,
                                                file_name=f"batch{batch}_identity{cnt}",split=False)
                                atten_score_mask = attn_map_visualize(attn_map=masked_attn_scores.unsqueeze(dim=0),
                                                save_dir=save_dir,
                                                file_name=f"mask_batch{batch}_identity{cnt}",split=False)
                                atten_score_mask_all_node = attn_map_visualize(attn_map=masked_attn_scores_all_node.unsqueeze(dim=0),
                                                save_dir=save_dir,
                                                file_name=f"mask_whole_batch{batch}_identity{cnt}",split=False)
                                visualize_tensor(masked_q.unsqueeze(0), save_dir+"/mask_q",file_name=f"batch{batch}_identity{cnt}.png")
                            
                            atten_score_mask_wo_vis = masked_attn_scores.sum()
                            atten_score_mask_all_node_wo_vis = masked_attn_scores_all_node.sum()
                            
                            edge_weight = atten_score_mask_wo_vis/(atten_score_mask_all_node_wo_vis+1e-8)
                            
                            # print(atten_score_mask_wo_vis/atten_score_mask_all_node_wo_vis)
                            edge_weights.append(edge_weight)
                edge_weights = torch.stack(edge_weights)
                end_time = time.perf_counter()  # 结束计时
                # print(f"函数运行耗时（标准版）: {end_time - start_time:.4f} 秒")
                return edge_weights

            def get_bipartite_edge_vis(attn_module, query, key, mask_pairs, save_dir=""):
                # query ： tgt
                # key ：[tgt,ref]
                # 获取输入维度参数
                b, hw, c1 = query.shape
                h = w = int(hw**0.5)
                max_cnt = mask_pairs["tgt_mask_list"].shape[1]
                
                tgt_masks = mask_pairs["tgt_mask_list"]  # [b, max_cnt, c, h, w]
                valid = mask_pairs["valid"]              # [b, max_cnt]
                
                edge_weights = torch.zeros(b, max_cnt, hw, hw, device=query.device)

                # 预处理mask的二值化过程
                for batch in range(b):
                    for cnt in range(max_cnt):
                        # 沿通道维度计算均值
                        channel_avg = torch.mean(tgt_masks[batch, cnt], dim=0)  # [h, w]
                        
                        # 计算空间位置的平均值
                        spatial_avg = torch.mean(channel_avg)
                        
                        # 生成二值化mask
                        binary_mask = (channel_avg > spatial_avg).float()  # [h, w]
                        
                        # 将二维mask展平为1D
                        flat_mask = binary_mask.view(-1)  # [hw]

                        # 应用mask到query
                        masked_q = torch.zeros_like(query[batch])  # [hw, c1]
                        for i in range(hw):
                            masked_q[i] = query[batch, i] * flat_mask[i]

                        # 计算注意力分数
                        if valid[batch, cnt]:
                            # 获取当前mask对应的注意力分数
                            attn_scores = attn_module.get_attention_scores(
                                masked_q.unsqueeze(0),  # 添加batch维度
                                key[batch].unsqueeze(0)  # 保持与query相同的batch维度
                            )  # [1, hw, hw]
                            if save_dir == "":
                                save_dir = "outputs/matching"
                            attn_map_visualize(attn_map=attn_scores,
                                               save_dir=save_dir,
                                               file_name=f"batch{batch}_identity{cnt}",split=False)
                            visualize_tensor(
                            masked_q.unsqueeze(0), save_dir+"/mask_q",file_name=f"batch{batch}_identity{cnt}.png"
                            )
                            

                return edge_weights
            
            if self.use_ada_layer_norm:  # False
                norm_hidden_states = self.norm1(hidden_states, timestep)
            elif self.use_ada_layer_norm_zero:
                (
                    norm_hidden_states,
                    gate_msa,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                ) = self.norm1(
                    hidden_states,
                    timestep,
                    class_labels,
                    hidden_dtype=hidden_states.dtype,
                )
            else:
                norm_hidden_states = self.norm1(hidden_states)

            # 1. Self-Attention
            # self.only_cross_attention = False
            cross_attention_kwargs = (
                cross_attention_kwargs if cross_attention_kwargs is not None else {}
            )
            if self.only_cross_attention:
                attn_output = self.attn1(
                    norm_hidden_states,
                    encoder_hidden_states=encoder_hidden_states
                    if self.only_cross_attention
                    else None,
                    attention_mask=attention_mask,
                    **cross_attention_kwargs,
                )
            else:
                if MODE == "write":
                    self.bank.append(norm_hidden_states.clone())
                    attn_output = self.attn1(
                        norm_hidden_states,
                        encoder_hidden_states=encoder_hidden_states
                        if self.only_cross_attention
                        else None,
                        attention_mask=attention_mask,
                        **cross_attention_kwargs,
                    )
                if MODE == "read":

                    valid_for_bipartite_matching = self.global_buffer["valid_depth"]
                    if self.name not in self.global_buffer["occupied_modules"]:
                        self.global_buffer["occupied_modules"].append(self.name)
                    now_depth = self.global_buffer["occupied_modules"].index(self.name) + 1
                    self.do_bipartite_matching = (now_depth in valid_for_bipartite_matching)
                    # if self.do_bipartite_matching:
                    #     print("do matching",now_depth)
                    bank_fea = [
                        rearrange(
                            d.unsqueeze(1).repeat(1, video_length, 1, 1),
                            "b t l c -> (b t) l c",
                        )
                        for d in self.bank
                    ]
                    if not self.decouple:
                        modify_norm_hidden_states = torch.cat(
                            [norm_hidden_states] + bank_fea, dim=1
                        )
                        if self.do_bipartite_matching and len(bank_fea)>0:
                            q = self.attn1.to_q(norm_hidden_states)
                            k= self.attn1.to_k(torch.cat(bank_fea, dim=1))
                            attn_score = self.attn1.get_attention_scores(q,k)  
                            if "do_bipartite_vis" not in kwargs:
                                1+1
                            elif kwargs["do_bipartite_vis"]:
                                # get_bipartite_edge_weight(attn_module, query, key, mask_pairs,save_dir="")
                                # edge_weight_mean = get_bipartite_edge_weight(self.attn1,q,k,kwargs["mask_pair"],kwargs["save_dir"]+f"/depth_{now_depth}/bipartite",do_vis=False)
                                # self.global_buffer["matching_score"][f"depth_{now_depth}"] = edge_weight_mean
                                names = kwargs["names"] if "names" in kwargs.keys() else None
                                edge_weight_mean_fast = get_bipartite_edge_weight_fast(self.attn1,q,k,kwargs["mask_pair"],kwargs["save_dir"]+f"/depth_{now_depth}/bipartite_fast_1",names=names)
                                self.global_buffer["matching_score"][f"depth_{now_depth}_fast"] = edge_weight_mean_fast
                            if "do_q_k_vis" not in kwargs:
                                1+1
                            elif kwargs["do_q_k_vis"]:
                                visualize_tensor(k,kwargs["save_dir"]+f"/depth_{now_depth}/k",names=names)
                                visualize_tensor(q,kwargs["save_dir"]+f"/depth_{now_depth}/q",names=names)
                                # attn_map_visualize(attn_score,kwargs["save_dir"]+f"/depth_{now_depth}/whole",split=False)
                                # print(attn_score.shape)
                            # if now_depth == valid_for_bipartite_matching[-1]:
                            #     print("finish")
                        hidden_states_uc = (
                            self.attn1(
                                norm_hidden_states,
                                encoder_hidden_states=modify_norm_hidden_states,
                                attention_mask=attention_mask
                            )
                            + hidden_states)
                    else:
                        if len(bank_fea)>0:
                            # print(len(bank_fea),"reader")
                            modify_norm_hidden_states = torch.cat(
                                [norm_hidden_states] + [bank_fea[-1]], dim=1
                            )
                            extra_modify_norm_hidden_states = torch.cat(
                                [norm_hidden_states] + [bank_fea[0]], dim=1
                            )
                        else:
                            modify_norm_hidden_states = torch.cat(
                                [norm_hidden_states] + bank_fea, dim=1
                            )
                            extra_modify_norm_hidden_states = torch.cat(
                                [norm_hidden_states] + bank_fea, dim=1
                            )
                        hidden_states_uc = (
                            self.attn1(
                                norm_hidden_states,
                                encoder_hidden_states=modify_norm_hidden_states,
                                attention_mask=attention_mask,
                                extra_encoder_hidden_states = extra_modify_norm_hidden_states
                            )
                            + hidden_states
                        )
                    if do_classifier_free_guidance:
                        hidden_states_c = hidden_states_uc.clone()
                        _uc_mask = uc_mask.clone()
                        if hidden_states.shape[0] != _uc_mask.shape[0]:
                            _uc_mask = (
                                torch.Tensor(
                                    [1] * (hidden_states.shape[0] // 2)
                                    + [0] * (hidden_states.shape[0] // 2)
                                )
                                .to(device)
                                .bool()
                            )
                        hidden_states_c[_uc_mask] = (
                            self.attn1(
                                norm_hidden_states[_uc_mask],
                                encoder_hidden_states=norm_hidden_states[_uc_mask],
                                attention_mask=attention_mask,
                            )
                            + hidden_states[_uc_mask]
                        )
                        hidden_states = hidden_states_c.clone()
                    else:
                        hidden_states = hidden_states_uc

                    # self.bank.clear()
                    if self.attn2 is not None:
                        # Cross-Attention
                        norm_hidden_states = (
                            self.norm2(hidden_states, timestep)
                            if self.use_ada_layer_norm
                            else self.norm2(hidden_states)
                        )
                        hidden_states = (
                            self.attn2(
                                norm_hidden_states,
                                encoder_hidden_states=encoder_hidden_states,
                                attention_mask=attention_mask,
                            )
                            + hidden_states
                        )

                    # Feed-forward
                    hidden_states = self.ff(self.norm3(hidden_states)) + hidden_states

                    # Temporal-Attention
                    if self.unet_use_temporal_attention:
                        d = hidden_states.shape[1]
                        hidden_states = rearrange(
                            hidden_states, "(b f) d c -> (b d) f c", f=video_length
                        )
                        norm_hidden_states = (
                            self.norm_temp(hidden_states, timestep)
                            if self.use_ada_layer_norm
                            else self.norm_temp(hidden_states)
                        )
                        hidden_states = (
                            self.attn_temp(norm_hidden_states) + hidden_states
                        )
                        hidden_states = rearrange(
                            hidden_states, "(b d) f c -> (b f) d c", d=d
                        )

                    return hidden_states

            if self.use_ada_layer_norm_zero:
                attn_output = gate_msa.unsqueeze(1) * attn_output
            hidden_states = attn_output + hidden_states

            if self.attn2 is not None:
                norm_hidden_states = (
                    self.norm2(hidden_states, timestep)
                    if self.use_ada_layer_norm
                    else self.norm2(hidden_states)
                )

                # 2. Cross-Attention
                attn_output = self.attn2(
                    norm_hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=encoder_attention_mask,
                    **cross_attention_kwargs,
                )
                hidden_states = attn_output + hidden_states

            # 3. Feed-forward
            norm_hidden_states = self.norm3(hidden_states)

            if self.use_ada_layer_norm_zero:
                norm_hidden_states = (
                    norm_hidden_states * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
                )

            ff_output = self.ff(norm_hidden_states)

            if self.use_ada_layer_norm_zero:
                ff_output = gate_mlp.unsqueeze(1) * ff_output

            hidden_states = ff_output + hidden_states

            return hidden_states

        if self.reference_attn:
            if self.fusion_blocks == "midup":
                attn_modules = [
                    module
                    for module in (
                        torch_dfs(self.unet.mid_block) + torch_dfs(self.unet.up_blocks)
                    )
                    if isinstance(module, BasicTransformerBlock)
                    or isinstance(module, TemporalBasicTransformerBlock)
                ]
            elif self.fusion_blocks == "full":
                attn_modules = [
                    module
                    for module in torch_dfs(self.unet)
                    if isinstance(module, BasicTransformerBlock)
                    or isinstance(module, TemporalBasicTransformerBlock)
                ]
            attn_modules = sorted(
                attn_modules, key=lambda x: -x.norm1.normalized_shape[0]
            )

            for i, module in enumerate(attn_modules):
                module._original_inner_forward = module.forward
                module.name = f"{module.__class__.__name__}_{i}" 

                if isinstance(module, BasicTransformerBlock):
                    module.forward = hacked_basic_transformer_inner_forward.__get__(
                        module, BasicTransformerBlock
                    )
                if isinstance(module, TemporalBasicTransformerBlock):
                    module.forward = hacked_basic_transformer_inner_forward.__get__(
                        module, TemporalBasicTransformerBlock
                    )

                module.bank = []

                if self.mode == "read":
                    module.global_buffer = self.global_buffer

                
                module.decouple = self.decouple
                module.attn_weight = float(i) / float(len(attn_modules))

    def update(self, writer, dtype=torch.float16):
        if self.reference_attn:
            if self.fusion_blocks == "midup":
                reader_attn_modules = [
                    module
                    for module in (
                        torch_dfs(self.unet.mid_block) + torch_dfs(self.unet.up_blocks)
                    )
                    if isinstance(module, TemporalBasicTransformerBlock)
                ]
                writer_attn_modules = [
                    module
                    for module in (
                        torch_dfs(writer.unet.mid_block)
                        + torch_dfs(writer.unet.up_blocks)
                    )
                    if isinstance(module, BasicTransformerBlock)
                ]
            elif self.fusion_blocks == "full":
                reader_attn_modules = [
                    module
                    for module in torch_dfs(self.unet)
                    if isinstance(module, TemporalBasicTransformerBlock)
                ]
                writer_attn_modules = [
                    module
                    for module in torch_dfs(writer.unet)
                    if isinstance(module, BasicTransformerBlock)
                ]
            reader_attn_modules = sorted(
                reader_attn_modules, key=lambda x: -x.norm1.normalized_shape[0]
            )
            writer_attn_modules = sorted(
                writer_attn_modules, key=lambda x: -x.norm1.normalized_shape[0]
            )
            for r, w in zip(reader_attn_modules, writer_attn_modules):
                if len(r.bank) == 0:
                    r.bank = [v.clone().to(dtype) for v in w.bank]
                else:
                    r.bank += [v.clone().to(dtype) for v in w.bank]

    def clear(self):
        if self.reference_attn:
            if self.fusion_blocks == "midup":
                reader_attn_modules = [
                    module
                    for module in (
                        torch_dfs(self.unet.mid_block) + torch_dfs(self.unet.up_blocks)
                    )
                    if isinstance(module, BasicTransformerBlock)
                    or isinstance(module, TemporalBasicTransformerBlock)
                ]
            elif self.fusion_blocks == "full":
                reader_attn_modules = [
                    module
                    for module in torch_dfs(self.unet)
                    if isinstance(module, BasicTransformerBlock)
                    or isinstance(module, TemporalBasicTransformerBlock)
                ]
            reader_attn_modules = sorted(
                reader_attn_modules, key=lambda x: -x.norm1.normalized_shape[0]
            )
            for r in reader_attn_modules:
                r.bank.clear()
        ## fix
        if self.mode == "read":
            del self.global_buffer["occupied_modules"]
            del self.global_buffer["matching_score"]
            self.global_buffer["occupied_modules"] = []
            self.global_buffer["matching_score"] = {}