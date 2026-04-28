import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.models.qwen2_5_vl.modular_qwen2_5_vl import Qwen2_5_VLConfig, Qwen2_5_VLTextConfig, \
    Qwen2_5_VLVisionConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLTextModel, eager_attention_forward
from transformers import Qwen2_5_VLForConditionalGeneration

from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

class QwenWithExpertModel(nn.Module):
    def __init__(
            self,
    ):
        super().__init__()
        self.qwen_vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "/data/Qwen2.5-VL-3B-Instruct", torch_dtype="auto", device_map="auto"
        )

        print("self.qwen_vlm:", self.qwen_vlm)

        self.device = next(self.qwen_vlm.parameters()).device

        qwen2_5_VLTextConfig = Qwen2_5_VLTextConfig(hidden_size=2048, intermediate_size=11008, num_hidden_layers=36,
                                                    num_attention_heads=16, num_key_value_heads=2, )

        print("qwen2_5_VLTextConfig1:", qwen2_5_VLTextConfig)

        qwen2_5_VLTextConfig = self.qwen_vlm.config.text_config

        print("qwen2_5_VLTextConfig2:", qwen2_5_VLTextConfig)

        self.qwen_action_expert = Qwen2_5_VLTextModel._from_config(qwen2_5_VLTextConfig)
        self.qwen_action_expert = self.qwen_action_expert.to(self.device)
        self.config = self.qwen_vlm.config

    def forward(
            self,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            past_key_values: list[torch.FloatTensor] | None = None,
            inputs_embeds: list[torch.FloatTensor] | None = None,
            use_cache: bool | None = None,
    ):
        if inputs_embeds[1] is None:
            prefix_output = self.qwen_vlm.base_model.language_model.forward(
                inputs_embeds=inputs_embeds[0],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
            prefix_past_key_values = prefix_output.past_key_values
            prefix_output = prefix_output.last_hidden_state
            suffix_output = None
        elif inputs_embeds[0] is None:
            # print("attention_mask.shape:", attention_mask.shape)
            # print("attention_mask:",attention_mask)
            suffix_output = self.qwen_action_expert.forward(
                inputs_embeds=inputs_embeds[1],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
            suffix_output = suffix_output.last_hidden_state
            prefix_output = None
            prefix_past_key_values = None
        else:
            models = [self.qwen_vlm.base_model.language_model, self.qwen_action_expert]
            num_layers = self.qwen_vlm.config.text_config.num_hidden_layers

            # # Check if gradient checkpointing is enabled for any of the models
            # use_gradient_checkpointing = (
            #     hasattr(self.gemma_expert.model, "gradient_checkpointing")
            #     and self.gemma_expert.model.gradient_checkpointing
            #     and self.training
            # ) or (hasattr(self, "gradient_checkpointing") and self.gradient_checkpointing and self.training)

            # # Force enable gradient checkpointing if we're in training mode and the model supports it
            # if self.training and hasattr(self.gemma_expert.model, "gradient_checkpointing"):
            #     if not self.gemma_expert.model.gradient_checkpointing:
            #         print("Forcing gradient checkpointing to be enabled for Gemma expert model")
            #         self.gemma_expert.model.gradient_checkpointing = True
            #     use_gradient_checkpointing = True

            # # Debug gradient checkpointing status
            # if hasattr(self, "_debug_gc_printed") and not self._debug_gc_printed:
            #     print(f"Gemma expert model gradient checkpointing: {use_gradient_checkpointing}")
            #     print(f"Model training mode: {self.training}")
            #     print(
            #         f"Gemma expert model has gradient_checkpointing attr: {hasattr(self.gemma_expert.model, 'gradient_checkpointing')}"
            #     )
            #     if hasattr(self.gemma_expert.model, "gradient_checkpointing"):
            #         print(
            #             f"Gemma expert model gradient_checkpointing value: {self.gemma_expert.model.gradient_checkpointing}"
            #         )
            #     self._debug_gc_printed = True

            # Define the complete layer computation function for gradient checkpointing
            def compute_layer_complete(layer_idx, inputs_embeds, attention_mask, position_ids):
                models = [self.qwen_vlm.base_model.language_model, self.qwen_action_expert]
                # models = [self.paligemma.language_model, self.gemma_expert.model]
                query_states = []
                key_states = []
                value_states = []
                for i, hidden_states in enumerate(inputs_embeds):
                    layer = models[i].layers[layer_idx]
                    hidden_states = layer.input_layernorm(hidden_states)  # noqa: PLW2901

                    input_shape = hidden_states.shape[:-1]
                    hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
                    query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    value_state = layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                    query_states.append(query_state)
                    key_states.append(key_state)
                    value_states.append(value_state)

                print("len(query_states):", len(query_states))
                print("query_states.shape:", query_states[0].shape, query_states[1].shape)
                print("key_states.shape:", key_states[0].shape, key_states[1].shape)
                print("value_states.shape:", value_states[0].shape, value_states[1].shape)

                # Concatenate and process attention
                query_states = torch.cat(query_states, dim=2)
                key_states = torch.cat(key_states, dim=2)
                value_states = torch.cat(value_states, dim=2)

                dummy_tensor = torch.zeros(
                    query_states.shape[0],
                    query_states.shape[2],
                    query_states.shape[-1],
                    device=query_states.device,
                    dtype=query_states.dtype,
                )

                print("dummy_tensor.shape:", dummy_tensor.shape)

                position_ids = position_ids.unsqueeze(1).repeat(3, 1, 1)

                # 第一个参数形状为[batch_size,seq_len,hiddin_size],第二个参数形状为[3,1,seq_len]
                # cos, sin 形状为[3,batch_size,seq_len,hiddin_size] ,hiddin_size为单个头的hiddin_size
                cos, sin = self.qwen_vlm.base_model.language_model.rotary_emb(dummy_tensor, position_ids)
                # query_states, key_states = modeling_gemma.apply_rotary_pos_emb(
                #     query_states, key_states, cos, sin, unsqueeze_dim=1
                # )
                # query_states形状为[batch_size,q_head,seq_len,head_hiddin_size]
                # key_states形状为[batch_size,kv_head,seq_len,head_hiddin_size]
                query_states, key_states = apply_multimodal_rotary_pos_emb(
                    query_states, key_states, cos, sin, self.config.rope_scaling["mrope_section"]
                )

                batch_size = query_states.shape[0]
                scaling = self.qwen_vlm.base_model.language_model.layers[layer_idx].self_attn.scaling

                print("len(query_states):", len(query_states))
                print("query_states.shape:", query_states.shape)
                print("key_states.shape:", key_states.shape)
                print("value_states.shape:", value_states.shape)

                # Attention computation
                att_output, _ = eager_attention_forward(
                    self.qwen_vlm.base_model.language_model.layers[layer_idx].self_attn,
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    scaling,
                )
                print("att_output.shape:", att_output.shape)
                # Get head_dim from the current layer, not from the model
                head_dim = self.qwen_vlm.base_model.language_model.layers[layer_idx].self_attn.head_dim
                att_output = att_output.reshape(batch_size, -1, 1 * 16 * head_dim)

                # Process layer outputs
                outputs_embeds = []
                start_pos = 0
                for i, hidden_states in enumerate(inputs_embeds):
                    layer = models[i].layers[layer_idx]
                    end_pos = start_pos + hidden_states.shape[1]

                    if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
                        att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
                    print("layer.self_attn.o_proj:", layer.self_attn.o_proj)
                    print("att_output.shape:", att_output.shape)
                    print("start_pos:", start_pos)
                    print("end_pos:", end_pos)
                    out_emb = layer.self_attn.o_proj(att_output[:, start_pos:end_pos])

                    # first residual
                    out_emb = hidden_states + out_emb
                    after_first_residual = out_emb.clone()
                    out_emb = layer.post_attention_layernorm(out_emb)
                    # Convert to bfloat16 if the next layer (mlp) uses bfloat16
                    if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
                        out_emb = out_emb.to(dtype=torch.bfloat16)

                    out_emb = layer.mlp(out_emb)
                    # second residual
                    out_emb = after_first_residual + out_emb
                    outputs_embeds.append(out_emb)
                    start_pos = end_pos

                return outputs_embeds

            use_gradient_checkpointing = False

            # Process all layers with gradient checkpointing if enabled
            for layer_idx in range(num_layers):
                if use_gradient_checkpointing:
                    inputs_embeds = torch.utils.checkpoint.checkpoint(
                        compute_layer_complete,
                        layer_idx,
                        inputs_embeds,
                        attention_mask,
                        position_ids,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                else:
                    inputs_embeds = compute_layer_complete(
                        layer_idx, inputs_embeds, attention_mask, position_ids
                    )

                # Old code removed - now using compute_layer_complete function above

            # final norm
            # Define final norm computation function for gradient checkpointing
            def compute_final_norms(inputs_embeds):
                outputs_embeds = []
                for i, hidden_states in enumerate(inputs_embeds):
                    out_emb = models[i].norm(hidden_states)
                    outputs_embeds.append(out_emb)
                return outputs_embeds

            # Apply gradient checkpointing to final norm if enabled
            if use_gradient_checkpointing:
                outputs_embeds = torch.utils.checkpoint.checkpoint(
                    compute_final_norms, inputs_embeds, use_reentrant=False, preserve_rng_state=False
                )
            else:
                outputs_embeds = compute_final_norms(inputs_embeds)

            prefix_output = outputs_embeds[0]
            suffix_output = outputs_embeds[1]
            prefix_past_key_values = None

        return [prefix_output, suffix_output], prefix_past_key_values


if __name__ == "__main__":
    qwenWithExpertModel = QwenWithExpertModel()

    # print(qwenWithExpertModel)


    use_double_stream = True
    device = next(qwenWithExpertModel.parameters()).device
    model_dtype = next(qwenWithExpertModel.parameters()).dtype

    hidden_size = 2048
    batch_size = 1
    seq_len = 10
    # 1. 随机生成输入嵌入（模拟token经过embedding层后的结果）
    # inputs_embeds是列表，[0]对应qwen_vlm，[1]对应qwen_action_expert
    inputs_embeds = [
        torch.randn(batch_size, seq_len * 2, hidden_size, device=device, dtype=model_dtype),  # inputs_embeds[0]
        torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=model_dtype) if use_double_stream else None
        # inputs_embeds[1]
    ]

    # 2. 创建注意力掩码（全1，表示所有token有效）
    attention_mask = torch.ones(batch_size, seq_len, device=device, dtype=torch.bfloat16)

    # 3. 创建位置ID（0到seq_len-1）
    position_ids = torch.arange(seq_len * 3, device=device).unsqueeze(0).repeat(batch_size, 1)

    with torch.no_grad():  # 关闭梯度计算，加速推理
        outputs1, past1 = qwenWithExpertModel(attention_mask=None, position_ids=position_ids, inputs_embeds=inputs_embeds)
        print(outputs1[0].shape, outputs1[1].shape)