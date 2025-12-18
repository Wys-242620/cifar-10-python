import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from typing import Optional
from transformers import AutoTokenizer, PreTrainedTokenizer
from peft import PeftModel
from utils.func import seed, save_check_point, clip_gradients, create_scheduler
from utils.model import TKG_Adapter
from utils.args import Args
import transformers
from mydata import TKGAdapterDataset
from accelerate import Accelerator
from Conv import PretrainedConv1D
from accelerate.utils import DistributedDataParallelKwargs

ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
accelerator = Accelerator(mixed_precision="fp16", kwargs_handlers=[ddp_kwargs])

transformers.logging.set_verbosity_error()

def train(model: PeftModel,
          optimizer: torch.optim.Optimizer,
          scheduler: torch.optim.lr_scheduler.LRScheduler,
          tokenizer: PreTrainedTokenizer,
          train_dataloader: DataLoader,
          G_model,
          device: Optional[str],
          args):
    
    loss_fct = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=args.label_smoothing)
    loss_list = []
    
    # 计算总步数 - 使用较小的值用于快速训练
    if args.quick_train:
        total_steps = min(args.quick_train_steps, len(train_dataloader) * args.num_epochs)
    else:
        total_steps = len(train_dataloader) * args.num_epochs
        
    bar = tqdm(total=total_steps, ncols=80, disable=not accelerator.is_main_process)

    def take_step(batched_source):
        clip_gradients(model, args)
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
        bar.update(1)
        bar.set_postfix(loss=loss_list[-1])

    # 训练逻辑
    def loop():
        step = 0
        accumulated_step = 0
        accumulated_loss = 0
        finished = False
        batched_source = []

        for epoch in range(args.num_epochs):
            for batch in train_dataloader: # 以batch为单位进行训练
                model.train()

                # history_glist = batch[0].to(accelerator.device)
                evolve_emb = batch[0].to(accelerator.device)
                node_emb = batch[1].to(accelerator.device)
                rel_emb = batch[2].to(accelerator.device)
                instructions = batch[3]
                responses = batch[4]
                
                input_tensors = tokenizer(instructions,
                            responses,
                            padding=True,
                            truncation=True, 
                            return_token_type_ids=True,
                            return_tensors='pt', 
                            # max_length=4096,
                            max_length=2048,
                            add_special_tokens=False).to(accelerator.device)
                
                # 保证计算损失时不计算prompt部分，只计算答案部分
                labels = input_tensors.input_ids.clone()
                labels[input_tensors.token_type_ids == 0] = -100
                labels = labels[:, 1:]
                
                if args.ConvGraph: #采用卷积方式
                    node_emb_ = node_emb.unsqueeze(1)
                    rel_emb_ = rel_emb.unsqueeze(1)
                    graph_emb = torch.cat([node_emb_, rel_emb_], dim=1) # shape: [bsz, 2, h_dim]
                    conv = PretrainedConv1D(G_model).to(accelerator.device) # 加载卷积层
                    graph_emb = conv(graph_emb) # shape: [bsz, h_dim]
                else: # 采用拼接方式
                    graph_emb = torch.cat([node_emb, rel_emb], dim=-1) # shape: [bsz, 2*h_dim]
                    
                graph_emb = graph_emb.unsqueeze(1)

                output = model(input_ids=input_tensors.input_ids,
                                attention_mask=input_tensors.attention_mask,
                                graph_emb=graph_emb,
                                sg=None,
                                use_cache=False)

                prop = output.logits[:, :-1]
                loss = loss_fct(prop.reshape(-1, output.logits.shape[-1]), labels.reshape(-1))                
                # loss = model.module.model.adapter_router_manager.get_auxiliary_loss(loss, input_tensors.attention_mask)
                loss = model.model.adapter_router_manager.get_auxiliary_loss(loss, input_tensors.attention_mask)
                accelerator.backward(loss)
                # model.module.model.adapter_router_manager.clear()
                model.model.adapter_router_manager.clear()
                
                # step
                if args.accumulation_steps is not None and args.accumulation_steps > 1:
                    accumulated_step += 1
                    accumulated_loss += (loss / args.accumulation_steps).item()
                    if accumulated_step == args.accumulation_steps:
                        loss_list.append(accumulated_loss)
                        accumulated_loss = 0
                        accumulated_step = 0
                        take_step(batched_source)
                        step = step + 1
                        batched_source = []
                else:
                    loss_list.append(loss.item())
                    take_step(batched_source)
                    step = step + 1
                    batched_source = []
                
                # 快速训练模式：达到指定步数就保存并退出
                if args.quick_train and step >= args.quick_train_steps:
                    if accelerator.is_main_process:
                        print(f"\nQuick training completed after {step} steps. Saving model...")
                    finished = True
                    break
                    
                # 原有的步数限制
                if args.max_steps is not None and step > args.max_steps:
                    finished = True
                    break
                    
                del prop
                del loss
            torch.cuda.empty_cache() # 清空缓存
            if finished:
                break

    loop()
    save_check_point(model, args, tokenizer, accelerator)
    bar.close()
    return

def main(args):    
    # 默认设备
    args.device = 'cuda:0'
    # 设置种子
    seed(args.seed)

    # 分词器
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    
    # 加载训练集
    train_dataset = TKGAdapterDataset(args, tokenizer, accelerator)
    
    # 快速训练模式：只使用部分数据
    if args.quick_train:
        # 使用前N个样本进行快速训练
        subset_size = min(args.quick_train_samples, len(train_dataset))
        train_dataset = Subset(train_dataset, range(subset_size))
        if accelerator.is_main_process:
            print(f"Quick training mode: Using {subset_size} samples for training")
    
    if accelerator.is_main_process:
        print("------------------------------")
        print("train_dataset: \n", train_dataset[0] if args.quick_train else train_dataset.train[0])
        print("train_text: \n", train_dataset.dataset.train_text[0] if args.quick_train else train_dataset.train_text[0])
        print("------------------------------")

        print("len: ", len(train_dataset))
        print("steps: ", (len(train_dataset) / args.batch_size) * args.num_epochs)

    # 封装数据用于加载和批处理
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=not args.quick_train,  # 快速训练时可以不shuffle以保持确定性
        collate_fn=train_dataset.collate_fn if not args.quick_train else train_dataset.dataset.collate_fn,  # 绑定自定义collate函数
        num_workers=0,
    )

    # 模型
    model = TKG_Adapter(args, tokenizer)#.to(args.device)
    
    # print("model: \n", model)
    
    # 指定参数的不同学习率
    speedup_param_name = ['lora_b']
    norm_param = []
    speedup_param_param = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(spd_name in name for spd_name in speedup_param_name):
            speedup_param_param.append(param)
        else:
            norm_param.append(param)

    # 优化器
    optimizer = AdamW(
        [
            {'params': norm_param, 'lr': args.lr},
            {'params': speedup_param_param, 'lr': args.eta_b * args.lr}
        ],
        weight_decay=args.weight_decay
    )
    
    # 学习率调度器
    scheduler = create_scheduler(optimizer, args)
    
    model, train_dataloader, optimizer, scheduler = accelerator.prepare(model, train_dataloader, optimizer, scheduler)
    
    if accelerator.num_processes > 1:
        # 启用静态图模式来解决DDP的"marked as ready twice"问题
        model._set_static_graph()
    
    # 模型训练
    train(
        model, 
        optimizer, 
        scheduler, 
        tokenizer,
        train_dataloader, 
        train_dataset.model if not args.quick_train else train_dataset.dataset.model,
        args.device, 
        args
    )


if __name__ == '__main__':
    
    args = Args() # 配置命令行参数
    
    # 添加快速训练参数
    args.quick_train = True  # 设置为True启用快速训练模式
    args.quick_train_steps = 50  # 训练50步就停止
    args.quick_train_samples = 100  # 只使用100个样本
    
    if accelerator.is_main_process:
        print("ARGS: \n", args)
        if args.quick_train:
            print(f"QUICK TRAINING MODE: {args.quick_train_steps} steps, {args.quick_train_samples} samples")
    
    main(args)