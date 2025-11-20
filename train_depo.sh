#!/bin/bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

llamafactory-cli train DEPO/efficient_agent/llama3_1_8b.yaml
llamafactory-cli train DEPO/efficient_agent/qwen2_5_7b.yaml