"""Collect real per-token generation timings from a small local GPT-2 model.

Install the optional benchmark dependencies first (see README). This script
records one observation each time the model emits a generated token. It is a
local educational benchmark; timing values depend on the computer and software.
"""
from __future__ import annotations
import csv, time, argparse, uuid
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data'/'token_generation_timings.csv'
MODEL_NAME='openai-community/gpt2'
PROMPTS={
    'short': [
        'Explain what a computer does.',
        'What is an engineering measurement?',
        'Describe a simple electric circuit.'
    ],
    'medium': [
        'Explain how an artificial intelligence language model generates text one token at a time, and why the time between generated tokens can vary.',
        'Describe the difference between input processing and autoregressive decoding in a transformer language model, using a practical example.',
        'Explain why computer hardware, memory use, and input length may affect the speed of text generation.'
    ],
    'long': [
        'Write a detailed explanation of autoregressive language generation. Discuss tokenization, prompt processing, transformer attention, cached key and value states, sequential decoding, inter-token latency, throughput, and the limitations of comparing measurements across different computers.',
        'Discuss how an engineer could design a repeatable experiment to measure language model inference performance. Include workload groups, repeated sequences, timing instrumentation, data cleaning, statistical summaries, visualizations, and limitations.',
        'Explain why generation speed may change across token positions and sequence lengths. Discuss possible computational causes, memory effects, software overhead, and why measured results should not be interpreted as proof of one universal trend.'
    ]
}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tokens',type=int,default=48,help='Generated tokens per prompt (default: 48)')
    parser.add_argument('--repeats',type=int,default=2,help='Repeats per prompt (default: 2)')
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    if args.tokens<8 or args.tokens>256: raise SystemExit('--tokens must be between 8 and 256')
    if args.repeats<1 or args.repeats>10: raise SystemExit('--repeats must be between 1 and 10')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Loading {MODEL_NAME} on {device}. First run downloads the model weights.')
    tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME)
    model=AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fields=['sequence_id','token_position','timestamp_ms','first_token_latency_ms','inter_token_latency_ms','token_rate','workload_group','model_name','input_token_count','generated_token_id']
    write_header=not args.output.exists()
    sequence_no=0
    with args.output.open('a',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        if write_header: writer.writeheader()
        for group,prompts in PROMPTS.items():
            for prompt_no,prompt in enumerate(prompts,1):
                for repeat in range(1,args.repeats+1):
                    sequence_no+=1
                    sequence_id=f'{group[:1].upper()}{prompt_no:02d}_R{repeat:02d}_{uuid.uuid4().hex[:8]}'
                    inputs=tokenizer(prompt,return_tensors='pt').to(device)
                    input_count=int(inputs.input_ids.shape[1])
                    past=None
                    next_input=inputs.input_ids
                    start=time.perf_counter()
                    previous_emit=None
                    with torch.inference_mode():
                        for position in range(1,args.tokens+1):
                            if device=='cuda': torch.cuda.synchronize()
                            output=model(input_ids=next_input,past_key_values=past,use_cache=True)
                            logits=output.logits[:,-1,:]
                            token_id=torch.argmax(logits,dim=-1,keepdim=True)
                            past=output.past_key_values
                            next_input=token_id
                            if device=='cuda': torch.cuda.synchronize()
                            emitted=time.perf_counter()
                            timestamp_ms=(emitted-start)*1000.0
                            first_token_latency_ms=(emitted-start)*1000.0 if previous_emit is None else None
                            latency_ms=None if previous_emit is None else (emitted-previous_emit)*1000.0
                            # The first generated token is TTFT; decode rate starts at position 2.
                            token_rate=(1000.0/latency_ms) if latency_ms is not None and latency_ms>0 else None
                            writer.writerow({'sequence_id':sequence_id,'token_position':position,
                                'timestamp_ms':round(timestamp_ms,6),
                                'first_token_latency_ms':round(first_token_latency_ms,6) if first_token_latency_ms is not None else '',
                                'inter_token_latency_ms':round(latency_ms,6) if latency_ms is not None else '',
                                'token_rate':round(token_rate,6) if token_rate is not None else '',
                                'workload_group':group,'model_name':MODEL_NAME,
                                'input_token_count':input_count,'generated_token_id':int(token_id.item())})
                            previous_emit=emitted
                    f.flush()
                    print(f'Collected {sequence_id}: {args.tokens} generated tokens')
    print(f'Finished. Measured observations saved to: {args.output}')
    print('Note: first-token latency includes prompt processing; subsequent intervals are decode intervals.')

if __name__=='__main__': main()
