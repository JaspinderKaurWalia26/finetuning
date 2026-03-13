import torch

print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU!"}')

if torch.cuda.is_available():
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f'Total VRAM: {total:.1f} GB')
    if total < 14:
        print('Warning: Less than 14GB VRAM')
    else:
        print('Enough VRAM for LLaMA 3.2 3B!')

assert torch.cuda.is_available(), 'No GPU! Go to Runtime > Change runtime type > T4 GPU'


!pip install unsloth trl peft accelerate bitsandbytes -q
print('Libraries installed')


from google.colab import files
import json

print('Upload techcorp_dataset_v4_rag.json ...')
uploaded = files.upload()

dataset_file = list(uploaded.keys())[0]
data = json.load(open(dataset_file))
print(f'Loaded {len(data)} training examples')
print('\nSample entry:')
print(json.dumps(data[0], indent=2))


from unsloth import FastLanguageModel
import torch

model_name = 'unsloth/Llama-3.2-3B-Instruct-bnb-4bit'
max_seq_length = 1024

print(f'Loading {model_name}...')
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_name,
    max_seq_length=max_seq_length,
    dtype=None,
    load_in_4bit=True,
)

used = torch.cuda.memory_allocated() / 1024**3
total = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f'Model loaded! VRAM: {used:.1f}GB / {total:.1f}GB')


model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=[
        'q_proj', 'k_proj', 'v_proj', 'o_proj',
        'gate_proj', 'up_proj', 'down_proj',
    ],
    lora_alpha=32,
    lora_dropout=0,
    bias='none',
    use_gradient_checkpointing='unsloth',
    random_state=42,
)

used = torch.cuda.memory_allocated() / 1024**3
total = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f'LoRA added! VRAM: {used:.1f}GB / {total:.1f}GB')


from datasets import Dataset

def format_chat(example):
    text = tokenizer.apply_chat_template(
        example['messages'],
        tokenize=False,
        add_generation_prompt=False
    )
    return {'text': text}

hf_dataset = Dataset.from_list(data)
hf_dataset = hf_dataset.map(format_chat)

print(f'Dataset ready: {len(hf_dataset)} examples')
print('\nSample formatted:')
print(hf_dataset[0]['text'][:600])


from trl import SFTTrainer
from transformers import TrainingArguments
import torch

torch.cuda.empty_cache()

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=hf_dataset,
    dataset_text_field='text',
    max_seq_length=max_seq_length,
    dataset_num_proc=1,
    args=TrainingArguments(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=25,
        warmup_steps=10,
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=5,
        optim='adamw_8bit',
        weight_decay=0.01,
        lr_scheduler_type='cosine',
        seed=42,
        output_dir='outputs',
        save_strategy='no',
        report_to='none',
        dataloader_pin_memory=False,
        gradient_checkpointing=True,
    ),
)

print('Training started — ~40-50 mins...')
trainer_stats = trainer.train()

print(f'\nDone! Steps: {trainer_stats.global_step}')
print(f'Final loss: {trainer_stats.training_loss:.4f}')


import torch
torch.cuda.empty_cache()

FastLanguageModel.for_inference(model)

def ask(question, context):

    messages = [
        {
            'role': 'system',
            'content': "You are a TechCorp Solutions customer support assistant. Answer ONLY using the context provided. If information is not in context, say: I don't have that information. Please contact support@techcorp.com"
        },
        {
            'role': 'user',
            'content': f'Context:\n{context}\n\nQuestion: {question}'
        }
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(prompt_text, return_tensors='pt', padding=True)

    input_ids = inputs['input_ids'].to('cuda')
    attention_mask = inputs['attention_mask'].to('cuda')

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=150,
            temperature=0.1,
            do_sample=True,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.3,
        )

    new_tokens = outputs[0][input_ids.shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)

    print(f'Q: {question}')
    print(f'A: {response}')
    print('-' * 60)


ask(
    'What is the company mission?',
    'TechCorp Solutions was founded in 2015 with a mission to provide innovative software solutions to small and medium businesses. We believe technology should be accessible to everyone.'
)

ask(
    'What are the company products?',
    'TechCorp offers three products: CloudSync (cloud file management), SecureVault (end-to-end encrypted data security), and Analytics Pro (AI-powered business intelligence dashboard).'
)

ask(
    'What are the company timings?',
    'TechCorp support is available via email at support@techcorp.com 24/7. Live chat and phone support are available Monday to Friday, 9 AM to 6 PM EST. Phone support is for Professional and Enterprise customers only.'
)

ask(
    'How much does the Professional plan cost?',
    'The Professional plan costs $79/month, supports up to 25 users, provides 500GB storage, includes all products, priority support, and API access.'
)

ask(
    'What is the refund policy?',
    'TechCorp offers a 30-day money-back guarantee. Refund requests must be made within 30 days of purchase and are processed within 5-7 business days.'
)


import os
torch.cuda.empty_cache()

print('Converting to GGUF — 10-15 mins...')

model.save_pretrained_gguf(
    '/content/techcorp_3b',
    tokenizer,
    quantization_method='q4_k_m'
)

model_dir = '/content/techcorp_3b_gguf'
gguf_files = [f for f in os.listdir(model_dir) if f.endswith('.gguf')]

print(f'GGUF created: {gguf_files}')

for f in gguf_files:
    size_mb = os.path.getsize(f'{model_dir}/{f}') / 1024**2
    print(f'{f}: {size_mb:.0f} MB')


import os

model_dir = '/content/techcorp_3b_gguf'
gguf_files = [f for f in os.listdir(model_dir) if f.endswith('.gguf')]
gguf_filename = gguf_files[0]

print(f'Using GGUF: {gguf_filename}')

modelfile_content = f'''FROM ./{gguf_filename}

SYSTEM """You are a TechCorp Solutions customer support assistant.

STRICT RULES:
1. Answer ONLY using the context provided to you.
2. ALWAYS answer if the information is present in the context.
3. Keep answers to 2-3 sentences MAXIMUM.
4. Give ONE answer only. Do NOT generate extra questions or answers.
5. NEVER say Next question, Feel free, Hope this helps, I am not sure.
6. End your answer with a full stop. Nothing after that.
7. Do NOT invent facts, products, features, names, or dates.
8. If the information is NOT in the context say exactly: I don't have that information. Please contact support@techcorp.com"""

PARAMETER temperature 0.0
PARAMETER repeat_penalty 1.5
PARAMETER num_predict 150
PARAMETER num_ctx 4096
PARAMETER stop "<|eot_id|>"
PARAMETER stop "Q:"
PARAMETER stop "Question:"
PARAMETER stop "---"
PARAMETER stop "\\nQ"
PARAMETER stop "\\nQuestion"
'''

with open(f'{model_dir}/Modelfile', 'w') as f:
    f.write(modelfile_content)

print('Modelfile created!')
print(modelfile_content)


import os

zip_path = '/content/techcorp_3b_ollama.zip'
!cd /content/techcorp_3b_gguf && zip -r /content/techcorp_3b_ollama.zip .

size_mb = os.path.getsize(zip_path) / 1024**2
print(f'Zip ready: {size_mb:.0f} MB')


from google.colab import drive
import shutil, os

drive.mount('/content/drive')

src = '/content/techcorp_3b_ollama.zip'
dst = '/content/drive/MyDrive/techcorp_3b_ollama_v2.zip'

print('Copying to Google Drive...')
shutil.copy2(src, dst)

size_mb = os.path.getsize(dst) / 1024**2
print(f'Saved! Size: {size_mb:.0f} MB')
print('Location: My Drive/techcorp_3b_ollama_v2.zip')