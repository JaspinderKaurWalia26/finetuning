# GPU Check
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


# Install Libraries
!pip install unsloth trl peft accelerate bitsandbytes datasets -q
print('Libraries installed')


# Upload Dataset
from google.colab import files
import json

print('Upload techcorp_dataset_v3.json ...')
uploaded = files.upload()

dataset_file = list(uploaded.keys())[0]

with open(dataset_file) as f:
    data = json.load(f)

print(f'Loaded {len(data)} training examples')
print(json.dumps(data[0], indent=2))


# Load LLaMA 3.2 3B Model
from unsloth import FastLanguageModel

model_name = 'unsloth/Llama-3.2-3B-Instruct-bnb-4bit'
max_seq_length = 512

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


# Add LoRA Adapters
model = FastLanguageModel.get_peft_model(
    model,
    r=8,
    target_modules=[
        'q_proj', 'k_proj', 'v_proj', 'o_proj',
        'gate_proj', 'up_proj', 'down_proj',
    ],
    lora_alpha=16,
    lora_dropout=0,
    bias='none',
    use_gradient_checkpointing='unsloth',
    random_state=42,
)

used = torch.cuda.memory_allocated() / 1024**3
total = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f'LoRA added! VRAM: {used:.1f}GB / {total:.1f}GB')


# Format Dataset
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
print('\nSample:')
print(hf_dataset[0]['text'][:400])


# Train
from trl import SFTTrainer
from transformers import TrainingArguments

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
        num_train_epochs=20,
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

print('Training started — ~30-40 mins...')
trainer_stats = trainer.train()

print(f'\nDone! Steps: {trainer_stats.global_step}')
print(f'Final loss: {trainer_stats.training_loss:.4f}')


# Test Model
torch.cuda.empty_cache()

FastLanguageModel.for_inference(model)

def ask(question):
    messages = [
        {'role': 'system', 'content': 'You are a TechCorp Solutions support assistant. Answer ONLY using company information. Keep answers concise.'},
        {'role': 'user', 'content': question}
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


ask('What is your refund policy?')
ask('What products does TechCorp offer?')
ask('How much does the Professional plan cost?')
ask('How can I contact support?')
ask('What are the company timings?')
ask('Tell me about the company.')
ask('What is the company mission?')


# Export to GGUF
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
    print(f'  {f}: {size_mb:.0f} MB')


# Create Modelfile
model_dir = '/content/techcorp_3b_gguf'
gguf_files = [f for f in os.listdir(model_dir) if f.endswith('.gguf')]
gguf_filename = gguf_files[0]

print(f'Using GGUF: {gguf_filename}')

modelfile_content = f'''FROM ./{gguf_filename}

SYSTEM """You are a TechCorp Solutions customer support assistant.

STRICT RULES:
1. Answer ONLY using TechCorp company information.
2. Keep answers to 2-3 sentences MAXIMUM.
3. NEVER ask follow-up questions.
4. NEVER say Next question, Feel free, Hope this helps, Let me know.
5. NEVER add extra information not asked.
6. End your answer with a full stop. Nothing after that.
7. Do NOT invent facts, products, or features."""

PARAMETER temperature 0.0
PARAMETER repeat_penalty 1.5
PARAMETER num_predict 120
PARAMETER num_ctx 4096
PARAMETER stop "<|eot_id|>"
PARAMETER stop "Question:"
PARAMETER stop "---"
'''

with open(f'{model_dir}/Modelfile', 'w') as f:
    f.write(modelfile_content)

print('Modelfile created!')
print(modelfile_content)


# Zip Model Folder
zip_path = '/content/techcorp_3b_ollama.zip'

!cd /content/techcorp_3b_gguf && zip -r /content/techcorp_3b_ollama.zip .

size_mb = os.path.getsize(zip_path) / 1024**2
print(f'Zip ready: {size_mb:.0f} MB')


# Save to Google Drive
from google.colab import drive
import shutil

drive.mount('/content/drive')

src = '/content/techcorp_3b_ollama.zip'
dst = '/content/drive/MyDrive/techcorp_3b_ollama.zip'

print('Copying to Google Drive...')
shutil.copy2(src, dst)

size_mb = os.path.getsize(dst) / 1024**2
print(f'Saved! Size: {size_mb:.0f} MB')
print(f'Location: My Drive/techcorp_3b_ollama.zip')