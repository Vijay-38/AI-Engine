"""Kaggle Free T4 QLoRA trainer for Model 2 (Story) & Model 3 (Conversation).

Uses ONE tiny base model (default: Qwen/Qwen2.5-3B-Instruct, ~2.5 GB in 4-bit)
and trains two small interchangeable LoRA adapters (~30-60 MB each):
  - --task story        : Premise -> branching Kavana Episode JSON + action_prompt
  - --task conversation : Scene context -> natural Hinglish line + emotion + toast + action_prompt

Usage on Kaggle (T4 GPU):
    pip install -q torch transformers peft bitsandbytes datasets trl
    python kaggle_finetune_story_lora.py --task story --out /kaggle/working/lora_story
    python kaggle_finetune_story_lora.py --task conversation --out /kaggle/working/lora_conversation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

SEED_STORY_EXAMPLES: List[Dict[str, str]] = [
    {
        "instruction": "Create a 2-scene branching Hinglish Kavana episode where Rohan ignores Aanya at the library and Ranbir offers to help her.",
        "output": json.dumps({
            "episode_id": "ep_library_rain",
            "title": "Rain in the Library",
            "initial_stats": {"rohan_jealousy": 20, "ranbir_interest": 25, "confidence": 50},
            "start_scene": "s1",
            "scenes": [
                {
                    "scene_id": "s1",
                    "beats": [
                        {
                            "speaker": "aanya",
                            "emotion": "sad",
                            "line": "Rohan, maine tumhe teen baar call kiya tha... tum kahan the?",
                            "motion_clip_id": "wait_worried",
                            "action_prompt": "a person shifts weight nervously holding their phone and looks up anxiously",
                            "camera": "closeup_aanya",
                            "toast": None,
                        },
                        {
                            "speaker": "ranbir",
                            "emotion": "gentle",
                            "line": "Ye notes le lo. Baarish tez ho rahi hai, coffee pe chalen?",
                            "motion_clip_id": "offer_notes_smile",
                            "action_prompt": "a person steps forward calmly and hands over a stack of papers with a warm smile",
                            "camera": "closeup_ranbir",
                            "toast": "Ranbir noticed you first.",
                        },
                    ],
                    "choice": {
                        "prompt": "Kya karogi?",
                        "options": [
                            {"key": "A", "label": "Ranbir ke saath chalo", "stat_delta": {"ranbir_interest": 25, "rohan_jealousy": 30}, "next_scene": "s2"},
                            {"key": "B", "label": "Rohan ka wait karo", "stat_delta": {"confidence": -5}, "ending": "You waited in silence while Ranbir walked away."},
                        ],
                    },
                },
                {
                    "scene_id": "s2",
                    "beats": [
                        {
                            "speaker": "rohan",
                            "emotion": "jealous",
                            "line": "Aanya! Tum iske saath kahan ja rahi ho?",
                            "motion_clip_id": "grab_wrist_stop",
                            "action_prompt": "a person reaches forward urgently to stop someone walking past",
                            "camera": "two_shot",
                            "toast": "Jealousy detected.",
                        }
                    ],
                },
            ],
        }, ensure_ascii=False),
    }
]

SEED_CONVERSATION_EXAMPLES: List[Dict[str, str]] = [
    {
        "instruction": "Speaker: rohan | Emotion: jealous | Context: Aanya agreed to go on a date with Ranbir in front of the whole hallway.",
        "output": json.dumps({
            "line": "Oye ek minute! Tum dono kahan ja rahe ho? She is my girlfriend!",
            "emotion": "jealous",
            "toast": "Jealousy detected.",
            "action_prompt": "a person steps forward suddenly and reaches out their right hand defensively",
        }, ensure_ascii=False),
    },
    {
        "instruction": "Speaker: ranbir | Emotion: confident | Context: Rohan just shouted that Aanya is his girlfriend.",
        "output": json.dumps({
            "line": "Toh phir usse girlfriend ki tarah treat bhi kiya kar.",
            "emotion": "confident",
            "toast": "Silence. Everyone heard that.",
            "action_prompt": "a person stands tall with calm posture and gestures slightly with one hand while speaking",
        }, ensure_ascii=False),
    },
    {
        "instruction": "Speaker: aanya | Emotion: crying | Context: Rohan made excuses after hurting her feelings again.",
        "output": json.dumps({
            "line": "Tumhe pata hai tumhari in harkaton se mujhe kitni dikkat hoti hai?",
            "emotion": "crying",
            "toast": None,
            "action_prompt": "a person raises both hands slightly while trembling emotionally and confronting someone",
        }, ensure_ascii=False),
    },
]


def load_training_rows(task: str, data_path: Path | None) -> List[Dict[str, str]]:
    if data_path and data_path.exists():
        rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return rows
    return SEED_STORY_EXAMPLES if task == "story" else SEED_CONVERSATION_EXAMPLES


def format_prompt(row: Dict[str, str], task: str) -> str:
    sys_msg = (
        "Generate a valid branching Kavana Hinglish episode JSON with action_prompt fields."
        if task == "story"
        else "Generate a natural Hinglish dialogue line, emotion, toast, and action_prompt JSON."
    )
    return (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{row['instruction']}<|im_end|>\n"
        f"<|im_start|>assistant\n{row['output']}<|im_end|>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for Kavana Story & Conversation models")
    parser.add_argument("--task", choices=["story", "conversation"], required=True)
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--data", type=Path, default=None, help="Optional JSONL with {instruction, output}")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--export-seed-only", action="store_true", help="Write seed JSONL without starting GPU training")
    args = parser.parse_args()

    rows = load_training_rows(args.task, args.data)
    if args.export_seed_only:
        args.out.mkdir(parents=True, exist_ok=True)
        seed_file = args.out / f"seed_{args.task}.jsonl"
        seed_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(f"[OK] Exported {len(rows)} seed example(s) to {seed_file}")
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    texts = [format_prompt(r, args.task) for r in rows]
    ds = Dataset.from_dict({"text": texts}).map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=1024),
        batched=True,
        remove_columns=["text"],
    )

    args.out.mkdir(parents=True, exist_ok=True)
    train_args = TrainingArguments(
        output_dir=str(args.out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        fp16=True,
        logging_steps=5,
        save_strategy="epoch",
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )
    trainer.train()
    model.save_pretrained(str(args.out))
    tokenizer.save_pretrained(str(args.out))
    print(f"[OK] Saved {args.task} LoRA adapter -> {args.out}")


if __name__ == "__main__":
    main()
