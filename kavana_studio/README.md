# Kavana Studio

Fixed-character, **unlimited-action** interactive 9:16 Hinglish 3D story studio — built with **3 lightweight AI models** (zero heavy video diffusion required).

```text
Model 2 (Story LLM) ──► episode.json + free-text action_prompts
Model 3 (Dialogue LLM) ─► Hinglish lines + emotions + HUD toasts
                                │
                                ▼
Model 1 (MoMask Text-to-Motion) ► 22-joint .json / .bvh motion clips
                                │
                                ▼
9:16 Three.js Player ───────────► Fixed 3D characters + choices + stat HUD + Web TTS
```

## Folder Structure

- `motion/`
  - `motion_schema.py` — Unified HumanML3D 22-joint skeleton schema + `.npy` / `.json` / `.bvh` converters
  - `kaggle_t2m_momask.py` — Kaggle free-T4 script for **MoMask** (~150M params, ~2–3 GB VRAM)
  - `generate_sample_motions.py` — Local CPU procedural generator for preview `.json` & `.bvh` clips
- `player/`
  - `index.html`, `style.css`, `app.js` — 9:16 interactive Three.js player with `Aanya`, `Rohan`, `Ranbir`, branching choices, HUD toasts, relationship meters, Web Speech TTS, and live MoMask `.json` / Episode `.json` uploaders
  - `episode_sample.json` — Playable branching episode matching the Campus Heartthrob demo
- `story/`
  - `episode_schema.py` — Episode JSON validator + `motion_prompts.txt` exporter
  - `story_and_dialogue_gen.py` — Models 2 & 3 runner (works with Ollama, your local `server.py`, or any OpenAI-compatible API)
  - `kaggle_finetune_story_lora.py` — Kaggle free-T4 QLoRA trainer (`Qwen2.5-3B-Instruct` + two small LoRA adapters for Story & Conversation)

## Quick Start

### 1. Run the 9:16 3D Player locally
```bash
cd "kavana_studio/player"
npx serve .
# Open the printed localhost URL in your browser
```

### 2. Generate unlimited actions (Model 1 on Kaggle free T4)
```bash
python motion/kaggle_t2m_momask.py --setup
python motion/kaggle_t2m_momask.py --episode player/episode_sample.json --out /kaggle/working/motions
```
Download any generated `*.json` file and click **Load MoMask .JSON** in the player sidebar to preview it directly on the active character.

### 3. Generate new episodes & dialogues (Models 2 & 3)
```bash
# Dry-run schema check + export motion prompts offline
python story/story_and_dialogue_gen.py --dry-run

# Generate a brand new episode via local Ollama / MyAi server.py
python story/story_and_dialogue_gen.py \
  --premise "Rohan catches Aanya and Ranbir laughing at the college cafe during rain" \
  --api-base http://localhost:11434/v1 \
  --model qwen2.5:3b \
  --refine-dialogue
```

### 4. Fine-tune your own Hinglish Story & Conversation LoRAs (Kaggle free T4)
```bash
python story/kaggle_finetune_story_lora.py --task story --out /kaggle/working/lora_story
python story/kaggle_finetune_story_lora.py --task conversation --out /kaggle/working/lora_conversation
```
