# Kavana — Flask Kaggle Remote Generator

Send a prompt from a local web page → **Kaggle GPU T4** runs it headlessly in the background → **auto-downloads** the finished `720×1280` WebP image (or `4.0s` MP4 clip) into `downloads/`.

## 1. Install dependencies
```powershell
cd "c:\Users\viraj\Desktop\MyAi engine\kavana_studio\runtime"
pip install -r requirements.txt
```

## 2. Add your free Kaggle API key
1. Go to **Kaggle → Settings → API → Create New Token** (downloads `kaggle.json`).
2. Save it to:
   ```text
   C:\Users\<YourName>\.kaggle\kaggle.json
   ```
   *(Never commit or share `kaggle.json`!)*

## 3. Run the Flask server
```powershell
python app.py
```

## 4. Open in your browser
```text
http://127.0.0.1:5000
```
- Type a prompt, pick **Character** (`aanya`, `rohan`, `ranbir`, or `scene`) and **Mode** (`image` or `video`), then click **Generate on Kaggle**.
- The page polls status automatically every 5s and displays + lets you download the result the moment Kaggle finishes!

*Note: Headless Kaggle GPU jobs take `~1–3 min` to boot/load models before generating.*
