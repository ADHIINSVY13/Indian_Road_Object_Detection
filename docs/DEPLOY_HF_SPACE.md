# Website: Hugging Face Static Space (free, live)

**Live link:** https://gauravrathore96-indian-road-detection.static.hf.space
(Hugging Face page of the same Space: https://huggingface.co/spaces/gauravrathore96/indian-road-detection)

## Kaise kaam karta hai
Ye ek **static website** hai (HTML, CSS, JavaScript), koi server nahi. Dono YOLO models ONNX format me page ke saath jaate hain aur **visitor ke browser me** ONNX Runtime Web (WebAssembly) se chalte hain. Isliye:
- Free hai (Hugging Face par *Static* Spaces free hain; Docker aur Gradio Spaces ke liye PRO chahiye, isliye wo raasta chhoda).
- Kabhi "sleep" nahi hoti.
- Visitor ki photo kahin upload nahi hoti.

## Files
| File | Kaam |
|---|---|
| `web/index.html`, `web/style.css`, `web/app.js` | Page ka source (source of truth yahi hai) |
| `scripts/export_onnx.py` | `best.pt` aur `yolo11n.pt` ko ONNX me badalta hai, aur PyTorch se compare karke check karta hai |
| `scripts/build_site.py` | Page + models + charts + sample images jodke `build/site/` banata hai; **page ke saare numbers** `results/*.json` aur `results.csv` se `data.json` me aate hain, haath se nahi likhe |
| `scripts/pick_demo_samples.py` | Demo ke 8 sample images (validation split se, seed 0) |

## Page badalna ho to (3 commands)
Repo root se, `.venv` ke saath:

```powershell
.venv\Scripts\python.exe scripts/build_site.py
```

```powershell
.venv\Scripts\hf.exe upload gauravrathore96/indian-road-detection build/site . --repo-type space --commit-message "update page"
```

Model ya weights badle to build se pehle ek baar ye bhi:

```powershell
.venv\Scripts\python.exe scripts/export_onnx.py --baseline yolo11n.pt
```

## LinkedIn button jodna
Page par abhi LinkedIn button nahi hai (link tumne baad me dene ko kaha tha). Jodne ke liye build me link do:

```powershell
.venv\Scripts\python.exe scripts/build_site.py --linkedin "https://www.linkedin.com/in/<tumhara-profile>/"
```

phir upar wali `hf upload` command dobara chalao.

## Dhyan rakhne wali baatein
- **Pehli baar kholne par** models (~21 MB) download hote hain; slow network par demo me 10-20 second lag sakte hain. Page ka baaki hissa turant dikhta hai aur sample image bhi turant.
- **Link preview** (LinkedIn par post karte waqt) ki image LinkedIn cache karta hai. Agar preview purana ya khali dikhe to https://www.linkedin.com/post-inspector/ me link daalke "Inspect" dabao.
- Resume me **seedha app wala link** (`...static.hf.space`) lagao, huggingface.co wala nahi; seedha link zyada saaf khulta hai.
- Browser demo ONNX (fixed 640x640 input) use karta hai, isliye kisi picture par PyTorch se 1 detection kam/zyada aa sakti hai (page ke "Honest limits" me likha hai). Fine-tuned model ke nateeje hamari jaanch me bilkul same the; baseline me ek `person` ka farak tha.
- Space public hai. Private/delete karna ho: Space page -> Settings.
- Purana Streamlit app (`demo/app.py`) aur `scripts/build_space.py` (Docker Space) laptop par demo ke liye chalte hain, par Docker Space online free nahi hai.
