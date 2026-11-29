# LinkedIn video kit: demo kaise chalana hai, kya record karna hai, post kya likhna hai

> **Update:** ab ek live website hai: https://gauravrathore96-indian-road-detection.static.hf.space
> Video isi page par record karo (laptop par kuch chalana nahi padta) aur post + resume me yahi link lagao.
> Neeche section 1 sirf laptop par purani Streamlit demo ke liye hai (optional).

## 1. Demo chalana (ek baar)

Main project folder me (jahan `.venv`, `data/yolo` aur `yolo11n.pt` hain):

```powershell
.venv\Scripts\python.exe -m streamlit run demo/app.py
```

Browser me `http://localhost:8501` khulega. Streamlit `.venv` me install ho chuka hai.

Agar `demo/app.py` abhi sirf worktree me hai (main folder me nahi), to us worktree folder se chalao aur data ke raaste do:

```powershell
$env:P07_DATA_ROOT = "C:\Users\ASUS\Desktop\ML_practice_class\Object_detection_Project\P07_Indian_Road_Object_Detection\data\yolo"
$env:P07_BASELINE  = "C:\Users\ASUS\Desktop\ML_practice_class\Object_detection_Project\P07_Indian_Road_Object_Detection\yolo11n.pt"
..\..\..\.venv\Scripts\python.exe -m streamlit run demo/app.py
```

Pehli baar models load hone me ~30 second lagte hain. **Recording shuru karne se pehle ek baar page khol ke chala lo**, taaki video me wait na dikhe.

## 2. Video: 45-60 second, 5 shots

Screen recorder: Windows par `Win + G` (Xbox Game Bar) ya OBS. Browser ko full screen (F11) karo, zoom 100%.

| Time | Screen par kya | Kya bolna hai (ya text overlay) |
|---|---|---|
| 0-5 s | App ka title: "Can a model trained on Western roads read an Indian road?" | "Most vision models are trained on Western roads. What happens on an Indian one?" |
| 5-20 s | Sidebar me **autorickshaw** chuna hai. Dono panel: baseline me `car, bus, truck`, fine-tuned me `autorickshaw x3` | "Left: a standard COCO model. It has no class for an autorickshaw. Right: the same model fine-tuned on the India Driving Dataset. It finds them." |
| 20-30 s | **New random image** 2-3 baar dabao | "Same architecture, same picture. Only the training data changed." |
| 30-42 s | Confidence slider hilao, phir "The numbers behind it" expander kholo | "Across the validation set, mean AP50-95 on the classes COCO can name went from 0.18 to 0.30. Autorickshaw, which COCO cannot name at all, reached 0.44." |
| 42-55 s | Ek **failure** dikhao: "Scene must contain" = `animal` ya `trailer`, ya koi bheed wali image jahan model miss karta hai | "It is not perfect. Tiny and crowded objects are still missed. In our worst-case gallery, seven of eight images were scenes of tiny objects." |

**Tip:** Shot 5 (failure) video ko honest aur zyada believable banata hai. LinkedIn par log "sab perfect" wali videos pe shak karte hain.

## 3. LinkedIn post (English, copy-paste)

> Can a model trained on Western roads read an Indian road?
>
> For our Computer Vision course project, my teammates and I tested exactly that. We took a COCO-pretrained YOLO11n and fine-tuned it on the India Driving Dataset (IDD): 41,794 images, over 500,000 labelled boxes, 15 classes including autorickshaws.
>
> Then we scored both models on the same 10,225 validation images.
>
> What we found:
> - On the 7 classes the stock model can name, mean AP50-95 rose from 0.177 to 0.300. Truck, motorcycle, bus and person gained the most.
> - 35% of the validation boxes belong to classes COCO has no name for. The autorickshaw reached 0.439 AP50-95 after fine-tuning.
> - Failures are mostly tiny objects in crowded scenes: among the 8 worst of 253 scored images, 7 had a median box under 0.1% of the image.
>
> Honest limits: a nano model, one seed, 23 of 30 planned epochs (free Colab quota ran out), and the checkpoint was chosen on the same validation split because the public release has no test labels.
>
> Try both models live in your browser (nothing to install): https://gauravrathore96-indian-road-detection.static.hf.space
>
> Code, results and the trained weights are on GitHub: https://github.com/ADHIINSVY13/Indian_Road_Object_Detection
>
> Built with Aryan Saini and Divyanshi Sahu.
>
> #ComputerVision #ObjectDetection #YOLO #DeepLearning #MachineLearning #IndianRoads #StudentProject

**LinkedIn par daalne se pehle check karo:**
1. GitHub repo **public** hai? (Settings -> General -> Danger zone me visibility dikhti hai.) Private hua to link kisi ke kaam ka nahi.
2. Teammates ke LinkedIn par **tag** karo (post box me `@` type karke): unse pehle pooch lo.
3. Course ya university ka naam post me daalna ho to apni marzi: maine nahi daala.
4. Video me IDD ki tasveerein hain: IDD ki licence/terms ek baar dekh lo (research/non-commercial use). Safe tareeka: post me likho "Images from the India Driving Dataset (IDD), IIIT Hyderabad".

## 4. Kya NAHI claim karna
- "Humne naya model banaya" nahi: ye **fine-tuning study** hai, existing YOLO11n par.
- "State of the art" / "accurate" nahi: mAP50-95 0.30 hai, aur chhote objects miss hote hain.
- Autorickshaw ke 0.439 ko baseline se "improvement" mat bolo: baseline ka score N/A hai (COCO ke paas ye class hi nahi), 0 nahi.
- Ye mat likho ki 30 epochs chale: 23 chale.
